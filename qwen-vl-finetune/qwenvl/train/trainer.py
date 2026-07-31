
import torch
from flash_attn.flash_attn_interface import flash_attn_varlen_func
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers import Trainer
from transformers.trainer import _is_peft_model
from transformers.cache_utils import Cache
from transformers.utils.deprecation import deprecate_kwarg
from transformers.processing_utils import Unpack

import deepspeed
from contextlib import nullcontext
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus


from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionModel,
    Qwen3VLModel,
    apply_rotary_pos_emb,
    Qwen3VLModelOutputWithPast,
    Qwen3VLCausalLMOutputWithPast,
)
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Any, Union
from transformers.utils import TransformersKwargs, logging, is_torchdynamo_compiling

from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from collections import defaultdict

from transformers.trainer_utils import speed_metrics
import re

import numpy as np


logger = logging.get_logger(__name__)


_hook_grad_norms = {}

def create_grad_hook(param_name):
    def hook(grad):
        if grad is not None:
            norm = torch.norm(grad.detach(), p=2, dtype=torch.float32).item()
            _hook_grad_norms[f"grad_norm/{param_name}"] = norm
    return hook


def flash_attn_varlen(cu_seqlens, query, key, value):
    with torch.no_grad():
        max_seqlen = max(
            [
                cu_seqlens[idx + 1] - cu_seqlens[idx]
                for idx in range(cu_seqlens.size(0) - 1)
            ]
        ).item()

    attn_output = flash_attn_varlen_func(
        query,
        key,
        value,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        causal=True,
    )

    attn_output = attn_output.unsqueeze(0)
    return attn_output


# ---------------------------------------------------------------------------
# CLS insertion into the LLM token sequence
# ---------------------------------------------------------------------------

def flash_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    sliding_window: Optional[int] = None,
    softcap: Optional[float] = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    if kwargs.get("output_attentions", False) or kwargs.get("head_mask") is not None:
        logger.warning_once(
            "`flash_attention_2` does not support `output_attentions=True` or `head_mask`."
            " Please set your attention to `eager` if you want any of these features."
        )

    if any(dim == 0 for dim in query.shape):
        raise ValueError(
            "Tensor query has shape  with a zero dimension.\n"
            "FlashAttention does not support inputs with dim=0.\n"
            "Please check your input shapes or use SDPA instead."
        )
    # FA2 uses non-transposed inputs
    # batch, head, seq_len, dim
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    # batch, seqlen, head, dim

    batch_size = len(attention_mask) - 1

    if getattr(module.config, "tune_mm_retriever", False) and module.config.trained_module == "retrieval_token":
        # The trailing batch_size positions are retrieval tokens, one per sample.
        # Each attends to ITS sample's [system+image+prompt] context ONLY -- the
        # context is replicated into a separate varlen segment for the retoken.
        n_ret = batch_size
        assert attention_mask[-1] + n_ret == query.shape[1]

        cu_seqlens = attention_mask
        attn_output = flash_attn_varlen(cu_seqlens, query.squeeze(0)[:-n_ret], key.squeeze(0)[:-n_ret], value.squeeze(0)[:-n_ret])

        system_image_prompt_mask = kwargs["system_mask"] + (1 - kwargs["token_mask"]) + kwargs["prompt_mask"]
        answer_mask = kwargs["token_mask"] - kwargs["system_mask"] - kwargs["prompt_mask"]
        assert system_image_prompt_mask.sum() + answer_mask.sum() == attention_mask[-1]

        cu_seqlens_retrieval = [attention_mask[0]]
        query_list = []
        key_list = []
        value_list = []

        system_image_prompt_mask = system_image_prompt_mask.bool()

        query_retrieval = query[:, -n_ret:]
        key_retrieval = key[:, -n_ret:]
        value_retrieval = value[:, -n_ret:]

        query = query[:, :-n_ret][system_image_prompt_mask]
        key = key[:, :-n_ret][system_image_prompt_mask]
        value = value[:, :-n_ret][system_image_prompt_mask]

        ctx_cursor = cu_seqlens_retrieval[-1]

        for batch_idx in range(batch_size):
            start_idx, end_idx = attention_mask[batch_idx], attention_mask[batch_idx+1]
            token_num_prompt = system_image_prompt_mask[:, start_idx:end_idx].sum()

            # ONE segment per sample: [context + the retoken]. Context is NOT
            # replicated.
            cu_seqlens_retrieval.append(cu_seqlens_retrieval[-1] + token_num_prompt + 1)
            query_list.append(query[ctx_cursor:ctx_cursor + token_num_prompt])
            query_list.append(query_retrieval[:, batch_idx:batch_idx + 1].squeeze(0))
            key_list.append(key[ctx_cursor:ctx_cursor + token_num_prompt])
            key_list.append(key_retrieval[:, batch_idx:batch_idx + 1].squeeze(0))
            value_list.append(value[ctx_cursor:ctx_cursor + token_num_prompt])
            value_list.append(value_retrieval[:, batch_idx:batch_idx + 1].squeeze(0))

            ctx_cursor = ctx_cursor + token_num_prompt

        query = torch.cat(query_list, dim=0)
        key = torch.cat(key_list, dim=0)
        value = torch.cat(value_list, dim=0)

        assert cu_seqlens_retrieval[-1] == query.shape[0]
        cu_seqlens_retrieval = torch.stack(cu_seqlens_retrieval).to(dtype=attention_mask.dtype)

        attn_output_retrieval = flash_attn_varlen(cu_seqlens_retrieval, query, key, value)

        # extract each sample's retoken output = the last position of its segment
        attn_output_list = [attn_output]
        for batch_idx in range(batch_size):
            seg_end = cu_seqlens_retrieval[batch_idx + 1]
            attn_output_list.append(attn_output_retrieval[:, seg_end - 1].unsqueeze(1))

        attn_output = torch.cat(attn_output_list, dim=1)

    else:
        cu_seqlens = attention_mask
        query = query.squeeze(0)
        key = key.squeeze(0)
        value = value.squeeze(0)
        attn_output = flash_attn_varlen(cu_seqlens, query, key, value)

    return attn_output, None


def compute_image_retrieval_score(batch_idx, query_retrieval, key_image, retriever_gate_temperature, retriever_gate_bias, n_rep, kwargs):
    k_i_image = []
    attention_mask_image = kwargs["attention_mask_image"][batch_idx]
    for image_idx in range(len(attention_mask_image) - 1):
        start_idx_image, end_idx_image = attention_mask_image[image_idx], attention_mask_image[image_idx+1]
        k_i_image_tmp = key_image[start_idx_image:end_idx_image].mean(dim=0, keepdim=True).transpose(0, 1)
        k_i_image.append(k_i_image_tmp)

    k_i_image = torch.cat(k_i_image, dim=1)
    k_i_image = k_i_image.repeat_interleave(n_rep, dim=0)
    k_i_image = F.normalize(k_i_image, p=2, dim=-1, eps=1e-6)

    # this sample's retoken query
    gate_vector = query_retrieval[:, batch_idx:batch_idx + 1]             # (heads, 1, head_dim)
    gate_vector = F.normalize(gate_vector, p=2, dim=-1, eps=1e-6)

    gate_score_images = torch.matmul(gate_vector, k_i_image.transpose(-2, -1))   # (heads, 1, num_images)
    retrieval_logits_images = gate_score_images * retriever_gate_temperature + retriever_gate_bias
    retrieval_logits_images = retrieval_logits_images.squeeze(1)                # (heads, num_images)
    return retrieval_logits_images


def gated_prompt_attention_with_retrieval_token(
    self,
    query_retrieval: torch.Tensor,
    key_image: torch.Tensor,
    attn_output_original: torch.Tensor,
    retriever_gate_temperature: Optional[float],
    retriever_gate_bias: Optional[float],
    **kwargs,
) -> tuple[torch.Tensor, None]:

    if any(dim == 0 for dim in query_retrieval.shape):
        raise ValueError(
            "Tensor query has shape  with a zero dimension.\n"
            "FlashAttention does not support inputs with dim=0.\n"
            "Please check your input shapes or use SDPA instead."
        )
    # FA2 uses non-transposed inputs

    # batch, head, seq_len, dim -> batch, seqlen, head, dim
    query_retrieval = query_retrieval.squeeze(0)
    key_image = key_image.transpose(1, 2).squeeze(0)
    assert key_image.shape[0] == kwargs["attention_mask_image"][-1][-1]

    prompt_seqlens = kwargs["attention_mask_prompt"]
    batch_size = len(prompt_seqlens) - 1
    n_rep = query_retrieval.shape[0] // key_image.shape[-2]

    retriever_gate_temperature = torch.clamp(retriever_gate_temperature.exp(), min=1e-4, max=100.0)

    all_retrieval_image_logits = []
    for batch_idx in range(batch_size):

        retrieval_logits_images = compute_image_retrieval_score(
            batch_idx,
            query_retrieval,
            key_image,
            retriever_gate_temperature,
            retriever_gate_bias,
            n_rep,
            kwargs,
        )

        retrieval_logits_images = retrieval_logits_images.mean(dim=0)
        all_retrieval_image_logits.append(retrieval_logits_images)

    attn_output = None

    all_retrieval_image_logits = torch.cat(all_retrieval_image_logits, dim=0)

    return attn_output, all_retrieval_image_logits


@deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
def qwen3vl_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    past_key_values: Optional[Cache] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Unpack[FlashAttentionKwargs],
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states_original = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states_original = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    batch_size = len(attention_mask) - 1

    query_states, key_states = apply_rotary_pos_emb(query_states_original, key_states_original, cos, sin)

    attn_output, _ = flash_attention_forward(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        **kwargs,
    )

    mask_image = kwargs["image_mask"].bool()
    mask_prompt = kwargs["prompt_mask"].bool()
    retrieval_image_logits = -100

    if getattr(self.config, "tune_mm_retriever", False) and self.config.trained_module == "retrieval_token" and self.layer_idx in kwargs["retrieval_layer_idx"]:
        n_ret = batch_size
        assert attention_mask[-1] + n_ret == attn_output.shape[1]

        attn_output_retrieval = attn_output[:, -n_ret:]
        attn_output = attn_output[:, :-n_ret]

        pos_prompt = kwargs["prompt_mask"].squeeze(0).nonzero(as_tuple=False).flatten()
        segments_prompt = split_mask(pos_prompt)

        assert len(segments_prompt) == batch_size and all(end - start > 1 for start, end in segments_prompt)
        assert mask_prompt.shape[1] + n_ret == query_states_original.shape[2]

        retriever_prompt_proj = getattr(self, "retriever_prompt_proj", None)
        if retriever_prompt_proj is not None:
            prompt_hidden = hidden_states[:, -n_ret:, :]                 # (1, batch_size, hidden)
            query_retrieval = retriever_prompt_proj(prompt_hidden)
            query_retrieval = query_retrieval.view(1, n_ret, -1, self.head_dim).transpose(1, 2)  # (1, heads, batch_size, head_dim)
        elif self.config.retrieve_with_V_V:
            query_retrieval = value_states[:, :, -n_ret:]
        else:
            query_retrieval = query_states_original[:, :, -n_ret:]

        if self.config.retrieve_with_V_V:
            key_image = value_states[:, :, :-n_ret][:, :, mask_image[0], :].detach()
        else:
            key_image = key_states_original[:, :, :-n_ret][:, :, mask_image[0], :].detach()

        attn_gated_prompt_output, retrieval_image_logits = gated_prompt_attention_with_retrieval_token(
            self,
            query_retrieval,
            key_image,
            attn_output,
            self.retriever_gate_temperature,
            self.retriever_gate_bias,
            **kwargs,
        )

        attn_output = torch.cat([attn_output, attn_output_retrieval], dim=1)

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, retrieval_image_logits


def qwen3vl_text_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    use_cache: Optional[bool] = False,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Unpack[TransformersKwargs],
) -> torch.Tensor:
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    # Self Attention
    hidden_states, retrieval_loss = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **kwargs,
    )

    hidden_states = residual + hidden_states

    # Fully Connected
    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states

    return hidden_states


def return_mask(*args, **kwargs):
    # replaces create_causal_mask; signature-agnostic because transformers
    # renamed `input_embeds` -> `inputs_embeds` between 4.5x and 5.x
    if "attention_mask" in kwargs:
        return kwargs["attention_mask"]
    return args[2]


def replace_qwen3_vl_attention_class(model_args):
    import transformers

    ## qwen3vl
    transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLTextAttention.forward = (
        qwen3vl_attention_forward
    )
    transformers.models.qwen3_vl.modeling_qwen3_vl.create_causal_mask = (
        return_mask
    )
    transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLModel.forward = (
        qwen3vl_attn_prompt_forward
    )
    transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLForConditionalGeneration.forward = (
        qwen3vl_generation_forward
    )
    transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLTextDecoderLayer.forward = (
        qwen3vl_text_decoder_layer_forward
    )


def print_trainable_parameters_visual(self) -> None:
    """
    Prints the trainable status of all vision components including attention blocks and merger module.
    Outputs the indices of trainable/non-trainable blocks and the merger module status.
    """
    trainable_blocks = []
    non_trainable_blocks = []

    # Check trainable status of vision attention blocks
    for block_idx, block in enumerate(self.blocks):
        is_trainable = all(param.requires_grad for param in block.parameters())
        if is_trainable:
            trainable_blocks.append(block_idx)
        else:
            non_trainable_blocks.append(block_idx)

    # Check trainable status of merger module
    is_merger_trainable = any(param.requires_grad for param in self.merger.parameters())

    # Print results
    print("Vision Module - Attention Blocks:")
    print(
        f"Trainable Block Indices: {trainable_blocks if trainable_blocks else 'None'}"
    )
    print(
        f"Non-Trainable Block Indices: {non_trainable_blocks if non_trainable_blocks else 'None'}"
    )
    print(f"Merger Module Trainable: {is_merger_trainable}")


def print_trainable_parameters(self) -> None:
    """
    Prints the trainable status of all LLM components including embeddings, layers, and normalization.
    Outputs the indices of trainable/non-trainable layers and other module statuses.
    """
    # Check embed_tokens
    is_embed_trainable = any(
        param.requires_grad for param in self.language_model.embed_tokens.parameters()
    )
    print(f"LLM Module - Embed Tokens Trainable: {is_embed_trainable}")

    # Check each decoder layer
    trainable_layers = []
    non_trainable_layers = []

    for layer_idx, layer in enumerate(self.language_model.layers):
        is_trainable = any(param.requires_grad for param in layer.parameters())
        if is_trainable:
            trainable_layers.append(layer_idx)
        else:
            non_trainable_layers.append(layer_idx)

    # Print layer status
    print(
        f"LLM Module - Trainable Layer Indices: {trainable_layers if trainable_layers else 'None'}"
    )
    print(
        f"LLM Module - Non-Trainable Layer Indices: {non_trainable_layers if non_trainable_layers else 'None'}"
    )


def create_optimizer(self):

    opt_model = self.model

    # ================= register grad hooks =================
    if not getattr(self, "_grad_hooks_registered", False):
        patterns_to_track = [
            r"retriever_prompt_token",
            r"retriever_prompt_proj",
            r"retriever_gate_temperature",
            r"retriever_gate_bias",
            # r"layers\.17", # for specific layer
        ]
        compiled_patterns = {p: re.compile(p) for p in patterns_to_track}

        for name, param in opt_model.named_parameters():
            if param.requires_grad:
                for p_name, p_regex in compiled_patterns.items():
                    if p_regex.search(name):
                        clean_name = p_name.replace('\\', '').replace('.', '_')
                        param.register_hook(create_grad_hook(clean_name))
                        break
        self._grad_hooks_registered = True
    # ================================================================

    if self.optimizer is None:
        decay_parameters = self.get_decay_parameter_names(opt_model)
        decay_parameters = [name for name in decay_parameters if "bias" not in name]
        if self.args.mm_projector_lr is not None and self.args.mm_projector_lr != 0:
            projector_parameters = [
                name for name, _ in opt_model.named_parameters() if "merger" in name
            ]
            if self.args.vision_tower_lr is not None and self.args.vision_tower_lr != 0:
                vision_tower_parameters = [
                    name for name, _ in opt_model.named_parameters() if "visual" in name
                ]
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n not in projector_parameters
                                and n not in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n not in projector_parameters
                                and n in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.vision_tower_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n not in projector_parameters
                                and n not in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n not in projector_parameters
                                and n in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.vision_tower_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                ]
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n not in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n not in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                ]
        else:

            retriever_lr = getattr(self.args, "retriever_lr", self.args.learning_rate)

            optimizer_grouped_parameters = [
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (
                            n in decay_parameters 
                            and "retriever_" not in n
                            and p.requires_grad
                            )
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (
                            n not in decay_parameters 
                            and "retriever_" not in n
                            and p.requires_grad
                            )
                    ],
                    "weight_decay": 0.0,
                },
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (
                            n in decay_parameters
                            and "retriever_" in n
                            and p.requires_grad
                            )
                    ],
                    "weight_decay": self.args.weight_decay,
                    "lr": retriever_lr,
                },
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (
                            n not in decay_parameters 
                            and "retriever_" in n
                            and p.requires_grad
                            )
                    ],
                    "weight_decay": 0.0,
                    "lr": retriever_lr,
                }
            ]

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(
            self.args
        )
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

    return self.optimizer


def split_mask(pos):
    segments = []
    if pos.numel() > 0:
        start = pos[0].item()
        prev = pos[0].item()
        for x in pos[1:].tolist():
            if x == prev + 1:
                prev = x
            else:
                segments.append((start, prev + 1))
                start = x
                prev = x
        segments.append((start, prev + 1))
    return segments


def get_visual_attention_mask(start_idx_image, pos, split_sizes):

    segments = []
    if pos.numel() > 0:
        start = pos[0].item()
        prev = pos[0].item()
        for x in pos[1:].tolist():
            if x == prev + 1:
                prev = x
            else:
                segments.append((start, prev + 1))
                start = x
                prev = x
        segments.append((start, prev + 1))

    segments_new = [start_idx_image]
    start_new = start_idx_image
    for idx, (start, end) in enumerate(segments):
        split_size = end - start
        assert split_size == split_sizes[idx]
        end_new = start_new + split_size
        segments_new.append(end_new)
        start_new = end_new

    return segments_new


def qwen3vl_attn_prompt_forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Unpack[TransformersKwargs],
) -> Union[tuple, Qwen3VLModelOutputWithPast]:
    r"""
    image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
        The temporal, height and width of feature shape of each image in LLM.
    video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
        The temporal, height and width of feature shape of each video in LLM.
    """

    assert input_ids is not None and pixel_values is not None and pixel_values_videos is None

    batch_size = attention_mask.shape[0] - 1

    image_token_id = self.config.image_token_id
    vision_end_token_id = self.config.vision_end_token_id
    eos_token_id = self.config.eos_token_id

    attention_mask_image = []
    start_idx_image = attention_mask[0]
    attention_mask_prompt = [attention_mask[0]]
    prompt_mask = torch.zeros_like(input_ids)
    split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size ** 2).tolist()

    token_mask = torch.zeros_like(input_ids)
    system_mask = torch.zeros_like(input_ids)

    for i in range(batch_size):
        start_idx, end_idx = attention_mask[i], attention_mask[i+1]
        input_id_i = input_ids.squeeze(0)[start_idx:end_idx]

        image_token_mask = input_ids.squeeze(0)[start_idx:end_idx].eq(image_token_id)
        image_token_pos = image_token_mask.nonzero(as_tuple=False).flatten()
        vision_end_idx = input_id_i.eq(vision_end_token_id).nonzero(as_tuple=False).flatten()

        end_idx_system = start_idx + image_token_pos[0]
        system_mask[:, start_idx:end_idx_system] = 1
        token_mask[:, start_idx:end_idx_system] = 1

        start_idx_token = start_idx + image_token_pos[-1] + 1
        token_mask[:, start_idx_token:end_idx] = 1

        start_idx_prompt = start_idx + vision_end_idx[-1] + 1
        # annotate the last vision end token as system token
        system_mask[:, start_idx_prompt-1:start_idx_prompt] = 1

        end_idx_prompt = start_idx + input_id_i.eq(eos_token_id).nonzero(as_tuple=False).flatten().flatten()[0]
        prompt_mask[:, start_idx_prompt:end_idx_prompt] = 1
        attention_mask_prompt.append(attention_mask_prompt[-1] + (end_idx_prompt - start_idx_prompt))

        segments_image = get_visual_attention_mask(start_idx_image, image_token_pos, split_sizes)
        start_idx_image = segments_image[-1]
        split_sizes = split_sizes[len(segments_image)-1:]

        attention_mask_image.append(segments_image)
        assert attention_mask[i+1] - attention_mask[i] - (segments_image[-1] - segments_image[0]) - 2 * (len(segments_image) - 2) == token_mask[:, start_idx:].sum()

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    image_mask = None
    video_mask = None

    if pixel_values is not None:
        image_embeds, deepstack_image_embeds = self.get_image_features(pixel_values, image_grid_thw)
        image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
        image_mask, _ = self.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

    if pixel_values_videos is not None:
        video_embeds, deepstack_video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
        video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
        _, video_mask = self.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
        )
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

    visual_pos_masks = None
    deepstack_visual_embeds = None
    if image_mask is not None and video_mask is not None:
        # aggregate visual_pos_masks and deepstack_visual_embeds
        image_mask = image_mask[..., 0]
        video_mask = video_mask[..., 0]
        visual_pos_masks = image_mask | video_mask
        deepstack_visual_embeds = []
        image_mask_joint = image_mask[visual_pos_masks]
        video_mask_joint = video_mask[visual_pos_masks]
        for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
            embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
            embed_joint[image_mask_joint, :] = img_embed
            embed_joint[video_mask_joint, :] = vid_embed
            deepstack_visual_embeds.append(embed_joint)
    elif image_mask is not None:
        image_mask = image_mask[..., 0]
        visual_pos_masks = image_mask
        deepstack_visual_embeds = deepstack_image_embeds
    elif video_mask is not None:
        video_mask = video_mask[..., 0]
        visual_pos_masks = video_mask
        deepstack_visual_embeds = deepstack_video_embeds

    if position_ids is None:
        attention_mask_tensor = (
            attention_mask if not isinstance(attention_mask, dict) else attention_mask["full_attention"]
        )
        if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
            attention_mask_tensor = torch.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)
            # Only apply conversion for floating point tensors (inverted masks)
            if attention_mask_tensor.dtype.is_floating_point:
                attention_mask_tensor = attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
                attention_mask_tensor = (1.0 - attention_mask_tensor).int()

        # Calculate RoPE index once per generation in the pre-fill stage only.
        # When compiling, we can't check tensor values thus we check only input length
        # It is safe to assume that `length!=1` means we're in pre-fill because compiled
        # models currently cannot do asssisted decoding
        prefill_compiled_stage = is_torchdynamo_compiling() and (
            (input_ids is not None and input_ids.shape[1] != 1)
            or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
        )
        prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
            (cache_position is not None and cache_position[0] == 0)
            or (past_key_values is None or past_key_values.get_seq_length() == 0)
        )
        if (prefill_compiled_stage or prefill_noncompiled_stage) or self.rope_deltas is None:
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask=attention_mask_tensor,
            )
            self.rope_deltas = rope_deltas
        # then use the prev pre-calculated rope-deltas to get the correct position ids
        else:
            batch_size, seq_length, _ = inputs_embeds.shape
            delta = (
                (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                if cache_position is not None
                else 0
            )
            position_ids = torch.arange(seq_length, device=inputs_embeds.device)
            position_ids = position_ids.view(1, -1).expand(batch_size, -1)
            if cache_position is not None:  # otherwise `deltas` is an int `0`
                delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
            position_ids = position_ids.add(delta)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

    retriever_prompt_token = getattr(self.language_model, "retriever_prompt_token", None)

    if retriever_prompt_token is not None:
        assert self.language_model.config.trained_module == "retrieval_token"
        batch_size = len(attention_mask) - 1
        # (1, hidden) -> one retoken per sample, appended at the sequence end.
        retriever_prompt_token = retriever_prompt_token.repeat(batch_size, 1).to(inputs_embeds.device)
        inputs_embeds = torch.cat([inputs_embeds, retriever_prompt_token.unsqueeze(0)], dim=1)

        # Position each sample's retoken at that sample's question-end <|im_end|>.
        eos_token_id = self.config.eos_token_id
        eos_positions = input_ids.squeeze(0).eq(eos_token_id).nonzero(as_tuple=False).flatten()
        pos_prompt = prompt_mask.squeeze(0).nonzero(as_tuple=False).flatten()
        segments_prompt = split_mask(pos_prompt)
        assert len(segments_prompt) == batch_size
        retrieval_pos_list = []
        for start, end in segments_prompt:
            # Find the first <|im_end|> at or after the prompt start
            eos_after_prompt = eos_positions[eos_positions >= start]
            assert len(eos_after_prompt) > 0
            retrieval_pos_list.append(position_ids[:, :, eos_after_prompt[0]:eos_after_prompt[0]+1])
        position_ids_retrieval_token = torch.cat(retrieval_pos_list, dim=-1)
        position_ids = torch.cat([position_ids, position_ids_retrieval_token], dim=-1)

        visual_pos_masks = torch.cat([visual_pos_masks, torch.zeros((visual_pos_masks.shape[0], batch_size), dtype=torch.bool, device=visual_pos_masks.device)], dim=1)

    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack_visual_embeds,
        **{"image_mask": image_mask, "video_mask": video_mask, "attention_mask_prompt": attention_mask_prompt, "attention_mask_image": attention_mask_image,
        "prompt_mask": prompt_mask, "token_mask": token_mask, "system_mask": system_mask, **kwargs},
    )

    return Qwen3VLModelOutputWithPast(
        last_hidden_state=outputs.last_hidden_state,
        past_key_values=outputs.past_key_values,
        rope_deltas=self.rope_deltas,
        attentions=outputs.attentions,
    )


def qwen3vl_generation_forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    **kwargs: Unpack[TransformersKwargs],
) -> Union[tuple, Qwen3VLCausalLMOutputWithPast]:
    r"""
    labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
        Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
        config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
        (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
    image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
        The temporal, height and width of feature shape of each image in LLM.
    video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
        The temporal, height and width of feature shape of each video in LLM.

    """

    kwargs["retrieval_layer_idx"] = self.config.retrieval_layer_idx
    kwargs["output_attentions"] = True

    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        **{"labels": labels, **kwargs},
    )

    hidden_states = outputs[0]

    # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
    slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    lm_logits = self.lm_head(hidden_states[:, slice_indices, :])

    loss = None
    batch_size = len(attention_mask) - 1

    if labels is not None and self.config.loss_type != "retrieval":

        if lm_logits.shape[1] == attention_mask[-1] + batch_size:
            labels_retrieval_tokens =  -100 * torch.ones_like(labels[:, :batch_size]).to(labels.device, dtype=labels.dtype)
            labels = torch.cat([labels, labels_retrieval_tokens], dim=1)

        loss = self.loss_function(logits=lm_logits, labels=labels, vocab_size=self.config.text_config.vocab_size)

    if len(self.config.retrieval_layer_idx) > 0:

        retrieval_logits = outputs.attentions
        relevant_images = torch.tensor(np.concatenate(kwargs['relevant_images'])).bool()

        retrieval_loss_all = 0
        retrieval_loss_dict = getattr(self, "retrieval_loss_dict", defaultdict(list))

        for layer_idx, logits in enumerate(retrieval_logits):
            if layer_idx in self.config.retrieval_layer_idx:

                if isinstance(logits, torch.Tensor):

                    if relevant_images.any() and (~relevant_images).any():

                        pos_bce = -F.logsigmoid(logits[relevant_images])
                        neg_bce = -F.logsigmoid(-logits[~relevant_images])

                        scores = F.sigmoid(logits)
                        pos_scores = scores[relevant_images].mean()
                        neg_scores = scores[~relevant_images].mean()

                        auxiliary_loss = pos_bce.mean() + neg_bce.mean()
                        retrieval_loss_all += auxiliary_loss

                        pos_neg_score_gap = (pos_scores - neg_scores).item()
                        retrieval_loss_dict[layer_idx].append((loss.item() if loss is not None else 0.0, auxiliary_loss.item(), pos_scores.item(), pos_neg_score_gap))

                    else:
                        raise ValueError("No relevant images found")

                else:
                    assert logits == -100
            else:
                assert logits == -100

        self.retrieval_loss_dict = retrieval_loss_dict
        retrieval_loss = retrieval_loss_all / len(self.config.retrieval_layer_idx)

        if self.config.loss_type == "combination":
            loss = retrieval_loss + loss
        elif self.config.loss_type == "retrieval":
            loss = retrieval_loss
        elif self.config.loss_type == "generation":
            pass
        else:
            raise ValueError(f"Invalid loss type: {self.config.loss_type}")

    return Qwen3VLCausalLMOutputWithPast(
        loss=loss,
        logits=lm_logits,
        past_key_values=outputs.past_key_values,
        rope_deltas=outputs.rope_deltas,
        attentions=outputs.attentions,
    )


def compute_loss(
    self,
    model: nn.Module,
    inputs: dict[str, Union[torch.Tensor, Any]],
    return_outputs: bool = False,
    num_items_in_batch: Optional[torch.Tensor] = None,
):
    """
    How the loss is computed by Trainer. By default, all models return the loss in the first element.

    Args:
        model (`nn.Module`):
            The model to compute the loss for.
        inputs (`dict[str, Union[torch.Tensor, Any]]`):
            The input data for the model.
        return_outputs (`bool`, *optional*, defaults to `False`):
            Whether to return the model outputs along with the loss.
        num_items_in_batch (Optional[torch.Tensor], *optional*):
            The number of items in the batch. If num_items_in_batch is not passed,

    Returns:
        The loss of the model along with its output if return_outputs was set to True

    Subclass and override for custom behavior. If you are not using `num_items_in_batch` when computing your loss,
    make sure to overwrite `self.model_accepts_loss_kwargs` to `False`. Otherwise, the loss calculating might be slightly inaccurate when performing gradient accumulation.
    """
    if (self.label_smoother is not None or self.compute_loss_func is not None) and "labels" in inputs:
        labels = inputs.pop("labels")
    else:
        labels = None
    if self.model_accepts_loss_kwargs:
        kwargs = {}
        if num_items_in_batch is not None:
            kwargs["num_items_in_batch"] = num_items_in_batch
        inputs = {**inputs, **kwargs}

    outputs = model(**inputs)

    unwrapped_model = self.accelerator.unwrap_model(model)
    retrieval_loss_dict = getattr(unwrapped_model, "retrieval_loss_dict", defaultdict(list))

    if len(retrieval_loss_dict.items()) > 0:
        assert outputs.attentions is not None
        phase = "train" if model.training else "eval"
        count_attr = f"_{phase}_log_retrieval_loss_count"
        dict_attr = f"_{phase}_log_retrieval_loss_dict"

        setattr(self, count_attr, getattr(self, count_attr, 0) + 1)
        if not hasattr(self, dict_attr):
            setattr(self, dict_attr, defaultdict(list))
        phase_dict = getattr(self, dict_attr)

        for layer_idx, retrieval_results in retrieval_loss_dict.items():
            generation_loss = [res[0] for res in retrieval_results]
            auxiliary_loss = [res[1] for res in retrieval_results]
            pos_scores = [res[2] for res in retrieval_results]
            pos_neg_score_gap = [res[3] for res in retrieval_results]

            if self.model.config.loss_type == "generation":
                phase_dict[f"retrieval_score/total_bce_layer_{layer_idx}"].extend(auxiliary_loss)
                phase_dict[f"retrieval_score/pos_neg_gap_layer_{layer_idx}"].extend(pos_neg_score_gap)
                phase_dict[f"retrieval_score/positive_score_layer_{layer_idx}"].extend(pos_scores)
            else:
                phase_dict[f"retrieval_loss/total_bce_layer_{layer_idx}"].extend(auxiliary_loss)
                phase_dict[f"retrieval_loss/pos_neg_gap_layer_{layer_idx}"].extend(pos_neg_score_gap)
                phase_dict[f"retrieval_loss/positive_score_layer_{layer_idx}"].extend(pos_scores)

            attn = self.model.language_model.layers[layer_idx].self_attn
            params_to_gather = [attn.retriever_gate_bias, attn.retriever_gate_temperature]
            needs_gather = any(
                hasattr(p, "ds_status") and p.ds_status != ZeroParamStatus.AVAILABLE
                for p in params_to_gather
            )
            gather_ctx = (
                deepspeed.zero.GatheredParameters(params_to_gather, modifier_rank=None)
                if needs_gather else nullcontext()
            )

            with gather_ctx:
                gate_bias = attn.retriever_gate_bias.detach().float().view(-1)[0].item()
                gate_temp = torch.clamp(
                    attn.retriever_gate_temperature.detach().float().exp(),
                    min=1e-4, max=100.0
                ).view(-1)[0].item()

            phase_dict[f'retriever_layer_{layer_idx}/retriever_gate_bias'].append(gate_bias)
            phase_dict[f'retriever_layer_{layer_idx}/retriever_gate_temperature'].append(gate_temp)

        phase_dict["generation_loss"].extend(generation_loss)
        unwrapped_model.retrieval_loss_dict = defaultdict(list)

    # past_index was removed from TrainingArguments in transformers 5.x
    if getattr(self.args, "past_index", -1) >= 0:
        self._past = outputs[self.args.past_index]

    # User-defined compute_loss function
    if self.compute_loss_func is not None:
        if labels is None:
            logger.warning(
                "Trainer: `compute_loss_func` is defined but `labels=None`. "
                "Your custom loss function will still be called with labels=None. "
            )
        loss = self.compute_loss_func(
            outputs,
            labels,
            num_items_in_batch=num_items_in_batch,
        )
    # Default HF loss handling (label smoothing) if no custom loss function
    elif labels is not None:
        unwrapped_model = self.accelerator.unwrap_model(model)
        model_name = (
            unwrapped_model.base_model.model._get_name()
            if _is_peft_model(unwrapped_model)
            else unwrapped_model._get_name()
        )
        if model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
            loss = self.label_smoother(outputs, labels, shift_labels=True)
        else:
            loss = self.label_smoother(outputs, labels)
    else:
        if isinstance(outputs, dict) and "loss" not in outputs:
            raise ValueError(
                "The model did not return a loss from the inputs, only the following keys: "
                f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
            )
        # We don't use .loss here since the model may return tuples instead of ModelOutput.
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

    if (
        self.args.average_tokens_across_devices
        and (self.model_accepts_loss_kwargs or self.compute_loss_func)
        and num_items_in_batch is not None
    ):
        loss *= self.accelerator.num_processes if self.args.n_gpu <= 1 else self.args.n_gpu

    return (loss, outputs) if return_outputs else loss


def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
    """
    Log `logs` on the various objects watching training.

    Subclass and override this method to inject custom behavior.

    Args:
        logs (`dict[str, float]`):
            The values to log.
        start_time (`Optional[float]`):
            The start of training.
    """

    if _hook_grad_norms:
        logs.update(_hook_grad_norms)

    # flush both train/eval buffers; wandb callback will namespace automatically
    for phase in ("train", "eval"):
        count_attr = f"_{phase}_log_retrieval_loss_count"
        dict_attr = f"_{phase}_log_retrieval_loss_dict"

        count = getattr(self, count_attr, 0)
        if count <= 0 or not hasattr(self, dict_attr):
            continue

        phase_dict = getattr(self, dict_attr)
        prefix = "eval_" if phase == "eval" else ""  # train: no prefix!
        extra = {
            f"{prefix}{k}": round(float(np.mean(v)), 3)
            for k, v in phase_dict.items()
            if len(v) > 0
        }
        logs.update(extra)

        phase_dict.clear()
        setattr(self, count_attr, 0)

    if self.state.epoch is not None:
        logs["epoch"] = self.state.epoch
    if self.args.include_num_input_tokens_seen != "no":
        logs["num_input_tokens_seen"] = self.state.num_input_tokens_seen
        if start_time is not None:
            logs.update(speed_metrics("train", start_time, num_tokens=self.state.num_input_tokens_seen))

    output = {**logs, **{"step": self.state.global_step}}
    self.state.log_history.append(output)
    self.control = self.callback_handler.on_log(self.args, self.state, self.control, logs)


# Apply monkey patches
Trainer.create_optimizer = create_optimizer
Trainer.compute_loss = compute_loss
Trainer.log = log

Qwen3VLVisionModel.print_trainable_parameters = (
    print_trainable_parameters_visual
)
Qwen3VLModel.print_trainable_parameters = print_trainable_parameters
