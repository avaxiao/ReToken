# qwen3-vl: https://github.com/huggingface/transformers/blob/0fa49db1205e0a2745161ccac46184e7e46b6e2b/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L815

import torch
import numpy as np

from typing import Optional, Union
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.processing_utils import Unpack

from model.attention import RotaryEmbeddingQwen3VL, qwen_3_attention_forward

from model.attention.qwen_retoken_kv_cache_manager import QwenReTokenContextManager


def huggingface_forward(forward):
    def hf_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask = None,
        position_embeddings = None,
        position_ids = None,
        past_key_values = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position = None,
        **kwargs,
    ):
        assert not output_attentions
        position_ids_cache = attention_mask
        token_count_list = getattr(self, "token_count_list", None)
        need_retrieve_flag = getattr(self, "need_retrieve_flag", None)

        past_key_value = past_key_values[self.layer_idx] if past_key_values is not None else None
        num_heads = self.num_heads if hasattr(self, 'num_heads') else self.config.num_attention_heads
        num_heads_kv = self.num_key_value_heads if hasattr(self, 'num_key_value_heads') else self.config.num_key_value_heads

        ret = forward(
            self, hidden_states, hidden_states, 
            position_ids, use_cache, past_key_value, position_embeddings,
            self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.q_norm, self.k_norm,
            self.head_dim, num_heads, num_heads_kv,
            token_count_list=token_count_list,
            need_retrieve_flag=need_retrieve_flag,
            position_embeddings_cache=cache_position,
            position_ids_cache=position_ids_cache,
            **kwargs,
        )
        if use_cache:
            assert len(ret) == 2
            o, pkv = ret
        else:
            o = ret
            pkv = None

        self.pkv_cache = pkv
        return o, None

    return hf_forward


def patch_retoken_hf_qwen(
    model,
    use_KV_manager: bool = False,
    **kwargs
):
    model.inf_llm_config.update(kwargs)
    # This approach lacks scalability and will be refactored.
    from transformers.models.llama.modeling_llama import BaseModelOutputWithPast
    from transformers import Qwen3VLTextModel

    def model_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        # args for deepstack
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[tuple, BaseModelOutputWithPast]:
        r"""
        visual_pos_masks (`torch.Tensor` of shape `(batch_size, seqlen)`, *optional*):
            The mask of the visual positions.
        deepstack_visual_embeds (`list[torch.Tensor]`, *optional*):
            The deepstack visual embeddings. The shape is (num_layers, visual_seqlen, embed_dim).
            The feature is extracted from the different visual encoder layers, and fed to the decoder
            hidden states. It's from the paper DeepStack(https://arxiv.org/abs/2406.04334).
        """

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # torch.jit.trace() doesn't support cache objects in the output
        if not use_KV_manager and use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

            if getattr(self.config, "trained_module", "") == "retrieval_token" and getattr(self, "process_stage", "encoding") == "retrieval":
                if getattr(self, "retriever_prompt_token", None) is not None:
                    retrieval_token = self.retriever_prompt_token.unsqueeze(0)
                    inputs_embeds = torch.cat([inputs_embeds, retrieval_token], dim=1)
                    assert position_ids is not None and position_ids.shape[-1] == inputs_embeds.shape[1]

        if isinstance(past_key_values, DynamicCache):
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        elif past_key_values is None:
            past_seen_tokens = 0
        elif type(past_key_values[0]) is QwenReTokenContextManager:
            past_seen_tokens = past_key_values[0]._global_remainder_ed
        else:
            past_seen_tokens = past_key_values[-3][0].shape[-2]

        if cache_position is None:
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        use_cache = use_cache if use_cache is not None else self.config.use_cache
        if use_cache:
            pkv = tuple()
        else:
            pkv = None

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        # cache position embeddings for retrieval
        position_embedding_cache = None
        position_ids_cache = getattr(self, "position_ids_cache", [])
        position_ids_cache = torch.cat(position_ids_cache, dim=-1) if len(position_ids_cache) > 0 else None
        if past_key_values is not None and type(past_key_values[0]) is QwenReTokenContextManager:
            if position_ids_cache is not None:
                if position_ids_cache.shape == position_ids.shape:
                    position_embedding_cache = position_embeddings
                else:
                    position_embedding_cache = self.position_bias.forward(hidden_states, position_ids_cache)
            if not past_key_values[0].to_retrieve:
                position_embeddings = self.position_bias.concat_pe(self.position_bias._position_embedding_init, position_embeddings)

        token_count_list_cache = getattr(self, "token_count_list_cache", [])
        token_count_list = np.concatenate(token_count_list_cache) if len(token_count_list_cache) > 0 else None

        need_retrieve_flag = getattr(self, "need_retrieve_flag", [])
        need_retrieve_flag = np.concatenate(need_retrieve_flag, dtype=bool) if len(need_retrieve_flag) > 0 else None

        # decoder layers
        for layer_idx, decoder_layer in enumerate(self.layers):

            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            decoder_layer.self_attn.token_count_list = token_count_list
            decoder_layer.self_attn.need_retrieve_flag = need_retrieve_flag

            layer_outputs = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                past_key_values=past_key_values,
                attention_mask=position_ids_cache,
                cache_position=position_embedding_cache if use_KV_manager else cache_position,
                position_ids=self.position_bias if use_KV_manager else text_position_ids,
                output_attentions=output_attentions,
                use_cache=use_cache,
                **kwargs,
            )

            if not use_KV_manager:
                hidden_states = layer_outputs
            else:
                if getattr(decoder_layer.self_attn, 'pkv_cache', None) is not None:
                    assert not output_attentions
                    hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) and len(layer_outputs) == 1 else layer_outputs
                    if use_cache:
                        _cache = decoder_layer.self_attn.pkv_cache
                        pkv = pkv + (_cache,)
                else:
                    hidden_states = layer_outputs[0]
                    if use_cache:
                        _cache = layer_outputs[2 if output_attentions else 1]
                        pkv = pkv + (_cache,)
                    if output_attentions:
                        all_self_attns += (layer_outputs[1],)

            # add visual features to the hidden states of first several layers
            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states += deepstack_visual_embeds[layer_idx].to(hidden_states.device, hidden_states.dtype)

        hidden_states = self.norm(hidden_states)

        if use_KV_manager:
            # add hidden states from the last decoder layer
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            return BaseModelOutputWithPast(
                last_hidden_state=hidden_states,
                past_key_values=pkv,
                hidden_states=all_hidden_states,
                attentions=all_self_attns,
            )
        else:
            return BaseModelOutputWithPast(
                last_hidden_state=hidden_states,
                past_key_values=past_key_values,
            )

    if isinstance(model, Qwen3VLTextModel):
        forward = huggingface_forward(qwen_3_attention_forward(**model.inf_llm_config))

        Attention = getattr(model, 'model', model.base_model).layers[0].self_attn.__class__
        Model = getattr(model, 'model', model.base_model).__class__
        rope = RotaryEmbeddingQwen3VL(model.config, model.device, model.config.rope_scaling["mrope_section"])

    else:
        raise ValueError(f"Only supports Qwen3-VL, not {model.__class__.__name__}.")


    Attention = getattr(model, 'model', model.base_model).layers[0].self_attn.__class__
    Model = getattr(model, 'model', model.base_model).__class__

    def set_forward(m):
        if isinstance(m, Attention):
            m._old_forward = m.forward
            m.forward = forward.__get__(m, Attention)

    if use_KV_manager: 
        model.apply(set_forward)

    model.base_model._old_forward = model.base_model.forward
    model.base_model.forward = model_forward.__get__(model.base_model, Model)

    rope = model.base_model.rotary_emb
    rope_modified = RotaryEmbeddingQwen3VL(model.config, model.device, model.config.rope_scaling["mrope_section"])

    rope.concat_pe = rope_modified.concat_pe
    rope.apply_rotary_pos_emb_adapt = rope_modified.apply_rotary_pos_emb_adapt
    rope.apply_rotary_pos_emb_one_angle = rope_modified.apply_rotary_pos_emb_one_angle
    rope.apply_rotary_pos_emb_vision = rope_modified.apply_rotary_pos_emb_vision

    model.base_model.position_bias = rope
    return model
