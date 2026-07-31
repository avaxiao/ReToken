import os

import torch
import copy
from logzero import logger
from collections import defaultdict

from qwen_vl_utils import process_vision_info
from transformers.cache_utils import DynamicCache
from transformers import Qwen3VLForConditionalGeneration, AutoConfig, AutoProcessor

from model.patch_retoken_qwen_VL import patch_retoken_hf_qwen

import torch.nn as nn
import math


# Placeholder image used only to materialise the chat template; resolved from
# the package so the code runs from any working directory.
_PLACEHOLDER_IMAGE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "asset", "dino_two_dogs.jpg")


def initialize_mm_retriever(model):

    assert model.config.trained_module == "retrieval_token"
    retrieve_with_V_V = getattr(model.language_model.config, "retrieve_with_V_V", False)
    with_projection = getattr(model.language_model.config, "with_projection", False)

    embed_weight = model.get_input_embeddings().weight
    mean_embedding = embed_weight.to(torch.float32).mean(dim=0, keepdim=True).to(embed_weight.dtype)

    # One retrieval token, shaped (1, hidden) so the trained weights load.
    learnable_retrieval_token = nn.Parameter(mean_embedding.repeat(1, 1).clone())
    model.language_model.retriever_prompt_token = learnable_retrieval_token

    for layer_idx in model.config.retrieval_layer_idx:
        decoder_layer = model.language_model.layers[layer_idx]

        decoder_layer.self_attn.retriever_gate_temperature = nn.Parameter(torch.tensor(math.log(10.0)))
        decoder_layer.self_attn.retriever_gate_bias = nn.Parameter(torch.zeros(1))
        nn.init.constant_(decoder_layer.self_attn.retriever_gate_bias, -1.0)

        # Learnable projection layers for retrieval scoring.
        # retriever_prompt_proj: projects the prompt token query
        # Initialized from v_proj (V·V) or q_proj/k_proj (Q·K).
        # Use retrieve_with_V_V from either config or language_model config
        # (the latter is set during training and saved with the checkpoint).
        attn = decoder_layer.self_attn
        if with_projection:
            # Query-side projection
            src_q = attn.v_proj if retrieve_with_V_V else attn.q_proj
            retriever_prompt_proj = nn.Linear(src_q.in_features, src_q.out_features, bias=src_q.bias is not None)
            retriever_prompt_proj.weight.data.copy_(src_q.weight.data)
            if src_q.bias is not None:
                retriever_prompt_proj.bias.data.copy_(src_q.bias.data)

            attn.retriever_prompt_proj = retriever_prompt_proj

        model.language_model.layers[layer_idx].self_attn = attn
        print(f"learnable retriever_prompt_token is enabled layers {layer_idx}")

    return model


class qwen3_VL_ReToken(Qwen3VLForConditionalGeneration):
    def __init__(self, config, n_frame_tokens, n_local, topk, chunk_size,
                 retrieve_with_V_V=False,
                 retrieval_by_voting=False, voting_layers_range=[],
                 enable_retoken=False, two_pass_inference=False,
                 early_layer_budget=0):

        Qwen3VLForConditionalGeneration.__init__(self, config)

        # two_pass_inference implies voting: the second pass tallies the
        # per-layer picks, so enabling it turns retrieval_by_voting on.
        retrieval_by_voting = retrieval_by_voting or two_pass_inference
        self.retrieval_by_voting = retrieval_by_voting
        self.voting_layers_range = voting_layers_range
        self.enable_retoken = enable_retoken

        if enable_retoken:
            assert config.tune_mm_retriever, "enable_retoken requires tune_mm_retriever to be True"
            retrieval_layer_idx = sorted(config.retrieval_layer_idx)

            if retrieval_by_voting:
                if len(voting_layers_range) == 0:
                    retrieval_layer_idx = sorted(retrieval_layer_idx)
                    self.voting_layers = retrieval_layer_idx
                    if len(retrieval_layer_idx) == 1:
                        self.voting_layers_range = retrieval_layer_idx * 2
                    else:
                        self.voting_layers_range = [retrieval_layer_idx[0], retrieval_layer_idx[-1]]
                else:
                    self.voting_layers_range = voting_layers_range

            self.model = initialize_mm_retriever(self.model)

        else:
            assert not getattr(getattr(self, 'language_model', self.model.language_model).config, 'tune_mm_retriever', False), "enable_retoken requires tune_mm_retriever to be False"
            getattr(self, 'language_model', self.model.language_model).config.trained_module = ""

            if getattr(getattr(self, 'language_model', self.model.language_model).config, 'loss_type', "generation") != "generation":
                retrieval_layer_idx = getattr(getattr(self, 'language_model', self.model.language_model).config, 'retrieval_layer_idx', None)

                if retrieval_layer_idx is not None:
                    assert len(retrieval_layer_idx) == 1

                    if self.retrieval_by_voting:
                        if len(voting_layers_range) > 0:
                            assert voting_layers_range[0] == voting_layers_range[1] == getattr(self, 'language_model', self.model.language_model).config.retrieval_layer_idx[0]
                        else:
                            self.voting_layers_range = retrieval_layer_idx * 2
            else:
                if self.retrieval_by_voting:
                    if len(voting_layers_range) == 0:
                        self.voting_layers_range = [0, len(self.language_model.layers) - 1]

        # Fine-tuned checkpoints carry no preprocessor_config.json (the Trainer only
        # saves model + tokenizer), so the processor comes from the base hub model.
        name_or_path_lower = config.name_or_path.lower()
        if "8b" in name_or_path_lower:
            processor_path = "Qwen/Qwen3-VL-8B-Instruct"
        else:
            processor_path = config.name_or_path
        processor = AutoProcessor.from_pretrained(processor_path, use_fast=False)
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": _PLACEHOLDER_IMAGE},
                            {"type": "text", "text": "placeholder"}],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        print(text)

        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors=None,
        )

        image_token_id = self.config.image_token_id
        input_ids_list = inputs["input_ids"][0]
        image_start_idx = input_ids_list.index(image_token_id)
        init_prompt_ids = torch.tensor([input_ids_list[:image_start_idx]], device="cpu")

        _, self.init_prompt_suffix = text.split("placeholder")

        self.processor = processor
        self.n_frame_tokens = n_frame_tokens
        self.init_prompt_ids = init_prompt_ids
        self.n_local = n_local
        self.topk = topk
        self.chunk_size = chunk_size

        base = getattr(self, 'language_model', self.model.language_model).base_model
        base.token_count_list_cache = []
        base.position_ids_cache = []
        base.need_retrieve_flag = []
        getattr(self, 'model', self.base_model).language_model.inf_llm_config = {}

        self.early_layer_budget = early_layer_budget

        # Only fine-tuned ReToken checkpoints carry retrieve_with_V_V in their
        # config; the stock base model used by the ReKV baseline does not.
        retrieve_with_V_V = getattr(
            self.language_model.config, "retrieve_with_V_V", False) or retrieve_with_V_V
        self.retrieve_with_V_V = retrieve_with_V_V
        self.two_pass_inference = two_pass_inference

        if two_pass_inference:
            # two_pass_inference is enabled ONLY for UN-VOTING layers; the voting
            # (supervised) layers retrieve top-k for the vote. voting_layers ==
            # retrieval_layer_idx ([0,9,19,35] multi-layer / [35] single-layer).
            # Fall back to the old contiguous rule if voting_layers is unset.
            _voting_layers = getattr(self, "voting_layers", None)
            for i, layer in enumerate(self.language_model.layers):
                if _voting_layers is not None:
                    is_unvoting = i not in _voting_layers
                else:
                    is_unvoting = i < self.voting_layers_range[0]
                if is_unvoting:
                    layer.self_attn.two_pass_inference = True

    def get_prompt(self, query, mc=False):
        prompt =  f"\n{query}{self.init_prompt_suffix}\n"
        if mc:
            prompt += 'Best option: ('
        return prompt

    @torch.inference_mode()
    def encode_init_prompt(self, init_prompt_ids=None):
        if init_prompt_ids is not None:
            self.init_prompt_ids = init_prompt_ids
        if not isinstance(self.init_prompt_ids, torch.Tensor):
            self.init_prompt_ids = torch.as_tensor([self.init_prompt_ids], device=self.device)
        self.init_prompt_ids = self.init_prompt_ids.to(self.device)

        output = self.language_model(input_ids=self.init_prompt_ids, use_cache=True)

        self.kv_cache = output.past_key_values
        self.init_prompt_kv_cache = copy.deepcopy(self.kv_cache)

    @torch.inference_mode()
    def internal_retrieval(self, inputs, retrieved_indices=None):

        input_ids = self.processor.tokenizer(inputs['retrieval_query']).input_ids
        input_ids = torch.as_tensor([input_ids], device=self.device)
        prompt_position_ids = inputs['prompt_position_ids'][:, :, :len(input_ids[0])]

        understanding_start_layer_idx, understanding_end_layer_idx = None, None
        trained_module = getattr(self.language_model.config, "trained_module", "")

        for i, layer_kv in enumerate(self.kv_cache):
            layer_kv.layer_idx = i
            layer_kv.retrieve_with_V_V = self.retrieve_with_V_V
            layer_kv.trained_module = trained_module

            retrieval_layer_idx = getattr(self.config, 'retrieval_layer_idx', [])
            if i not in retrieval_layer_idx and self.two_pass_inference:
                # non-retrieval layers use the reduced skip-layer budget
                layer_kv.topk = self.early_layer_budget

        if trained_module == "retrieval_token":
            self.language_model.process_stage = "retrieval"
            # Append the retoken position: the next position after the prompt.
            retrieval_position_ids = prompt_position_ids[:, :, -1:] + 1
            prompt_position_ids = torch.cat([prompt_position_ids, retrieval_position_ids], dim=2)

        out = self.language_model(input_ids=input_ids, position_ids=prompt_position_ids, use_cache=True, past_key_values=self.kv_cache, output_hidden_states=True)

        self.language_model.process_stage = "decoding"
        understanding_start_layer_idx, understanding_end_layer_idx  = 0, len(self.kv_cache) - 1

        if self.retrieval_by_voting:
            # ReToken: vote using ONLY the SUPERVISED retrieval layers' results
            # (self.voting_layers == retrieval_layer_idx). For multi-layer supervision
            # (e.g. [0,9,19,35]) this votes over exactly those layers, NOT the
            # contiguous range(first,last). Single-layer reduces to [35] (unchanged).
            if self.enable_retoken and getattr(self, "voting_layers", None):
                voting_layer_indices = self.voting_layers
            elif len(self.voting_layers_range) > 0:
                assert len(self.voting_layers_range) == 2
                voting_layer_start, voting_layer_end = self.voting_layers_range
                voting_layer_indices = list(range(voting_layer_start, voting_layer_end + 1))
            else:
                understanding_start_layer_idx, understanding_end_layer_idx, selected_vision_text_ratio = self.layer_selection()

                voting_layer_start, voting_layer_end = understanding_start_layer_idx, understanding_end_layer_idx
                n_layers = voting_layer_end - voting_layer_start
                if n_layers <= 3:
                    voting_layer_indices = list(range(voting_layer_start, voting_layer_end))
                else:
                    # top_values, top_indices_local = torch.abs(selected_vision_text_ratio[voting_layer_start: voting_layer_end]).topk(3)
                    voting_middle_layer = (voting_layer_start + voting_layer_end) // 2 + 1
                    voting_layer_indices = list(range(voting_middle_layer - 1, voting_middle_layer + 2))

            need_retrieve_flag = getattr(self.language_model.base_model.layers[voting_layer_indices[0]].self_attn, 'need_retrieve_flag', None)
            retrieve_all = need_retrieve_flag is not None and need_retrieve_flag.sum() <= self.topk

            if retrieve_all:
                retrieved_indices = [list(range(len(need_retrieve_flag)))]
            else:
                retrieved_times = defaultdict(int)
                for layer_idx in voting_layer_indices:
                    layer_kv = self.kv_cache[layer_idx]
                    for image_idx in layer_kv.retrieved_block_indices[0]:
                        if need_retrieve_flag is None or need_retrieve_flag[image_idx]:
                            retrieved_times[image_idx] += 1

                retrieved_indices = sorted(retrieved_times.items(), key=lambda x: x[1], reverse=True)
                retrieved_indices = [sorted([k for k, v in retrieved_indices][:self.topk])]

            for i, layer_kv in enumerate(self.kv_cache):
                assert layer_kv.block_size == self.n_frame_tokens, f'block_size: {layer_kv.block_size}, n_frame_tokens: {self.n_frame_tokens}'
                layer_kv.reset_retrieval()  # reset to default
                layer_kv.set_retrieval()
                layer_kv.set_retrieved_block_indices(retrieved_indices)
                layer_kv.compute_retrieved_attention = False

            out = self.language_model(input_ids=input_ids, position_ids=prompt_position_ids, use_cache=True, past_key_values=self.kv_cache)

        past_key_values = out.past_key_values  # Retrieved KV-Cache: L x 2 x (B, h, N, Dh)

        return past_key_values, understanding_start_layer_idx, understanding_end_layer_idx

    @torch.inference_mode()
    def question_answering(self, inputs, max_new_tokens=128, retrieved_indices=None):
        device = self.device
        stop_token_ids = [self.processor.tokenizer.eos_token_id]

        output_ids = []
        stopped = False
        understanding_start_layer_idx, understanding_end_layer_idx = None, None

        input_ids = inputs['prompt_input_ids']
        prompt_position_ids = inputs['prompt_position_ids']

        if isinstance(self.kv_cache, DynamicCache):
            past_key_values=self.kv_cache
        else:
            for i, layer_kv in enumerate(self.kv_cache):  # activate retrieval mode
                layer_kv.retrieval_query = inputs['retrieval_query']
                layer_kv.set_retrieval()
                layer_kv.token_grid_thw = inputs.get('token_grid_thw', None)

            if retrieved_indices is None:  # Internal retrieval
                past_key_values, understanding_start_layer_idx, understanding_end_layer_idx = self.internal_retrieval(inputs, retrieved_indices)
            else:  # External retrieval
                if len(retrieved_indices) == 1:
                    assert type(retrieved_indices) == list and type(retrieved_indices[0]) == list and type(retrieved_indices[0][0]) == int
                    retrieved_indices = retrieved_indices * len(self.kv_cache)
                assert len(retrieved_indices) == len(self.kv_cache) and len(retrieved_indices[0]) <= self.topk
                for i, layer_kv in enumerate(self.kv_cache):
                    assert layer_kv.block_size == self.n_frame_tokens, f'block_size: {layer_kv.block_size}, n_frame_tokens: {self.n_frame_tokens}'
                    retrieved_block_indices = [sorted(retrieved_indices[i])]
                    layer_kv.set_retrieved_block_indices(retrieved_block_indices)
                    layer_kv.compute_retrieved_attention = False
                out = self.language_model(input_ids=input_ids, position_ids=prompt_position_ids, use_cache=True, past_key_values=self.kv_cache)

                past_key_values = out.past_key_values  # Retrieved KV-Cache: L x 2 x (B, h, N, Dh)

            for i, layer_kv in enumerate(self.kv_cache):
                layer_kv.reset_retrieval()  # reset to default

        position_ids_start = getattr(self.language_model.base_model.layers[0].self_attn, 'position_ids_start_retrieved', None)
        if position_ids_start is not None:
            for layer_idx, model_layer in enumerate(self.language_model.base_model.layers):
                position_ids_start_tmp = model_layer.self_attn.position_ids_start_retrieved
                # device_map: each layer's tensor lives on its own GPU -> compare
                # as scalars, then pin the winner to the generation device
                if int(position_ids_start_tmp[0][0][0]) > int(position_ids_start[0][0][0]):
                    position_ids_start = position_ids_start_tmp
            position_ids_start = position_ids_start.to(device)
        else:
            position_ids_start = inputs['prompt_position_ids'][:, :, :1].to(device)

        for i in range(max_new_tokens):
            if i == 0:  # prefill
                assert 'prompt_input_ids' in inputs and 'prompt_position_ids' in inputs

                inputs_embeds = self.get_input_embeddings()(input_ids)
                prompt_position_ids = torch.arange(inputs_embeds.shape[-2], device=device) + position_ids_start

                out = self.language_model(
                    inputs_embeds=inputs_embeds, 
                    position_ids=prompt_position_ids, 
                    use_cache=True, 
                    past_key_values=past_key_values,
                    output_hidden_states=True,
                    )
                next_pos = prompt_position_ids[:, :, -1:] + 1
                past_key_values = out.past_key_values

                if getattr(out, 'logits', None) is not None:
                    logits = out.logits
                else:
                    logits = self.lm_head(out.last_hidden_state)

            else:  # decoding
                out = self.language_model(
                    input_ids=torch.as_tensor(
                        [[token]],
                        device=device,
                    ),
                    position_ids=next_pos,
                    use_cache=True,
                    past_key_values=past_key_values,
                )

                next_pos += 1
                past_key_values = out.past_key_values

                if getattr(out, 'logits', None) is not None:
                    logits = out.logits
                else:
                    logits = self.lm_head(out.last_hidden_state)

            last_token_logits = logits[0, -1, :]

            _, indices = torch.topk(last_token_logits, 2)
            tokens = [int(index) for index in indices.tolist()]
            token = tokens[0]

            output_ids.append(token)

            if token in stop_token_ids:
                stopped = True
            else:
                stopped = False

            if i == max_new_tokens - 1 or stopped:
                break

        output = self.processor.tokenizer.decode(
            output_ids,
            skip_special_tokens=True,
            spaces_between_special_tokens=False,
            clean_up_tokenization_spaces=True,
        )
        return output, understanding_start_layer_idx, understanding_end_layer_idx

    def clear_cache(self):
        self.kv_cache = None
        # Per-layer attn modules accumulate retrieval/RoPE state across decodes;
        # drop it so the next question starts clean.
        for layer in self.language_model.base_model.layers:
            attn = layer.self_attn
            for k in (
                'retrieved_position_embeddings', 'retrieval_stage',
                'decoding_stage', 'retrieval_logs', 'retrieved_block_indices',
                '_position_embedding_prompt', 'position_ids_start_retrieved',
            ):
                if hasattr(attn, k):
                    delattr(attn, k)
        self.language_model.base_model.token_count_list_cache = []
        self.language_model.base_model.position_ids_cache = []
        self.language_model.base_model.need_retrieve_flag = []
        # Run the cycle collector AFTER dropping references — kv_cache layer
        # objects may have parent/child cycles that delay tensor destruction.
        # Without this, the next video's deepcopy(init_prompt_kv_cache) peaks
        # on top of the previous video's still-resident KV tensors → OOM.
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    def calc_memory_usage(self):
        n_layers = len(self.kv_cache)
        memory = n_layers * self.kv_cache[0].calculate_cpu_memory()
        return memory


def load_model(model_path, n_init=None, n_local=None, topk=64, chunk_size=1, 
               early_layer_budget=0, retrieve_with_V_V=False,
               retrieval_by_voting=False, voting_layers_range=None, 
               enable_retoken=False, two_pass_inference=False):

    token_per_frame = 196
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if getattr(config.text_config, "rope_scaling", None) is None:
        config.text_config.rope_scaling = {
            "mrope_interleaved": True,
            "mrope_section": [24, 20, 20],
            "rope_type": "default",
        }
    model = qwen3_VL_ReToken.from_pretrained(
        model_path, 
        config=config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        n_frame_tokens=token_per_frame,
        n_local=n_local,
        topk=topk,
        chunk_size=chunk_size,
        early_layer_budget=early_layer_budget,
        retrieve_with_V_V=retrieve_with_V_V,
        retrieval_by_voting=retrieval_by_voting,
        voting_layers_range=list[int](voting_layers_range) if voting_layers_range is not None else [],
        enable_retoken=enable_retoken,
        two_pass_inference=two_pass_inference,
    )

    effective_topk = max(int(topk), early_layer_budget * 2) if two_pass_inference else int(topk)
    inf_llm_config = {
        'n_init': model.init_prompt_ids.shape[1] if n_init is None else n_init,
        'n_local': n_local,
        '_attn_implementation': 'flash_attention_2',
        'block_size': token_per_frame,
        'topk': effective_topk,
        'chunk_size': chunk_size,
        'max_cached_block': max(128, effective_topk) if two_pass_inference else 128,
        'exc_block_size': token_per_frame,
        'pin_memory': True,
    }

    # model.topk = int(topk)
    model.language_model = patch_retoken_hf_qwen(getattr(model, 'model', model.base_model).language_model, use_KV_manager=True, **inf_llm_config)

    for k, v in inf_llm_config.items():
        logger.info(f'{k}: {v}')

    logger.info(f'n_frame_tokens: {token_per_frame}')
    logger.info(f'retrieve_with_V_V: {model.retrieve_with_V_V}')
    logger.info('--------------------------------')

    logger.info(f'retrieval_by_voting: {model.retrieval_by_voting}')

    if model.retrieval_by_voting:
        logger.info(f'voting_layers_range: {model.voting_layers_range}')
        logger.info(f'two_pass_inference: {two_pass_inference}')
        logger.info(f'early_layer_budget: {model.early_layer_budget}')

    logger.info(f'enable_retoken: {model.enable_retoken}')

    model.eval()
    return model, model.processor
