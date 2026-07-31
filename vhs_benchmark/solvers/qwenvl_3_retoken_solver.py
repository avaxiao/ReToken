# https://github.com/huggingface/transformers/blob/0fa49db1205e0a2745161ccac46184e7e46b6e2b/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L1134

import torch
import copy
import numpy as np


from transformers.cache_utils import DynamicCache
from .base_solver import Solver
from qwen_vl_utils import process_vision_info
from model import qwen3_VL_retoken


# Solver names this file serves, and how each loads its model. The checkpoint
# comes from the solver config's `model_path`, not from here.
#   qwen3_VL_retoken -- the trained retrieval token
#   qwen3_VL_rekv    -- ReKV baseline: the same retrieval pipeline on the FROZEN
#                       base model, scoring by query.key instead of the learned
#                       token (the config sets enable_retoken: False). A separate
#                       name so the baseline writes to its own output directory.
MODELS_RETOKEN = {
    'qwen3_VL_retoken': {'load_func': qwen3_VL_retoken.load_model},
    'qwen3_VL_rekv': {'load_func': qwen3_VL_retoken.load_model},
}


class Qwen_3_VL_ReToken_Solver(Solver):
    def __init__(self, image_root, debug_mode, **config):
        super().__init__(image_root, debug_mode)

        self.solver_name = config.get("name", "qwen3_VL_retoken")
        self.config = config

        self.GT_test_mode = False
        self.topk = config["topk"]
        self.dtype = torch.float16

        # When topk is a list (multi-topk mode), use the largest int value for
        # initial buffer allocation so all topk values fit without re-allocation.
        # Float topk values (fractions like 0.5) are resolved to ints per-sample
        # in generate_multi_topk based on image_counts.
        from omegaconf import OmegaConf, ListConfig
        raw_topk = config["topk"]
        # Convert OmegaConf types to plain Python to avoid serialization issues
        if isinstance(raw_topk, ListConfig):
            raw_topk = OmegaConf.to_container(raw_topk, resolve=True)
        if isinstance(raw_topk, list):
            int_topks = [t for t in raw_topk if isinstance(t, int)]
            init_topk = max(int_topks) if int_topks else raw_topk[0]
        else:
            init_topk = raw_topk

        model_path = config.get("model_path", "Qwen/Qwen3-VL-8B-Instruct")
        load_func = MODELS_RETOKEN[self.solver_name]['load_func']

        n_local = int(config.get("n_local", 30000))
        videoqa_model, videoqa_processor = load_func(
            model_path=model_path,
            n_local=n_local,
            topk=init_topk,
            chunk_size=1,
            # Accept retrieve_with_V_V either top-level or under model_config, so
            # the same `solver.retrieve_with_V_V=...` override works on both
            # backbones (InternVL reads it top-level).
            retrieve_with_V_V=config.get(
                "retrieve_with_V_V",
                config["model_config"].get("retrieve_with_V_V", False)),
            retrieval_by_voting=config["model_config"].get("retrieval_by_voting", True),
            voting_layers_range=config["model_config"].get("voting_layers_range", None),
            enable_retoken=config["model_config"].get("enable_retoken", True),
            two_pass_inference=config["model_config"].get("two_pass_inference", True),
            early_layer_budget=config["model_config"].get("early_layer_budget", 256),
        )
        self.qa_model = videoqa_model

        self.qa_model.clear_cache()
        self.qa_model.encode_init_prompt()

        self.processor = videoqa_processor
        self.encode_chunk_size = config.get("encode_chunk_size", 128)
        # Retrieval-only: score blocks with the NEEDLE (the target object) as the
        # query instead of the full question. The answer is still decoded from
        # the question, so this changes retrieval quality only -- it isolates how
        # much of a baseline's recall loss comes from the query being a sentence
        # rather than the object being looked for.
        self.use_needle_query = bool(config.get("use_needle_query", False))


    def get_gt_retrieved_idx(self, n_init, pos, split_sizes, encode_input_ids=None, trained_module=""):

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

        prev = n_init
        token_count_list_cache = []
        need_retrieve_flag = []

        for idx, (start, end) in enumerate(segments):
            split_size = end - start
            assert split_size == split_sizes[idx]

            gap = start - prev
            if gap > 0:
                token_count_list_cache.append(gap)
                need_retrieve_flag.append(False)

            token_count_list_cache.append(split_size)
            need_retrieve_flag.append(True)

            if idx == self.gt_pos_idx:
                self.gt_retrieved_idx = len(need_retrieve_flag) - 1

            # each frame's patches in the embedding (before <vision_end>).
            prev = end

        # (the INSERTED token was already appended above, so this is just the plain ve)
        need_retrieve_flag = np.array(need_retrieve_flag, dtype=bool)

        true_id = {}
        k = 0
        for i, v in enumerate(need_retrieve_flag):
            if v:
                true_id[i] = k
                k += 1
            else:
                true_id[i] = -1

        return need_retrieve_flag, token_count_list_cache, true_id

    def _preprocess_chunk(self, chunk_image_paths, prompt_text="placeholder"):
        """Build processor inputs for a chunk of images."""
        messages = [{"role": "user", "content": []}]
        for img_path in chunk_image_paths:
            messages[0]["content"].append({"type": "image", "image": img_path})
        messages[0]["content"].append({"type": "text", "text": prompt_text})
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        )
        return inputs

    @torch.inference_mode()
    def _encode_images_chunked(self, image_paths, prompt):
        """Encode images in chunks with correct cross-chunk position IDs.

        Populates the KV cache, token_count_list_cache, position_ids_cache,
        and need_retrieve_flag on the model, exactly as the single-pass path does.

        Returns:
            (position_ids_full, pos_full, inputs_full, split_sizes_all, true_id_merged)
            where position_ids_full and inputs_full are for the FULL sequence
            (needed for prompt_position_ids after encoding).
        """
        trained_module = getattr(self.qa_model.model.config, "trained_module", "")
        visual = getattr(self.qa_model, "visual", self.qa_model.model.visual)
        merge_size = visual.spatial_merge_size
        image_token_id = self.qa_model.model.config.image_token_id

        # Reset state
        self.qa_model.language_model.base_model.token_count_list_cache = []
        self.qa_model.language_model.base_model.position_ids_cache = []
        self.qa_model.language_model.base_model.need_retrieve_flag = []

        self.qa_model.kv_cache = copy.deepcopy(self.qa_model.init_prompt_kv_cache)
        init_prompt_len = self.qa_model.init_prompt_ids.shape[-1]
        next_pos_id = init_prompt_len

        n_images = len(image_paths)
        chunk_size = self.encode_chunk_size
        all_split_sizes = []
        all_true_id = {}
        all_token_grid_thw = []  # accumulated per-image grid dims
        frame_counter = 0  # global frame index across chunks

        for chunk_start in range(0, n_images, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n_images)
            chunk_paths = image_paths[chunk_start:chunk_end]
            n_chunk = chunk_start // chunk_size

            inputs = self._preprocess_chunk(chunk_paths).to("cuda")

            pixel_values = inputs["pixel_values"].to(self.qa_model.device, self.qa_model.dtype)
            image_grid_thw = inputs["image_grid_thw"].to(self.qa_model.device)

            # Vision encoder
            raw_output = visual(pixel_values, grid_thw=image_grid_thw)
            try:
                image_embeds, deepstack_visual_embeds = raw_output
            except (TypeError, ValueError):
                image_embeds = raw_output['pooler_output']
                deepstack_visual_embeds = raw_output['deepstack_features']

            split_sizes = (image_grid_thw.prod(-1) // merge_size**2).tolist()
            all_split_sizes.extend(split_sizes)

            # Accumulate per-image token grid dims for retrieval
            chunk_token_grid_thw = image_grid_thw.clone()
            chunk_token_grid_thw[:, 1:] = chunk_token_grid_thw[:, 1:] // merge_size
            all_token_grid_thw.extend(chunk_token_grid_thw.tolist())

            # Position IDs for this chunk's full input
            try:
                position_ids, rope_deltas = self.qa_model.base_model.get_rope_index(
                    input_ids=inputs["input_ids"],
                    image_grid_thw=image_grid_thw,
                )
            except:
                position_ids, rope_deltas = self.qa_model.base_model.get_rope_index(
                    input_ids=inputs["input_ids"],
                    image_grid_thw=image_grid_thw,
                    mm_token_type_ids=getattr(inputs, 'mm_token_type_ids', None),
                )

            # Find image token positions
            mask = inputs["input_ids"].squeeze(0).eq(image_token_id)
            pos = mask.nonzero(as_tuple=False).flatten()
            image_start = pos[0].item()

            # Determine encode range (same logic as retoken_vqa)
            if n_chunk == 0:
                encode_start = image_start  # <vision_start> is in init prompt
            else:
                encode_start = image_start - 1  # include <vision_start>

            is_final_chunk = (chunk_end >= n_images)
            encode_end = pos[-1].item() + 1
            # Include trailing <vision_end> for non-final chunks to match single-pass
            if not is_final_chunk:
                encode_end += 1

            # Build embeddings
            encode_input_ids = inputs["input_ids"][:, encode_start:encode_end]
            encode_embeds = self.qa_model.get_input_embeddings()(encode_input_ids)
            image_mask, _ = self.qa_model.base_model.get_placeholder_mask(
                encode_input_ids, inputs_embeds=encode_embeds, image_features=image_embeds
            )
            encode_embeds = encode_embeds.masked_scatter(image_mask, image_embeds)

            # Deepstack
            deepstack_visual_embeds = [
                torch.zeros_like(encode_embeds)[0].masked_scatter(
                    image_mask[0], embed.to(encode_embeds.device, encode_embeds.dtype)
                )
                for embed in deepstack_visual_embeds
            ]

            # Position IDs for encode range
            position_ids_cache = position_ids[:, :, encode_start:encode_end]

            pos_at_start = position_ids[0, 0, encode_start].item()
            pos_offset = next_pos_id - pos_at_start
            position_ids_cache = position_ids_cache + pos_offset

            # Token count list and need_retrieve_flag for this chunk
            # Adjust pos to be relative to encode_start for get_gt_retrieved_idx
            # We need to temporarily set gt_pos_idx for the chunk-local frame indices
            saved_gt_pos_idx = self.gt_pos_idx
            # Remap gt_pos_idx to chunk-local index
            if chunk_start <= self.gt_pos_idx < chunk_end:
                self.gt_pos_idx = self.gt_pos_idx - chunk_start
            else:
                self.gt_pos_idx = -1  # not in this chunk

            need_retrieve_flag, token_count_list_cache, chunk_true_id = self.get_gt_retrieved_idx(
                encode_start,  # n_init equivalent for chunk
                pos, split_sizes, encode_input_ids=encode_input_ids, trained_module=trained_module)

            self.gt_pos_idx = saved_gt_pos_idx

            # Add trailing <vision_end> entry for non-final chunks
            if not is_final_chunk:
                token_count_list_cache.append(1)
                need_retrieve_flag = np.append(need_retrieve_flag, False)
                chunk_true_id[len(need_retrieve_flag) - 1] = -1

            # Offset gt_retrieved_idx to global block index
            existing_len = sum(len(f) for f in self.qa_model.language_model.base_model.need_retrieve_flag)
            if chunk_start <= self.gt_pos_idx < chunk_end:
                self.gt_retrieved_idx += existing_len

            # Merge true_id into global map
            for local_idx, global_frame in chunk_true_id.items():
                if global_frame >= 0:
                    all_true_id[local_idx + existing_len] = global_frame + frame_counter
                else:
                    all_true_id[local_idx + existing_len] = -1

            self.qa_model.language_model.base_model.position_ids_cache.append(position_ids_cache)
            self.qa_model.language_model.base_model.token_count_list_cache.append(token_count_list_cache)
            self.qa_model.language_model.base_model.need_retrieve_flag.append(need_retrieve_flag)

            # LM forward for this chunk
            output = self.qa_model.language_model(
                inputs_embeds=encode_embeds, deepstack_visual_embeds=deepstack_visual_embeds,
                position_ids=position_ids_cache, past_key_values=self.qa_model.kv_cache,
                use_cache=True, output_hidden_states=True)

            self.qa_model.kv_cache = output.past_key_values

            # Update next_pos_id for the following chunk
            next_pos_id = position_ids_cache.max().item() + 1
            frame_counter += len(chunk_paths)

        # Build prompt info WITHOUT reprocessing all images (avoids OOM for 1000+ images).
        # The KV cache has: <|im_start|>user\n<|vision_start|> + [vision tokens per chunk]
        # We need: <|vision_end|>\n{prompt}<|im_end|>\n<|im_start|>assistant\n
        suffix = getattr(self.qa_model, 'init_prompt_suffix', '<|im_end|>\n<|im_start|>assistant\n')
        formatted_prompt = f"<|vision_end|>{prompt}{suffix}"
        prompt_tokens = self.processor.tokenizer(formatted_prompt, add_special_tokens=False).input_ids
        prompt_input_ids = torch.as_tensor([prompt_tokens], device=self.qa_model.device)

        # Position IDs for prompt: continue from last cached position
        pos_cache = self.qa_model.language_model.base_model.position_ids_cache
        if pos_cache and len(pos_cache) > 0:
            all_pos = torch.cat(pos_cache, dim=-1)
            max_pos = all_pos.max().item() + 1
        else:
            max_pos = next_pos_id
        q_len = len(prompt_tokens)
        positions = torch.arange(q_len, device=self.qa_model.device) + max_pos
        prompt_position_ids = positions.unsqueeze(0).unsqueeze(0).expand(3, 1, -1)

        token_grid_thw = all_token_grid_thw

        return prompt_input_ids, prompt_position_ids, token_grid_thw, all_split_sizes, all_true_id

    @torch.inference_mode()
    def generate(self, prompt, image_paths):
        recall_list = []
        topk_list = []
        log = {}
        understanding_start_layer_idx, understanding_end_layer_idx = None, None

        use_chunked = len(image_paths) > self.encode_chunk_size

        if use_chunked:
            chunked_prompt_input_ids, chunked_prompt_position_ids, token_grid_thw, split_sizes, true_id = \
                self._encode_images_chunked(image_paths, prompt)
        else:
            messages = [{"role": "user", "content": []}]
            for idx, image_path in enumerate(image_paths):
                messages[0]["content"].append({"type": "image", "image": image_path})
            messages[0]["content"].append({"type": "text", "text": prompt})

            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")

            self.qa_model.language_model.base_model.token_count_list_cache = []
            self.qa_model.language_model.base_model.position_ids_cache = []
            self.qa_model.language_model.base_model.need_retrieve_flag = []

            pixel_values = inputs["pixel_values"].to(self.qa_model.device, self.qa_model.dtype)
            image_grid_thw = inputs["image_grid_thw"].to(self.qa_model.device)

            output = getattr(self.qa_model, "visual", self.qa_model.model.visual)(pixel_values, grid_thw=image_grid_thw)
            try:
                image_embeds, deepstack_visual_embeds = output
                position_ids, rope_deltas = self.qa_model.base_model.get_rope_index(
                    input_ids=inputs["input_ids"],
                    image_grid_thw=getattr(inputs, 'image_grid_thw', None),
                    video_grid_thw=getattr(inputs, 'video_grid_thw', None),
                    attention_mask=getattr(inputs, 'attention_mask', None),
                )
            except:
                image_embeds, deepstack_visual_embeds = output['pooler_output'], output['deepstack_features']
                position_ids, rope_deltas = self.qa_model.base_model.get_rope_index(
                    input_ids=inputs["input_ids"],
                    image_grid_thw=getattr(inputs, 'image_grid_thw', None),
                    video_grid_thw=getattr(inputs, 'video_grid_thw', None),
                    attention_mask=getattr(inputs, 'attention_mask', None),
                    mm_token_type_ids=getattr(inputs, 'mm_token_type_ids', None),
                )

            split_sizes = (image_grid_thw.prod(-1) // getattr(self.qa_model, "visual", self.qa_model.model.visual).spatial_merge_size**2).tolist()
            self.qa_model.base_model.rope_deltas = rope_deltas

            self.qa_model.kv_cache = copy.deepcopy(self.qa_model.init_prompt_kv_cache)
            if isinstance(self.qa_model.init_prompt_kv_cache, DynamicCache):
                n_init = self.qa_model.init_prompt_kv_cache[0][0].shape[-2]
            else:
                n_init = self.qa_model.kv_cache[0].n_init

            image_token_id = self.qa_model.model.config.image_token_id
            mask = inputs["input_ids"].squeeze(0).eq(image_token_id)
            pos = mask.nonzero(as_tuple=False).flatten()
            image_start_idx = pos[0].item()
            assert image_start_idx == n_init

            trained_module = getattr(self.qa_model.model.config, "trained_module", "")

            encode_end = pos[-1].item() + 1

            encode_input_ids = inputs["input_ids"][:, n_init: encode_end]
            encode_embeds = self.qa_model.get_input_embeddings()(encode_input_ids)
            image_mask, _ = self.qa_model.base_model.get_placeholder_mask(
                    encode_input_ids, inputs_embeds=encode_embeds, image_features=image_embeds
                )
            encode_embeds = encode_embeds.masked_scatter(image_mask, image_embeds)

            deepstack_visual_embeds = [torch.zeros_like(encode_embeds)[0].masked_scatter(image_mask, embed) for embed in deepstack_visual_embeds]

            position_ids_cache = position_ids[:, :, n_init : encode_end]
            need_retrieve_flag, token_count_list_cache, true_id = self.get_gt_retrieved_idx(
                n_init, pos, split_sizes, encode_input_ids=encode_input_ids, trained_module=trained_module)
            self.qa_model.language_model.base_model.position_ids_cache.append(position_ids_cache)
            self.qa_model.language_model.base_model.token_count_list_cache.append(token_count_list_cache)
            self.qa_model.language_model.base_model.need_retrieve_flag.append(need_retrieve_flag)
            assert self.qa_model.n_local >= encode_embeds.shape[1], f'n_local: {self.qa_model.n_local}, encode_embeds.shape[1]: {encode_embeds.shape[1]}'

            output = self.qa_model.language_model(
                inputs_embeds=encode_embeds, deepstack_visual_embeds=deepstack_visual_embeds,
                position_ids=position_ids_cache, past_key_values=self.qa_model.kv_cache, use_cache=True, output_hidden_states=True)

            self.qa_model.kv_cache = output.past_key_values

            image_grid_thw = image_grid_thw.to(self.qa_model.device)
            token_grid_thw = image_grid_thw // getattr(self.qa_model, "visual", self.qa_model.model.visual).spatial_merge_size
            token_grid_thw[:, :1] = image_grid_thw[:, :1]

        if self.use_needle_query and getattr(self, "needle", None):
            retrieval_query = str(self.needle)
        else:
            retrieval_query = prompt.split(':')[-1].strip()

        if use_chunked:
            prompt_input_ids = chunked_prompt_input_ids
            prompt_position_ids = chunked_prompt_position_ids
            grid_thw_list = token_grid_thw  # already a list
        else:
            prompt_input_ids = inputs["input_ids"][:, pos[-1].item() + 1 : ]
            prompt_position_ids = position_ids[:, :, pos[-1].item() + 1: ]
            grid_thw_list = token_grid_thw.tolist()

        inputs_generation = {
            "retrieval_query": retrieval_query,
            "prompt_input_ids": prompt_input_ids,
            "prompt_position_ids": prompt_position_ids,
            "token_grid_thw": grid_thw_list
        }

        if getattr(self, 'GT_test_mode', False):
            retrieved_indices = [[self.gt_retrieved_idx]]
        else:
            retrieved_indices = None

        response, understanding_start_layer_idx, understanding_end_layer_idx = self.qa_model.question_answering(inputs_generation, max_new_tokens=16, retrieved_indices=retrieved_indices)

        for layer_idx, decoder_layer in enumerate(self.qa_model.language_model.base_model.layers):
            retrieved_block_indices = getattr(decoder_layer.self_attn, "retrieved_block_indices", None)
            two_pass_inference = getattr(decoder_layer.self_attn, "two_pass_inference", False)

            if retrieved_block_indices is not None and not two_pass_inference:
                if len(true_id) > 0:
                    retrieved_block_indices = [[true_id[id] for id in retrieved_block_indices[0]]]
                if self.gt_pos_idx in retrieved_block_indices[0]:
                    recall_list.append((layer_idx, 1))
                else:
                    recall_list.append((layer_idx, 0))

        retrieved_times = getattr(self.qa_model, "retrieved_times", None)
        if retrieved_times is not None:
            try:
                retrieved_topk_idx = list(retrieved_times.keys()).index(self.gt_retrieved_idx)
                topk_list.append(retrieved_topk_idx)
            except:
                pass

        if len(recall_list) > 0 or len(topk_list) > 0:
            log["recall_list"] = recall_list if len(recall_list) > 0 else None
            log["topk_list"] = topk_list if len(topk_list) > 0 else None

        if understanding_start_layer_idx is not None and understanding_end_layer_idx is not None:
            log["layer_range"] = (understanding_start_layer_idx, understanding_end_layer_idx)

        if len(log) == 0:
            log = None

        return response, log

    @torch.inference_mode()
    def generate_multi_topk(self, prompt, image_paths, topk_values, cot_query=None):
        """Encode vision tokens once, then run retrieval+decode for each topk value.

        Returns:
            dict mapping topk_value -> (response, log)
        """
        use_chunked = len(image_paths) > self.encode_chunk_size

        if use_chunked:
            # === CHUNKED ENCODE ===
            chunked_prompt_input_ids, chunked_prompt_position_ids, token_grid_thw, split_sizes, true_id = \
                self._encode_images_chunked(image_paths, prompt)
        else:
            # === SINGLE-PASS ENCODE ===
            messages = [{"role": "user", "content": []}]
            for idx, image_path in enumerate(image_paths):
                messages[0]["content"].append({"type": "image", "image": image_path})
            messages[0]["content"].append({"type": "text", "text": prompt})

            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text], images=image_inputs, videos=video_inputs,
                padding=True, return_tensors="pt",
            ).to("cuda")

            self.qa_model.language_model.base_model.token_count_list_cache = []
            self.qa_model.language_model.base_model.position_ids_cache = []
            self.qa_model.language_model.base_model.need_retrieve_flag = []

            pixel_values = inputs["pixel_values"].to(self.qa_model.device, self.qa_model.dtype)
            image_grid_thw = inputs["image_grid_thw"].to(self.qa_model.device)

            output = getattr(self.qa_model, "visual", self.qa_model.model.visual)(pixel_values, grid_thw=image_grid_thw)
            try:
                image_embeds, deepstack_visual_embeds = output
                position_ids, rope_deltas = self.qa_model.base_model.get_rope_index(
                    input_ids=inputs["input_ids"],
                    image_grid_thw=getattr(inputs, 'image_grid_thw', None),
                    video_grid_thw=getattr(inputs, 'video_grid_thw', None),
                    attention_mask=getattr(inputs, 'attention_mask', None),
                )
            except:
                image_embeds, deepstack_visual_embeds = output['pooler_output'], output['deepstack_features']
                position_ids, rope_deltas = self.qa_model.base_model.get_rope_index(
                    input_ids=inputs["input_ids"],
                    image_grid_thw=getattr(inputs, 'image_grid_thw', None),
                    video_grid_thw=getattr(inputs, 'video_grid_thw', None),
                    attention_mask=getattr(inputs, 'attention_mask', None),
                    mm_token_type_ids=getattr(inputs, 'mm_token_type_ids', None),
                )

            split_sizes = (image_grid_thw.prod(-1) // getattr(self.qa_model, "visual", self.qa_model.model.visual).spatial_merge_size**2).tolist()
            self.qa_model.base_model.rope_deltas = rope_deltas

            self.qa_model.kv_cache = copy.deepcopy(self.qa_model.init_prompt_kv_cache)
            if isinstance(self.qa_model.init_prompt_kv_cache, DynamicCache):
                n_init = self.qa_model.init_prompt_kv_cache[0][0].shape[-2]
            else:
                n_init = self.qa_model.kv_cache[0].n_init

            image_token_id = self.qa_model.model.config.image_token_id
            mask = inputs["input_ids"].squeeze(0).eq(image_token_id)
            pos = mask.nonzero(as_tuple=False).flatten()
            assert pos[0].item() == n_init

            trained_module = getattr(self.qa_model.model.config, "trained_module", "")

            encode_end = pos[-1].item() + 1

            encode_input_ids = inputs["input_ids"][:, n_init: encode_end]
            encode_embeds = self.qa_model.get_input_embeddings()(encode_input_ids)
            image_mask, _ = self.qa_model.base_model.get_placeholder_mask(
                encode_input_ids, inputs_embeds=encode_embeds, image_features=image_embeds
            )
            encode_embeds = encode_embeds.masked_scatter(image_mask, image_embeds)

            deepstack_visual_embeds = [torch.zeros_like(encode_embeds)[0].masked_scatter(image_mask, embed) for embed in deepstack_visual_embeds]

            position_ids_cache = position_ids[:, :, n_init: encode_end]
            need_retrieve_flag, token_count_list_cache, true_id = self.get_gt_retrieved_idx(
                n_init, pos, split_sizes, encode_input_ids=encode_input_ids, trained_module=trained_module)
            self.qa_model.language_model.base_model.position_ids_cache.append(position_ids_cache)
            self.qa_model.language_model.base_model.token_count_list_cache.append(token_count_list_cache)
            self.qa_model.language_model.base_model.need_retrieve_flag.append(need_retrieve_flag)

            output = self.qa_model.language_model(
                inputs_embeds=encode_embeds, deepstack_visual_embeds=deepstack_visual_embeds,
                position_ids=position_ids_cache, past_key_values=self.qa_model.kv_cache,
                use_cache=True, output_hidden_states=True)

            self.qa_model.kv_cache = output.past_key_values

            token_grid_thw = image_grid_thw // getattr(self.qa_model, "visual", self.qa_model.model.visual).spatial_merge_size
            token_grid_thw[:, :1] = image_grid_thw[:, :1]

        if self.use_needle_query and getattr(self, "needle", None):
            retrieval_query = str(self.needle)
        else:
            retrieval_query = prompt.split(':')[-1].strip()

        if use_chunked:
            prompt_input_ids = chunked_prompt_input_ids
            prompt_position_ids = chunked_prompt_position_ids
            grid_thw_list = token_grid_thw  # already a list
        else:
            prompt_input_ids = inputs["input_ids"][:, pos[-1].item() + 1:]
            prompt_position_ids = position_ids[:, :, pos[-1].item() + 1:]
            grid_thw_list = token_grid_thw.tolist()

        inputs_generation = {
            "retrieval_query": retrieval_query if cot_query is None else cot_query,
            "prompt_input_ids": prompt_input_ids,
            "prompt_position_ids": prompt_position_ids,
            "token_grid_thw": grid_thw_list
        }

        if getattr(self, 'GT_test_mode', False):
            retrieved_indices = [[self.gt_retrieved_idx]]
        else:
            retrieved_indices = None

        # === RETRIEVE + DECODE PER TOPK ===
        results = {}
        for tk in topk_values:

            if tk == 'GT':
                tk_retrieved_indices = [[self.gt_retrieved_idx]]
                resolved_topk = 1
            else:
                tk_retrieved_indices = retrieved_indices
                if isinstance(tk, float) and tk < 1:
                    resolved_topk = max(1, int(self.image_counts * tk))
                else:
                    resolved_topk = int(tk)

            self.qa_model.topk = resolved_topk
            self.qa_model.language_model.inf_llm_config.update({'topk': resolved_topk})
            # two_pass_inference (broad early_layer_budget retrieval) is enabled ONLY
            # voting_layers == retrieval_layer_idx (e.g. [0,9,19,35] multi-layer, [35]
            # single-layer). Fall back to the old contiguous rule if voting_layers unset.
            voting_layers = getattr(self.qa_model, "voting_layers", None)
            vlr = getattr(self.qa_model, "voting_layers_range", []) or []
            ms = self.config['model_config']['two_pass_inference']
            for layer_idx, layer_kv in enumerate(self.qa_model.kv_cache):
                layer_kv.retrieved_block_indices = None
                layer_kv.compute_retrieved_attention = True
                if ms and tk != 'GT':
                    if voting_layers is not None:
                        is_unvoting = layer_idx not in voting_layers
                    elif len(vlr) > 0:
                        is_unvoting = layer_idx < vlr[0]
                    else:
                        is_unvoting = False
                    layer_kv.topk = self.config['model_config']['early_layer_budget'] if is_unvoting else resolved_topk
                else:
                    # two_pass_inference off (single-pass): every layer retrieves its own top-k
                    layer_kv.topk = resolved_topk

            response, understanding_start_layer_idx, understanding_end_layer_idx = \
                self.qa_model.question_answering(inputs_generation, max_new_tokens=16, retrieved_indices=tk_retrieved_indices)

            recall_list = []
            topk_list = []
            log = {"topk": tk}

            # Record recall at every layer that produced its own retrieval; the
            # `not two_pass_inference` gate skips un-voting layers.
            for layer_idx, decoder_layer in enumerate(self.qa_model.language_model.base_model.layers):
                rbi = getattr(decoder_layer.self_attn, "retrieved_block_indices", None)
                two_pass_inference = getattr(decoder_layer.self_attn, "two_pass_inference", False)

                if rbi is not None and not two_pass_inference:
                    if len(true_id) > 0:
                        rbi = [[true_id[id] for id in rbi[0]]]

                    if self.gt_pos_idx in rbi[0]:
                        recall_list.append((layer_idx, 1))
                    else:
                        recall_list.append((layer_idx, 0))
                # No break: every layer retrieves independently, so recall is
                # recorded per layer and averaged (see report_recall).

            retrieved_times = getattr(self.qa_model, "retrieved_times", None)
            if retrieved_times is not None:
                try:
                    retrieved_topk_idx = list(retrieved_times.keys()).index(self.gt_retrieved_idx)
                    topk_list.append(retrieved_topk_idx)
                except:
                    pass

            log["recall_list"] = recall_list if recall_list else None
            log["topk_list"] = topk_list if topk_list else None
            if understanding_start_layer_idx is not None:
                log["layer_range"] = (understanding_start_layer_idx, understanding_end_layer_idx)

            results[tk] = (response, log)

        return results
