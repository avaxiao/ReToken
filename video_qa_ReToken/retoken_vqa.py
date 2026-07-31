"""
ReToken video QA: Qwen3-VL with learned retrieval tokens over an ReToken KV cache.

Unlike training-free retrieval baselines:
  - Model: Qwen3-VL-8B fine-tuned with a learned retrieval token
  - Encoding: chunked forward passes, each chunk through vision encoder + LM
  - Retrieval: driven by the learned retrieval token, not cosine similarity on raw KV keys
  - KV cache: blocks offloaded to CPU automatically (max_cached_block=128);
    only topk blocks loaded to GPU during retrieval

Encoding flow (per video):
  For each chunk of frames:
    1. Processor: PIL images → pixel_values, image_grid_thw, input_ids
    2. Vision encoder: pixel_values → image_embeds, deepstack_visual_embeds
    3. get_rope_index on input_ids → multi-RoPE position IDs
    4. Extract vision-only positions and embeddings (no template tokens)
    6. Language model forward → KV cache grows (old blocks offloaded to CPU)
  End: full video encoded in KV cache

QA flow (per question):
  1. Build inputs_generation with retrieval_query, prompt_input_ids, prompt_position_ids
  2. question_answering() does retrieval (voting) + generation
  3. reset_retrieval() restores KV cache state between questions
"""

import copy

import numpy as np
import torch
from PIL import Image
from logzero import logger

from qwen_vl_utils import process_vision_info

from model import qwen3_VL_retoken
from model.attention.qwen_retoken_kv_cache_manager import VectorTensor
from video_qa_ReToken.base import BaseVQA



# Defaults for the trained ReToken model. Keep these in sync with
# vhs_benchmark/conf/solver/qwenvl_3_retoken.yaml -- 256 is the value the
# published numbers were produced with. --early_layer_budget overrides it.

DEFAULT_MODEL_PATH = "AvaXiao/ReToken-Qwen3VL-8B"
DEFAULT_MODEL_CONFIG = {
    'enable_retoken': True,
    'retrieval_by_voting': True,
    'two_pass_inference': True,
    'early_layer_budget': 256,
    'retrieve_with_V_V': False,
    'voting_layers_range': None,
}


# when normalize=True. Apply L2 normalization instead (same effect for cosine sim).
_orig_get_cosine_similarity = VectorTensor.get_cosine_similarity
def _patched_get_cosine_similarity(self, tensor, head_num, dim_head, normalize=False, q_norm=None, k_norm=None):
    if tensor.dim() > 1:
        tensor = tensor.reshape(-1)
    # Handle GQA dimension mismatch: query may have num_kv_heads
    # (e.g. 8*128=1024) while block_k stores num_heads (32*128=4096).
    if tensor.size(0) != self.hidden_size and tensor.size(0) < self.hidden_size:
        query_heads = tensor.size(0) // dim_head
        stored_heads = self.hidden_size // dim_head
        if stored_heads % query_heads == 0:
            num_group = stored_heads // query_heads
            tensor = tensor.view(query_heads, 1, dim_head).expand(query_heads, num_group, dim_head).reshape(-1)
            head_num = stored_heads  # update for normalize path
    # V_V stores num_kv_heads-sized representatives while the call site passes
    # unit_size=num_heads; trust the stored width.
    actual_heads = self.hidden_size // dim_head
    if head_num != actual_heads and tensor.size(0) == self.hidden_size:
        head_num = actual_heads
    if normalize:
        key = self.data[:self.length].float()
        query = tensor[None, :].float()
        key = key.reshape(-1, head_num, dim_head)
        key = torch.nn.functional.normalize(key, p=2, dim=-1)
        key = key.reshape(-1, head_num * dim_head)
        query = query.reshape(-1, head_num, dim_head)
        query = torch.nn.functional.normalize(query, p=2, dim=-1)
        query = query.reshape(1, -1)
        logits = torch.matmul(query, key.T)[0]
        assert logits.dim() == 1 and logits.size(0) == self.length
        return logits
    return _orig_get_cosine_similarity(self, tensor, head_num, dim_head, normalize, q_norm=q_norm, k_norm=k_norm)
VectorTensor.get_cosine_similarity = _patched_get_cosine_similarity


def load_retoken_model(model_path=DEFAULT_MODEL_PATH, topk=64, n_local=30000,
                          model_config=None, early_layer_budget=None):
    """Load the Qwen3-VL model with retrieval token.

    `early_layer_budget` (when not None) overrides the cfg default and
    flows into qwen3_VL_retoken.load_model so that `max_cached_block` is
    sized correctly BEFORE the lazy `cuda_cache` is created in
    encode_init_prompt(). Otherwise the cache pool is fixed too small and
    `cuda_cache.alloc()` will assert mid-run on long videos with many
    offloaded blocks.
    """
    cfg = {**DEFAULT_MODEL_CONFIG, **(model_config or {})}
    if early_layer_budget is not None:
        cfg['early_layer_budget'] = int(early_layer_budget)

    qa_model, processor = qwen3_VL_retoken.load_model(
        model_path=model_path,
        n_local=n_local,
        topk=topk,
        chunk_size=1,
        retrieve_with_V_V=cfg['retrieve_with_V_V'],
        retrieval_by_voting=cfg['retrieval_by_voting'],
        voting_layers_range=cfg.get('voting_layers_range', None),
        enable_retoken=cfg['enable_retoken'],
        two_pass_inference=cfg['two_pass_inference'],
        early_layer_budget=cfg['early_layer_budget'],
    )
    qa_model.clear_cache()
    qa_model.encode_init_prompt()

    return qa_model, processor


class ReTokenVQA(BaseVQA):
    """
    Video QA with Qwen3-VL trained retrieval token.
    Encodes frames in chunks (like LLaVA-OneVision) with RVT insertion.
    KV cache blocks are offloaded to CPU automatically.
    """

    def __init__(self, anno, save_dir, sample_fps,
                 qa_model, qa_processor,
                 encode_chunk_size=100,
                 target_pixels=None,
                 merge_template_blocks=True,
                 **kwargs):
        super().__init__(anno, save_dir, sample_fps, qa_model, qa_processor, **kwargs)
        self.processor = qa_processor
        self.encode_chunk_size = encode_chunk_size
        self.merge_template_blocks = merge_template_blocks
        # 196 tokens/frame: 196 * spatial_merge_size^2 * patch_size^2 = 196*4*196
        self.target_pixels = target_pixels or 196 * 4 * 196  # 153664
        # Store per-frame grid dimensions (after spatial merge) for token_grid_thw
        self._frame_grid_thw = []

    # ------------------------------------------------------------------
    # Chunked video encoding (follows VHS benchmark solver approach)
    # ------------------------------------------------------------------

    def _preprocess_chunk(self, chunk_frames):
        """CPU-only preprocessing: PIL conversion, processor call, process_vision_info.
        Returns the processor outputs dict (on CPU) ready to move to GPU.

        Each frame is processed independently (no temporal merging), batched into
        a single processor call.
        """
        pil_images = [Image.fromarray(f) for f in chunk_frames]
        target_pixels = self.target_pixels

        content = [
            {"type": "image", "image": img,
             "min_pixels": target_pixels, "max_pixels": target_pixels}
            for img in pil_images
        ]
        content.append({"type": "text", "text": "placeholder"})

        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        processor_kwargs = dict(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        )
        inputs = self.processor(**processor_kwargs)
        return inputs

    @torch.inference_mode()
    def _encode_frames(self, video_frames):
        """
        Encode all video frames into the KV cache, chunk by chunk.
        Uses video mode with temporal merging (factor 2) for efficiency.
        CPU preprocessing is done upfront for all chunks to maximize GPU utilization.

        Returns the number of KV blocks (temporal groups), not raw frames.
        """
        n_frames = len(video_frames)
        trained_module = getattr(self.qa_model.model.config, "trained_module", "")
        visual = getattr(self.qa_model, "visual", self.qa_model.model.visual)

        # Reset state
        self.qa_model.language_model.base_model.token_count_list_cache = []
        self.qa_model.language_model.base_model.position_ids_cache = []
        self.qa_model.language_model.base_model.need_retrieve_flag = []
        self._frame_grid_thw = []

        self.qa_model.kv_cache = copy.deepcopy(self.qa_model.init_prompt_kv_cache)
        pin_memory_policy = getattr(self.qa_model, "_retoken_pin_memory", None)
        if pin_memory_policy is not None:
            for layer_kv in self.qa_model.kv_cache:
                if hasattr(layer_kv, "pin_memory"):
                    layer_kv.pin_memory = bool(pin_memory_policy)

        # Precompute global Qwen MRoPE positions for the actual encoded token
        # stream once, then slice per chunk. This keeps encode_chunk_size from
        # changing temporal/spatial position ids.
        self._global_chunk_position_ids = []

        # --- Precompute all processor outputs on CPU first ---
        # This gives us every chunk's input_ids/grid_thw before the first LM
        # forward, so global position ids can be computed once and sliced.
        # Video mode uses temporal_patch_size=2, so the processor pads odd frame
        # counts to even. We keep chunk_size even to avoid surprises.
        chunk_size = self.encode_chunk_size
        chunk_ranges = []
        for start in range(0, n_frames, chunk_size):
            end = min(start + chunk_size, n_frames)
            chunk_ranges.append((start, end))

        chunk_inputs = []
        for start, end in chunk_ranges:
            chunk_inputs.append(
                self._preprocess_chunk(video_frames[start:end])
            )
        self._prepare_global_chunk_position_ids(chunk_inputs, trained_module)
        for i, ((start, end), inputs) in enumerate(zip(chunk_ranges, chunk_inputs)):
            is_final_chunk = (i == len(chunk_ranges) - 1)
            self._encode_frame_chunk(
                i, inputs, trained_module, visual,
                is_final_chunk=is_final_chunk,
            )
            # Defragment the caching allocator: alloc/free churn across chunks
            # fragments GPU memory, so a late offload can fail with gigabytes
            # nominally free. Result-neutral, and every 8 chunks costs nothing.
            if (i + 1) % 8 == 0:
                torch.cuda.empty_cache()
            logger.debug(
                f"Encoded frames {start}-{end} "
                f"(KV cache: {self.qa_model.calc_memory_usage() / (1024**3):.1f} GB)"
            )

        # n_frames is the number of KV blocks (temporal groups), not raw frames
        # With temporal_patch_size=2, each block = 2 raw frames
        n_blocks = len(self._frame_grid_thw)
        tcl_flat = sum(len(x) for x in self.qa_model.language_model.base_model.token_count_list_cache)
        logger.debug(f"Encoding done: raw_frames={n_frames}, n_blocks={n_blocks}, "
                     f"token_count_list total entries={tcl_flat}, "
                     f"_frame_grid_thw len={len(self._frame_grid_thw)}")
        # Build mapping: frame index → block index in token_count_list.
        # With template tokens, vision blocks are not at sequential indices.
        # need_retrieve_flag True positions correspond to vision blocks.
        nrf = np.concatenate(
            self.qa_model.language_model.base_model.need_retrieve_flag
        )
        self._vision_block_indices = np.where(nrf)[0].tolist()
        assert len(self._vision_block_indices) == n_blocks, (
            f"vision blocks {len(self._vision_block_indices)} != n_blocks {n_blocks}"
        )

        # Resize global_buffer and n_local to fit the actual per-frame token count.
        # The model is initialized with block_size=196, but HD video frames produce
        # more tokens (e.g. 936 for 1920x1440).  Enlarge the buffer so retrieval
        # can assemble topk retrieved blocks on GPU.
        self._resize_kv_buffers()

        return n_blocks

    def _chunk_encode_bounds(self, n_chunk, inputs, trained_module,
                             modality_token_id, vision_end_token_id,
                             is_final_chunk):
        """Return the token range that this chunk contributes to the KV cache."""
        ids = inputs["input_ids"].squeeze(0)
        pos = ids.eq(modality_token_id).nonzero(as_tuple=False).flatten()
        start_token = pos[0].item()
        encode_start = start_token if n_chunk == 0 else start_token - 1

        encode_end = pos[-1].item() + 1
        if not is_final_chunk:
            encode_end += 1
        return encode_start, encode_end, pos

    def _prepare_global_chunk_position_ids(self, chunk_inputs, trained_module):
        """Compute Qwen MRoPE ids once for the full encoded video stream.

        Each chunk still runs separately through the vision tower/LM for memory,
        but its position ids are now slices from one global prompt instead of a
        chunk-local get_rope_index result plus a scalar offset.
        """
        if not chunk_inputs:
            return

        vision_end_token_id = self.qa_model.model.config.vision_end_token_id
        modality_token_id = self.qa_model.model.config.image_token_id
        grid_key = "image_grid_thw"
        rope_grid_key = "image_grid_thw"

        encoded_parts = []
        grids = []
        for i, inputs in enumerate(chunk_inputs):
            is_final_chunk = (i == len(chunk_inputs) - 1)
            encode_start, encode_end, _ = self._chunk_encode_bounds(
                i, inputs, trained_module, modality_token_id,
                vision_end_token_id, is_final_chunk,
            )
            encoded_parts.append(
                inputs["input_ids"][:, encode_start:encode_end].detach().cpu()
            )
            grids.append(inputs[grid_key].detach().cpu())

        prefix_ids = self.qa_model.init_prompt_ids.detach().cpu()
        full_input_ids = torch.cat([prefix_ids] + encoded_parts, dim=1)
        full_grid = torch.cat(grids, dim=0)
        rope_kwargs = {rope_grid_key: full_grid}
        full_position_ids, _ = self.qa_model.base_model.get_rope_index(
            input_ids=full_input_ids,
            **rope_kwargs,
        )

        cursor = prefix_ids.shape[-1]
        self._global_chunk_position_ids = []
        for part in encoded_parts:
            part_len = part.shape[-1]
            self._global_chunk_position_ids.append(
                full_position_ids[:, :, cursor:cursor + part_len].contiguous()
            )
            cursor += part_len

    def _get_global_chunk_position_ids(self, n_chunk, expected_len, device):
        if n_chunk >= len(getattr(self, "_global_chunk_position_ids", [])):
            return None
        position_ids = self._global_chunk_position_ids[n_chunk]
        if position_ids.shape[-1] != expected_len:
            raise RuntimeError(
                f"global position-id slice length mismatch for chunk {n_chunk}: "
                f"{position_ids.shape[-1]} != {expected_len}"
            )
        return position_ids.to(device)

    def _frame_to_block_indices(self, frame_indices):
        """Convert frame indices (0..n_frames-1) to block indices in token_count_list.

        With template tokens in the KV cache, vision blocks are not at sequential
        positions in token_count_list. This maps frame i → the i-th True position
        in need_retrieve_flag.
        """
        return [self._vision_block_indices[f] for f in frame_indices]

    def _resize_kv_buffers(self):
        """
        Ensure global_buffer and n_local are large enough for the actual
        per-frame token count.  Called once after encoding all frames.

        The model is initialized with block_size=196 (token_per_frame), but HD
        video frames produce more tokens per frame.  This method enlarges:
        1. Each KV cache layer's global_buffer and n_local
        2. The attention forward closure's n_local (used in an assertion)
        """
        flat_tcl = np.concatenate(
            self.qa_model.language_model.base_model.token_count_list_cache
        )
        if len(flat_tcl) == 0:
            return

        max_block_size = int(flat_tcl.max())
        original_n_local = self.qa_model.kv_cache[0].n_local

        # n_local must cover: retrieved tokens + init + question tokens margin
        # The attention code path at len_k > n_local is broken for Qwen3VL,
        # so we must ensure len_k <= n_local by adding margin for question tokens.
        # When two_pass_inference is enabled, early layers will use early_layer_budget
        # as topk (set later in process_question), so account for that here.
        question_margin = 512  # generous margin for question + answer tokens
        effective_max_topk = getattr(self.qa_model, 'early_layer_budget', 0)
        for layer_kv in self.qa_model.kv_cache:
            topk = max(layer_kv.topk, effective_max_topk) if getattr(self.qa_model, 'two_pass_inference', False) else layer_kv.topk
            needed_len = topk * max_block_size + layer_kv.n_init + question_margin
            # Update n_local so the retrieval assertion passes
            if needed_len > layer_kv.n_local:
                layer_kv.n_local = needed_len

            # Resize global_buffer if too small
            current_len = layer_kv.global_buffer.shape[-2]
            if needed_len > current_len:
                pad_len = needed_len - current_len
                pad = torch.zeros(
                    (2, layer_kv.num_units, layer_kv.unit_size_kv,
                     pad_len, layer_kv.dim_head),
                    dtype=layer_kv.global_buffer.dtype,
                    device=layer_kv.global_buffer.device,
                )
                layer_kv.global_buffer = torch.cat(
                    [layer_kv.global_buffer, pad], dim=-2
                )
                layer_kv.buffer_len = needed_len

        needed_len = max(lkv.n_local for lkv in self.qa_model.kv_cache)
        if needed_len > original_n_local:
            # Also update the closure n_local in the attention forward function
            # so its assertion (len_q + n_local >= h_k_.size(-2)) passes.
            self._update_attention_n_local(original_n_local, needed_len)
            logger.debug(
                f"Resized buffers: n_local {original_n_local} → {needed_len} "
                f"(max_block={max_block_size}, topk={self.qa_model.kv_cache[0].topk})"
            )

    def _update_attention_n_local(self, old_val, new_val):
        """
        Update the n_local closure variable in the attention forward functions.

        The forward is a nested closure:
          hf_forward.__closure__[0] = forward (from qwen_3_attention_forward)
          forward.__closure__[i] = n_local (int cell)
        We find the cell holding old_val and replace it with new_val.
        """
        import ctypes
        base_model = self.qa_model.language_model.base_model
        # All layers share the same forward closure, so update just the first one
        fwd = base_model.layers[0].self_attn.forward
        if fwd.__closure__ is None:
            return
        inner = fwd.__closure__[0].cell_contents  # the `forward` function
        if inner.__closure__ is None:
            return
        for cell in inner.__closure__:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if isinstance(val, int) and val == old_val:
                ctypes.pythonapi.PyCell_Set(
                    ctypes.py_object(cell), ctypes.py_object(new_val)
                )

    @torch.inference_mode()
    def _encode_frame_chunk(self, n_chunk, inputs, trained_module, visual,
                            is_final_chunk=True):
        """
        Encode one chunk of precomputed inputs through vision encoder + LM forward.

        Image mode (matches vhs_benchmark): includes <vision_start>/<vision_end>
        template tokens in the KV cache so that need_retrieve_flag properly marks
        which blocks are retrievable.

        Video mode: one grid entry (T, H, W) with temporal merge, vision-only.

        Returns:
            Number of tokens in this chunk.
        """
        inputs = inputs.to("cuda")

        # --- Vision encoder ---
        pixel_values = inputs["pixel_values"].to(self.qa_model.device, self.qa_model.dtype)
        grid_thw = inputs["image_grid_thw"].to(self.qa_model.device)

        raw_output = visual(pixel_values, grid_thw=grid_thw)
        try:
            image_embeds, deepstack_visual_embeds = raw_output
        except (TypeError, ValueError):
            image_embeds = raw_output['pooler_output']
            deepstack_visual_embeds = raw_output['deepstack_features']

        merge_size = visual.spatial_merge_size

        return self._encode_frame_chunk_image(
            n_chunk, inputs, trained_module, visual,
            image_embeds, deepstack_visual_embeds, grid_thw, merge_size,
            is_final_chunk=is_final_chunk,
        )

    def _encode_frame_chunk_image(self, n_chunk, inputs, trained_module, visual,
                                   image_embeds, deepstack_visual_embeds, grid_thw, merge_size,
                                   is_final_chunk=True):
        """Image mode encoding — matches vhs_benchmark approach.

        Includes <vision_start>/<vision_end> template tokens in the encoding so
        need_retrieve_flag and token_count_list correctly mark non-vision blocks.
        """
        n_temporal_groups = grid_thw.shape[0]
        split_sizes = []
        for i in range(n_temporal_groups):
            _, h, w = grid_thw[i].tolist()
            tpg = int((h // merge_size) * (w // merge_size))
            split_sizes.append(tpg)
            self._frame_grid_thw.append([1, h // merge_size, w // merge_size])

        image_token_id = self.qa_model.model.config.image_token_id
        vision_end_token_id = self.qa_model.model.config.vision_end_token_id

        encode_start, encode_end, pos = self._chunk_encode_bounds(
            n_chunk, inputs, trained_module, image_token_id,
            vision_end_token_id, is_final_chunk,
        )

        # --- Build embeddings with template tokens (masked_scatter approach) ---
        encode_input_ids = inputs["input_ids"][:, encode_start: encode_end]
        encode_embeds = self.qa_model.get_input_embeddings()(encode_input_ids)

        # Replace image_pad positions with vision embeddings
        image_mask, _ = self.qa_model.base_model.get_placeholder_mask(
            encode_input_ids, inputs_embeds=encode_embeds, image_features=image_embeds
        )
        encode_embeds = encode_embeds.masked_scatter(image_mask, image_embeds)

        # Build deepstack (zeros at non-vision positions)
        deepstack_visual_embeds = [
            torch.zeros_like(encode_embeds)[0].masked_scatter(
                image_mask[0], embed.to(encode_embeds.device, encode_embeds.dtype)
            )
            for embed in deepstack_visual_embeds
        ]

        # Slice globally precomputed Qwen MRoPE ids. encode_chunk_size should
        # only change vision batching, not temporal/spatial position ids.
        position_ids_cache = self._get_global_chunk_position_ids(
            n_chunk, encode_end - encode_start, encode_embeds.device,
        )
        if position_ids_cache is None:
            position_ids_cache, _ = self.qa_model.base_model.get_rope_index(
                input_ids=inputs["input_ids"],
                image_grid_thw=grid_thw,
            )
            position_ids_cache = position_ids_cache[:, :, encode_start:encode_end]

        # --- Insert RVT before each <vision_end> ---
        # --- Build token_count_list and need_retrieve_flag ---
        # Follows vhs_benchmark get_gt_retrieved_idx logic:
        # Group consecutive image_pad positions into segments
        segments = []
        seg_s = pos[0].item()
        prev_p = pos[0].item()
        for x in pos[1:].tolist():
            if x == prev_p + 1:
                prev_p = x
            else:
                segments.append((seg_s, prev_p + 1))
                seg_s = x
                prev_p = x
        segments.append((seg_s, prev_p + 1))

        chunk_token_count = []
        chunk_need_retrieve = []
        prev_boundary = encode_start

        for idx, (seg_start, seg_end) in enumerate(segments):
            seg_size = seg_end - seg_start
            gap = seg_start - prev_boundary

            if not self.merge_template_blocks:
                # Separate template and vision blocks (original behavior)
                if gap > 0:
                    chunk_token_count.append(gap)
                    chunk_need_retrieve.append(False)
                chunk_token_count.append(seg_size)
                chunk_need_retrieve.append(True)
            else:
                # Merge preceding template tokens into the vision block
                # so retrieved blocks include <vision_start>/<vision_end>.
                chunk_token_count.append(gap + seg_size)
                chunk_need_retrieve.append(True)

            prev_boundary = seg_end

        # Trailing tokens after the last image segment:
        #   non-retriever non-final: 1 trailing <vision_end> token
        if not is_final_chunk:
            trailing = encode_end - prev_boundary
            if trailing > 0:
                chunk_token_count.append(trailing)
                chunk_need_retrieve.append(False)

        # --- Set base-model state ---
        self.qa_model.language_model.base_model.token_count_list_cache.append(
            chunk_token_count
        )
        self.qa_model.language_model.base_model.need_retrieve_flag.append(
            np.array(chunk_need_retrieve, dtype=bool)
        )
        self.qa_model.language_model.base_model.position_ids_cache.append(
            position_ids_cache
        )

        # --- Language model forward ---
        output = self.qa_model.language_model(
            inputs_embeds=encode_embeds,
            deepstack_visual_embeds=deepstack_visual_embeds,
            position_ids=position_ids_cache,
            past_key_values=self.qa_model.kv_cache,
            use_cache=True,
        )
        self.qa_model.kv_cache = output.past_key_values

        return encode_embeds.shape[1]

    # ------------------------------------------------------------------
    # Per-question QA
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _answer_question(self, question_prompt, retrieval_query,
                         n_frames, max_new_tokens=16,
                         retrieved_indices=None, mc=False):
        """
        Run question answering using the live KV cache (no deepcopy).

        The KV cache manager handles retrieval mode: set_retrieval() activates
        block retrieval, reset_retrieval() restores state. Question/answer tokens
        accumulate in the local window between questions.

        Args:
            question_prompt:  formatted question string (for answer generation)
            retrieval_query:  raw question text (for retrieval scoring)
            n_frames:         number of encoded frames
            max_new_tokens:   generation budget
            retrieved_indices: if provided, skip internal retrieval and use these
                              frame indices. Format: list of list of int (one per layer).

        Returns:
            (response_str, retrieved_block_indices_list)
        """
        # Build prompt with proper chat template:
        # KV cache has: <|im_start|>user\n<|vision_start|> + [vision tokens]
        # We need: <|vision_end|>\n{question}<|im_end|>\n<|im_start|>assistant\n
        formatted_prompt = self.qa_model.get_prompt(question_prompt, mc=mc)
        vision_end_token = "<|vision_end|>"
        formatted_prompt = vision_end_token + formatted_prompt
        prompt_tokens = self.processor.tokenizer(formatted_prompt).input_ids
        prompt_input_ids = torch.as_tensor([prompt_tokens], device=self.qa_model.device)

        # Build prompt_position_ids (3D for Qwen3-VL multi-RoPE)
        # Use max position from cached position_ids + 1 as the starting position
        pos_cache = self.qa_model.language_model.base_model.position_ids_cache
        if pos_cache and len(pos_cache) > 0:
            all_pos = torch.cat(pos_cache, dim=-1)
            max_pos = all_pos.max().item() + 1
        else:
            max_pos = self.qa_model.kv_cache[0]._global_remainder_ed

        q_len = len(prompt_tokens)
        positions = torch.arange(q_len, device=self.qa_model.device) + max_pos
        prompt_position_ids = positions.unsqueeze(0).unsqueeze(0).expand(3, 1, -1)

        # token_grid_thw: actual per-frame grid dimensions from encoding
        token_grid_thw = self._frame_grid_thw if self._frame_grid_thw else [[1, 14, 14]] * n_frames

        inputs_generation = {
            "retrieval_query": retrieval_query,
            "prompt_input_ids": prompt_input_ids,
            "prompt_position_ids": prompt_position_ids,
            "token_grid_thw": token_grid_thw,
        }

        response, _, _ = self.qa_model.question_answering(
            inputs_generation, max_new_tokens=max_new_tokens,
            retrieved_indices=retrieved_indices,
        )

        # Collect retrieved frame indices
        retrieved_block_indices_list = []
        for decoder_layer in self.qa_model.language_model.base_model.layers:
            rbi = getattr(decoder_layer.self_attn, "retrieved_block_indices", None)
            if rbi is not None:
                retrieved_block_indices_list.extend(rbi)

        return response, retrieved_block_indices_list

    # ------------------------------------------------------------------
    # Main per-video entry point
    # ------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
