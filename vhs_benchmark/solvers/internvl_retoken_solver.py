"""Visual Haystack evaluation solver for InternVL3.5-8B + ReToken.

Mirrors solvers/qwenvl_3_retoken_solver.py but for InternVL3.5-8B, using the
direct last-layer retrieval-token scoring from the training port (Option B):
retrieval is done at the LAST layer ONLY (no multi-layer voting / two_pass_inference).

Per sample (N candidate images, 1 needle, Yes/No question):
  1. encode the N images + question once; score each image with the retrieval
     token (W_r . X_r vs per-image mean value vectors at the last layer),
  2. for each topk: take top-k images -> recall (needle in top-k?) + rank,
  3. decode the Yes/No answer over the top-k images (original model.chat).

Run (in the internvl-retoken env):
  python vhs_benchmark/main_multiple_topK.py solver=internvl_3_5_retoken
"""

import os
import sys

import torch

from .base_solver import Solver

# make the InternVL-ReToken training package importable (retoken.*)
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_INTERNVL_CHAT = os.path.join(_REPO_ROOT, "InternVL-ReToken", "internvl_chat")
if _INTERNVL_CHAT not in sys.path:
    sys.path.insert(0, _INTERNVL_CHAT)


class InternVL_ReToken_Solver(Solver):
    def __init__(self, image_root, debug_mode, **config):
        super().__init__(image_root, debug_mode)
        self.solver_name = config.get("name", "internvl3_5_8b_retoken")
        self.config = config
        self.debug_mode = debug_mode
        self.image_counts = None
        # How frames are scored for retrieval, derived from the same two knobs the
        # Qwen config uses -- no separate score_mode to keep in sync:
        #   enable_retoken: True                        -> 'retoken'  (learned X_r / W_r)
        #   enable_retoken: False, retrieve_with_V_V: F  -> 'rekv'    (query·key)
        #   enable_retoken: False, retrieve_with_V_V: T  -> 'vv'      (value space)
        if config.get("enable_retoken", True):
            self.score_mode = "retoken"
        else:
            self.score_mode = "vv" if config.get("retrieve_with_V_V", False) else "rekv"
        # Recall protocol: the baselines score every layer independently (each with
        # its own q/k), so their reported recall is the average over all layers.
        # ReToken retrieves at its supervised layer, so that layer is reported.
        # Scoring all layers costs an extra forward, hence it is on only for the
        # baselines, where it is needed.
        self.log_all_layers_recall = bool(
            config.get("log_all_layers_recall", self.score_mode in ("rekv", "vv")))

        from transformers import AutoModel, AutoTokenizer
        from retoken.retoken_patch import add_retoken_modules
        from retoken.inference import load_retoken_weights
        from retoken.data import _build_transform
        from internvl.train.constants import IMG_CONTEXT_TOKEN

        model_id = config.get("huggingface_model_id", "OpenGVLab/InternVL3_5-8B")
        ckpt = config["model_path"]
        self.device = "cuda"
        assert torch.cuda.is_available(), "InternVL ReToken eval requires CUDA"

        self.model = AutoModel.from_pretrained(
            model_id, trust_remote_code=True, dtype=torch.bfloat16,
            low_cpu_mem_usage=True).eval().to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, use_fast=False)

        # retrieval layer = last layer, read from config (never hardcoded)
        self.layer_idx = self.model.language_model.config.num_hidden_layers - 1
        # add X_r/W_r/tau/bias (init values overwritten by the checkpoint), then
        # drop the training capture hook (eval installs its own)
        handles = add_retoken_modules(self.model, [self.layer_idx])
        for h in handles:
            h.remove()
        # The rekv/V.V baselines score with ONLY the frozen base q/k/v projections,
        # so the trained retriever tensors are irrelevant to them -- they are not
        # loaded, leaving the pure original base model. That follows from
        # enable_retoken, so no baseline config needs to mention it.
        if config.get("load_retoken_weights", self.score_mode == "retoken"):
            load_retoken_weights(self.model, ckpt)
        else:
            print(f"[baseline] score_mode={self.score_mode} -> retriever weights "
                  f"not loaded; using the pure {model_id} base")

        self.num_image_token = self.model.num_image_token
        self.image_size = self.model.config.force_image_size
        self.transform = _build_transform(self.image_size)
        from internvl.train.constants import IMG_START_TOKEN, IMG_END_TOKEN
        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_start_id = self.tokenizer.convert_tokens_to_ids(IMG_START_TOKEN)
        self.img_end_id = self.tokenizer.convert_tokens_to_ids(IMG_END_TOKEN)
        self.im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.model.img_context_token_id = self.img_context_token_id  # for model.chat
        self.template_name = config.get("template_name", "internvl2_5")
        self.max_new_tokens = int(config.get("max_new_tokens", 16))
        # retrieval-only: use the needle (target object) as the retrieval query
        self.use_needle_query = bool(config.get("use_needle_query", False))

    # ------------------------------------------------------------------
    def _load_pixels(self, image_paths):
        from PIL import Image
        tiles = [self.transform(Image.open(p).convert("RGB")) for p in image_paths]
        return torch.stack(tiles).to(self.device, dtype=torch.bfloat16)  # (N,3,H,W)

    def _build_question_prompt(self, prompt, n_img):
        """Build the QUESTION-region token ids (system + N image blocks + question,
        ending at the user <|im_end|>), matching training's retrieval region."""
        from internvl.conversation import get_conv_template
        from internvl.train.constants import (IMG_START_TOKEN, IMG_END_TOKEN,
                                               IMG_CONTEXT_TOKEN)
        block = f"{IMG_START_TOKEN}{IMG_CONTEXT_TOKEN * self.num_image_token}{IMG_END_TOKEN}"
        q = "".join(f"Image-{i+1}: {block}\n" for i in range(n_img)) + prompt
        t = get_conv_template(self.template_name)
        t.append_message(t.roles[0], q)          # user turn only (no assistant header)
        ids = self.tokenizer(t.get_prompt(), return_tensors="pt",
                             add_special_tokens=False).input_ids[0]
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        end = (ids == im_end).nonzero(as_tuple=False).flatten()
        P = int(end[-1]) + 1 if end.numel() else ids.size(0)   # include the user im_end
        return ids[:P].unsqueeze(0).to(self.device)

    def _resolve_topk(self, tk, n_img, gt_pos_idx):
        if tk == "GT" or tk == "oracle":
            return "GT", 1
        if isinstance(tk, float) and tk < 1:
            return tk, max(1, int(round(n_img * tk)))
        return tk, min(int(tk), n_img)

    @torch.inference_mode()
    def _score_all_layers(self, prompt_ids, pixel_values, score_mode):
        """Return per-layer retrieval scores for VHS recall logging.

        The query-to-key baseline scores pre-RoPE q_proj(query text) against k_proj(image tokens).
        V.V scores raw v_proj(query text) against v_proj(image tokens).
        """
        lm = self.model.language_model
        device = self.device
        P = prompt_ids.shape[1]
        n_layers = lm.config.num_hidden_layers
        kv = lm.config.num_key_value_heads
        num_heads = lm.config.num_attention_heads
        hdim = getattr(lm.config, "head_dim",
                       lm.config.hidden_size // lm.config.num_attention_heads)
        rep = num_heads // kv

        input_embeds = lm.get_input_embeddings()(prompt_ids).clone()
        C = input_embeds.shape[-1]
        image_flags = torch.ones(pixel_values.shape[0], dtype=torch.long, device=device)
        vit = self.model.extract_feature(pixel_values)[image_flags == 1]
        flat = input_embeds.reshape(-1, C)
        sel = (prompt_ids.reshape(-1) == self.img_context_token_id)
        flat[sel] = flat[sel] * 0.0 + vit.reshape(-1, C).to(flat.dtype)
        input_embeds = flat.reshape(1, P, C)

        caps = {}
        handles = []
        for li, layer in enumerate(lm.model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(
                (lambda li: (lambda mod, args, kwargs: caps.__setitem__(
                    li, kwargs.get("hidden_states", args[0] if args else None))))(li),
                with_kwargs=True))

        pos = torch.arange(P, device=device).view(1, P)
        lm(inputs_embeds=input_embeds, attention_mask=torch.ones_like(prompt_ids),
           position_ids=pos, use_cache=False, output_hidden_states=False,
           return_dict=True)
        for handle in handles:
            handle.remove()

        ids0 = prompt_ids[0]
        ctx = (ids0 == self.img_context_token_id).nonzero(as_tuple=False).flatten()
        n_img = ctx.numel() // self.num_image_token
        q_start = int((ids0 == self.img_end_id).nonzero().flatten()[-1]) + 1
        # Trim structural artifacts so the query span is exactly the query text:
        # drop the trailing <|im_end|> and any leading whitespace-only token(s)
        # (e.g. the "\n" left over from joining the image blocks).
        q_end = P
        if q_end > q_start and int(ids0[q_end - 1]) == self.im_end_id:
            q_end -= 1
        while q_start < q_end and self.tokenizer.decode([int(ids0[q_start])]).strip() == "":
            q_start += 1

        scores_by_layer = []
        for li in range(n_layers):
            attn_mod = lm.model.layers[li].self_attn
            h = caps[li][0]
            if score_mode == "vv":
                q = attn_mod.v_proj(h[q_start:q_end]).view(-1, kv, hdim).mean(0).float()
            else:
                has_qk_norm = getattr(attn_mod, "q_norm", None) is not None
                qmat = attn_mod.q_proj(h[q_start:q_end]).view(-1, num_heads, hdim).mean(0)
                if has_qk_norm:
                    qmat = attn_mod.q_norm(qmat)
                q = qmat.float()

            layer_scores = []
            for i in range(n_img):
                span = ctx[i * self.num_image_token:(i + 1) * self.num_image_token]
                if score_mode == "vv":
                    k = attn_mod.v_proj(h[span]).view(-1, kv, hdim).mean(0).float()
                else:
                    kmat = attn_mod.k_proj(h[span]).view(-1, kv, hdim).mean(0)
                    if has_qk_norm:
                        kmat = attn_mod.k_norm(kmat)
                    k = kmat.float().repeat_interleave(rep, dim=0)
                layer_scores.append((q * k).flatten().sum())
            scores_by_layer.append(torch.stack(layer_scores))
        return scores_by_layer

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def generate_multi_topk(self, prompt, image_paths, topk_values):
        """Encode + score + cache ONCE, then per-topk: top-k selection -> recall,
        and decode the answer attending to ONLY the retrieved image block(s) at
        every layer (KV slice of the contextualized cache, original positions)."""
        from retoken.inference import encode_score_and_cache, decode_over_retrieved
        n_img = len(image_paths)
        pixel_values = self._load_pixels(image_paths)
        score_mode = getattr(self, "score_mode", "retoken")
        flags = torch.ones(n_img, dtype=torch.long, device=self.device)

        # DECODE cache is ALWAYS over the original question prompt.
        prompt_ids = self._build_question_prompt(prompt, n_img)
        attn = torch.ones_like(prompt_ids)

        # RETRIEVAL: optionally score with the NEEDLE (target object) as the query
        # instead of the question -- a separate scoring forward over
        # [system + images + needle]; the answer is still decoded with the question.
        use_needle = getattr(self, "use_needle_query", False) and getattr(self, "needle", None)
        scores_by_layer = None
        log_all_layers = (score_mode in ("rekv", "vv") and
                          getattr(self, "log_all_layers_recall", False))
        if use_needle:
            r_ids = self._build_question_prompt(str(self.needle), n_img)
            if log_all_layers:
                scores_by_layer = self._score_all_layers(r_ids, pixel_values, score_mode)
                scores = scores_by_layer[self.layer_idx]
            else:
                scores, _, _ = encode_score_and_cache(
                    self.model, r_ids, torch.ones_like(r_ids), pixel_values, flags,
                    self.num_image_token, self.img_context_token_id,
                    self.img_start_id, self.img_end_id, self.layer_idx, score_mode=score_mode)
            _, past_kv, spans = encode_score_and_cache(
                self.model, prompt_ids, attn, pixel_values, flags,
                self.num_image_token, self.img_context_token_id,
                self.img_start_id, self.img_end_id, self.layer_idx, score_mode=score_mode)
        else:
            # Score with just the question (mirrors qwenvl_3_retoken_solver.py's
            # `prompt.split(':')[-1].strip()`), stripping the
            # "You are given a set of images. Please answer ... Yes or No:"
            # instruction prefix so it doesn't dilute the averaged query.
            stripped_query = prompt.split(':')[-1].strip()
            r_ids = self._build_question_prompt(stripped_query, n_img)
            if log_all_layers:
                scores_by_layer = self._score_all_layers(r_ids, pixel_values, score_mode)
                scores = scores_by_layer[self.layer_idx]
                _, past_kv, spans = encode_score_and_cache(
                    self.model, prompt_ids, attn, pixel_values, flags,
                    self.num_image_token, self.img_context_token_id,
                    self.img_start_id, self.img_end_id, self.layer_idx, score_mode=score_mode)
            else:
                scores, _, _ = encode_score_and_cache(
                    self.model, r_ids, torch.ones_like(r_ids), pixel_values, flags,
                    self.num_image_token, self.img_context_token_id,
                    self.img_start_id, self.img_end_id, self.layer_idx, score_mode=score_mode)
                _, past_kv, spans = encode_score_and_cache(
                    self.model, prompt_ids, attn, pixel_values, flags,
                    self.num_image_token, self.img_context_token_id,
                    self.img_start_id, self.img_end_id, self.layer_idx, score_mode=score_mode)
        order = torch.argsort(scores, descending=True).tolist()   # best-first
        rank_of_gt = order.index(self.gt_pos_idx)                  # 0 = top-ranked
        out = {}
        for tk in topk_values:
            label, k = self._resolve_topk(tk, n_img, self.gt_pos_idx)
            top_idx = [self.gt_pos_idx] if label == "GT" else order[:k]
            recall_flag = int(self.gt_pos_idx in top_idx)
            response = decode_over_retrieved(
                self.model, self.tokenizer, past_kv, spans, top_idx,
                prompt_ids, max_new_tokens=self.max_new_tokens)
            if scores_by_layer is not None:
                recall_list = []
                topk_list = []
                for li, layer_scores in enumerate(scores_by_layer):
                    layer_order = torch.argsort(layer_scores, descending=True).tolist()
                    layer_top_idx = [self.gt_pos_idx] if label == "GT" else layer_order[:k]
                    recall_list.append((li, int(self.gt_pos_idx in layer_top_idx)))
                    topk_list.append(layer_order.index(self.gt_pos_idx))
                layer_range = (0, len(scores_by_layer) - 1)
            else:
                recall_list = [(self.layer_idx, recall_flag)]
                topk_list = [rank_of_gt]
                layer_range = (self.layer_idx, self.layer_idx)
            log = {
                "recall_list": recall_list,
                "topk_list": topk_list,
                "layer_range": layer_range,
                "topk": tk,
                "scores": [round(float(s), 4) for s in scores.tolist()],
            }
            out[tk] = (response, log)
        return out

    def generate(self, prompt, image_paths, **kwargs):
        """Single-topk path (base run_fast). Uses the first topk value."""
        tk = self.config.get("topk", 1)
        tk = tk[0] if isinstance(tk, (list, tuple)) else tk
        return self.generate_multi_topk(prompt, image_paths, [tk])[tk]

    # ------------------------------------------------------------------
