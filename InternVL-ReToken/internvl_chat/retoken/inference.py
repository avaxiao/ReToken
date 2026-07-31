"""Inference-time ReToken retrieval scoring for InternVL3.5-8B.

Used by the Visual Haystack evaluation (vhs_benchmark) to mirror the Qwen ReToken
eval. Retrieval is done at the LAST layer ONLY (no multi-layer voting / no
two_pass_inference), matching the trained model (retrieval_layer = num_hidden_layers-1).

For a question + N candidate images:
  score_f = mean_kv_heads( cos( W_r . X_r^(L) , mean value vector of image f at
            layer L ) ) * clamp(exp(tau)) + bias
where X_r is appended at the question's <|im_end|> position (same as training).
The math is identical to training's retrieval pass; here we return the per-image
SCORES (for top-k selection + recall) instead of a BCE loss.
"""

import glob
import os

import torch
import torch.nn.functional as F


def _resolve_ckpt_dir(ckpt_dir):
    """Return a local directory for either a filesystem path or an HF repo id."""
    if os.path.isdir(ckpt_dir):
        return ckpt_dir

    if "/" not in str(ckpt_dir):
        return ckpt_dir

    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            repo_id=ckpt_dir,
            allow_patterns=["*.safetensors", "*.safetensors.index.json", "*.bin"],
            local_files_only=True,
        )
    except Exception as local_err:
        try:
            return snapshot_download(
                repo_id=ckpt_dir,
                allow_patterns=["*.safetensors", "*.safetensors.index.json", "*.bin"],
            )
        except Exception as remote_err:
            raise FileNotFoundError(
                f"Could not resolve ReToken checkpoint {ckpt_dir!r} as a local "
                f"directory or Hugging Face repo. local_files_only error: "
                f"{local_err}; remote error: {remote_err}"
            ) from remote_err


def load_retoken_weights(model, ckpt_dir, verbose=True):
    """Load the trained retriever_* tensors from an HF checkpoint dir into an
    already-`enable_retoken`'d model. The frozen VLM weights are untouched."""
    ckpt_dir = _resolve_ckpt_dir(ckpt_dir)
    sd = {}
    sts = sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors")))
    if sts:
        from safetensors.torch import load_file
        for f in sts:
            sd.update(load_file(f))
    else:
        bins = sorted(glob.glob(os.path.join(ckpt_dir, "pytorch_model*.bin"))) \
            or sorted(glob.glob(os.path.join(ckpt_dir, "*.bin")))
        if not bins:
            raise FileNotFoundError(f"No .safetensors/.bin weights in {ckpt_dir}")
        for f in bins:
            sd.update(torch.load(f, map_location="cpu"))
    ret = {k: v for k, v in sd.items() if "retriever_" in k}
    assert len(ret) >= 3, f"no retriever_ weights found in {ckpt_dir} (got {list(ret)})"
    missing, unexpected = model.load_state_dict(ret, strict=False)
    # move loaded params to the model's device/dtype
    dev = next(model.parameters()).device
    for n, p in model.named_parameters():
        if "retriever_" in n and p.device != dev:
            p.data = p.data.to(dev)
    if verbose:
        print(f"[ReToken-eval] loaded {len(ret)} retriever_ tensors from {ckpt_dir}: "
              f"{sorted(ret.keys())}")
    return list(ret.keys())


@torch.inference_mode()
def encode_score_and_cache(model, prompt_ids, attention_mask, pixel_values,
                           image_flags, num_image_token, img_context_token_id,
                           img_start_id, img_end_id, layer_idx,
                           score_mode="retoken"):
    """ONE forward over [system + N image blocks + question + X_r], used both to
    (a) score the candidate images with the retrieval token at `layer_idx`, and
    (b) cache the contextualized per-layer K/V (post-RoPE, original positions) so
    the answer pass can attend to only the retrieved image at ALL layers
    (mirrors qwen_3_attention.py's get_retrieved_kv + sliced-cos/sin path, with
    NO RoPE recompute — original positions are kept).

    Returns:
        scores: (N,) retrieval logit per candidate image.
        past_key_values: cache for all positions (system + images + question + X_r).
        spans: dict with
            system_end      : first <img> position (system = [0, system_end))
            image_blocks     : list of (start,end) per image = [<img> .. </img>] span
            question_start   : token index where the question begins (after last </img>)
            P                : prompt length (X_r is appended at index P, pos P-1)
    """
    device = prompt_ids.device
    lm = model.language_model
    P = prompt_ids.shape[1]

    input_embeds = lm.get_input_embeddings()(prompt_ids).clone()
    C = input_embeds.shape[-1]
    vit = model.extract_feature(pixel_values)[image_flags == 1]
    flat = input_embeds.reshape(-1, C)
    sel = (prompt_ids.reshape(-1) == img_context_token_id)
    flat[sel] = flat[sel] * 0.0 + vit.reshape(-1, C).to(flat.dtype)
    input_embeds = flat.reshape(1, P, C)

    x_r = lm.retriever_prompt_token.to(input_embeds.dtype).view(1, 1, C)
    input_embeds = torch.cat([input_embeds, x_r], dim=1)                       # (1, P+1, C)
    attn = torch.cat([attention_mask, attention_mask.new_ones(1, 1)], dim=1)
    pos = torch.arange(P, device=device).view(1, P)
    pos = torch.cat([pos, torch.tensor([[P - 1]], device=device)], dim=1)     # X_r at question im_end

    cap = {}

    def _hook(module, args, kwargs):
        hs = kwargs.get("hidden_states", None)
        if hs is None and args:
            hs = args[0]
        cap["h"] = hs
        return None

    attn_mod = lm.model.layers[layer_idx].self_attn
    handle = attn_mod.register_forward_pre_hook(_hook, with_kwargs=True)
    out = lm(inputs_embeds=input_embeds, attention_mask=attn, position_ids=pos,
             use_cache=True, output_hidden_states=False, return_dict=True)
    handle.remove()

    # --- score at the last layer (h = layer input) ---
    h = cap["h"][0]                                                            # (P+1, C)
    kv = lm.config.num_key_value_heads
    num_heads = lm.config.num_attention_heads
    hdim = getattr(lm.config, "head_dim",
                   lm.config.hidden_size // lm.config.num_attention_heads)
    has_qk_norm = getattr(attn_mod, "q_norm", None) is not None
    ctx = (prompt_ids[0] == img_context_token_id).nonzero(as_tuple=False).flatten()
    n_img = ctx.numel() // num_image_token

    if score_mode == "rekv":
        # query-to-key baseline (NO trained retoken). query = q_norm(mean q_proj
        # over the QUESTION tokens); key = k_norm(mean k_proj over an image's tokens),
        # GQA-expanded kv->num_heads. score_i = (q . k_i) over all heads*hdim. Mirrors
        # score_query_offload(rekv=True) and Qwen's enable_retoken=False baseline.
        q_start = int((prompt_ids[0] == img_end_id).nonzero().flatten()[-1]) + 1
        qmat = attn_mod.q_proj(h[q_start:P]).view(-1, num_heads, hdim).mean(0)
        if has_qk_norm:
            qmat = attn_mod.q_norm(qmat)
        q = qmat.float()                                                       # (num_heads, hdim)
        rep = num_heads // kv
        scores = []
        for i in range(n_img):
            span = ctx[i * num_image_token:(i + 1) * num_image_token]
            kmat = attn_mod.k_proj(h[span]).view(-1, kv, hdim).mean(0)
            if has_qk_norm:
                kmat = attn_mod.k_norm(kmat)
            k = kmat.float().repeat_interleave(rep, dim=0)                     # (num_heads, hdim)
            scores.append((q * k).flatten().sum())
        scores = torch.stack(scores)
    elif score_mode == "vv":
        # retrieve_with_V_V baseline: RAW value.value (NO normalization, NO retoken).
        # an image's tokens (both in kv-head space). score_i = (q_v . k_v) over
        # kv_heads*hdim. Mirrors Qwen's retrieve_with_V_V=True baseline (normalize=False).
        q_start = int((prompt_ids[0] == img_end_id).nonzero().flatten()[-1]) + 1
        qv = attn_mod.v_proj(h[q_start:P]).view(-1, kv, hdim).mean(0).float()  # (kv, hdim) raw
        scores = []
        for i in range(n_img):
            span = ctx[i * num_image_token:(i + 1) * num_image_token]
            kvi = attn_mod.v_proj(h[span]).view(-1, kv, hdim).mean(0).float()  # (kv, hdim) raw
            scores.append((qv * kvi).flatten().sum())
        scores = torch.stack(scores)
    else:
        # ReToken: cosine to MATCH TRAINING -> mean_h(normalize(q_h).normalize(v_h))*temp+bias.
        temp = torch.clamp(attn_mod.retriever_gate_temperature.float().exp(), 1e-4, 100.0)
        bias = attn_mod.retriever_gate_bias.float()
        q = attn_mod.retriever_prompt_proj(h[P]).view(kv, hdim).float()
        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        scores = []
        for i in range(n_img):
            span = ctx[i * num_image_token:(i + 1) * num_image_token]
            v = attn_mod.v_proj(h[span]).view(-1, kv, hdim).mean(dim=0).float()
            v = F.normalize(v, p=2, dim=-1, eps=1e-6)
            scores.append(((q * v).sum(dim=-1).mean() * temp + bias).squeeze())
        scores = torch.stack(scores)

    # --- spans for KV slicing ---
    ids0 = prompt_ids[0]
    img_starts = (ids0 == img_start_id).nonzero(as_tuple=False).flatten().tolist()
    img_ends = (ids0 == img_end_id).nonzero(as_tuple=False).flatten().tolist()
    assert len(img_starts) == len(img_ends) == n_img, \
        f"img bracket mismatch: {len(img_starts)}/{len(img_ends)} vs {n_img}"
    spans = {
        "system_end": img_starts[0],                       # system = [0, first <img>)
        "image_blocks": [(s, e + 1) for s, e in zip(img_starts, img_ends)],
        "question_start": img_ends[-1] + 1,                # after last </img>
        "P": P,
    }
    return scores, out.past_key_values, spans










@torch.inference_mode()
def decode_over_retrieved(model, tokenizer, past_key_values, spans, keep_image_idxs,
                          prompt_ids, max_new_tokens=16):
    """Answer pass: attend to ONLY [system + retrieved image block(s)] at every
    layer by slicing those columns out of the cached K/V (original positions kept
    -> original RoPE kept, no recompute), then greedy-decode the question->answer.

    Mirrors Qwen's broadcast: the retrieved image's contextualized KV is reused
    and every layer attends to only it (+ system + question)."""
    from transformers import DynamicCache
    device = prompt_ids.device
    lm = model.language_model

    # columns to keep: system + each retrieved image's full <img>..</img> block
    keep = list(range(spans["system_end"]))
    for i in sorted(keep_image_idxs):
        s, e = spans["image_blocks"][i]
        keep += list(range(s, e))
    keep_t = torch.tensor(sorted(set(keep)), device=device, dtype=torch.long)

    legacy = past_key_values.to_legacy_cache()
    reduced = DynamicCache.from_legacy_cache(tuple(
        (k[:, :, keep_t, :], v[:, :, keep_t, :]) for k, v in legacy))

    # answer input = the question tokens (re-forwarded so they attend only to the
    # reduced cache) + the assistant header, at their ORIGINAL position ids.
    q_start, P = spans["question_start"], spans["P"]
    question_ids = prompt_ids[:, q_start:P]                                    # question + im_end
    header = tokenizer("\n<|im_start|>assistant\n", return_tensors="pt",
                       add_special_tokens=False).input_ids.to(device)
    ans_ids = torch.cat([question_ids, header], dim=1)
    A = ans_ids.shape[1]
    pos = torch.arange(q_start, q_start + A, device=device).view(1, A)

    out = lm(input_ids=ans_ids, position_ids=pos, past_key_values=reduced,
             use_cache=True, return_dict=True)
    next_pos = q_start + A
    eos_ids = {tokenizer.eos_token_id,
               tokenizer.convert_tokens_to_ids("<|im_end|>")}
    logits = out.logits[:, -1, :]
    gen = []
    for _ in range(max_new_tokens):
        tok = int(logits.argmax(-1).item())
        if tok in eos_ids:
            break
        gen.append(tok)
        out = lm(input_ids=torch.tensor([[tok]], device=device),
                 position_ids=torch.tensor([[next_pos]], device=device),
                 past_key_values=out.past_key_values, use_cache=True, return_dict=True)
        next_pos += 1
        logits = out.logits[:, -1, :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


