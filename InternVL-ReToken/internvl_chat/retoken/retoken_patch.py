"""Core ReToken mechanism for InternVL3.5-8B (Option B: trust_remote_code model
+ in-process patch). Mirrors the Qwen3-VL reference (qwen-vl-finetune):

  * X_r : one learnable token embedding, init = mean of the LLM input embeddings.
  * W_r : one nn.Linear(hidden, kv_heads*head_dim) on the final retrieval layer,
          init-copied from that layer's v_proj (value-space scoring).
  * tau : learnable logit scale, init log(10); plus a learnable bias, init 0.

Forward (retrieval, frozen VLM):
  1. Build input_embeds (vision spliced at <IMG_CONTEXT>), then APPEND X_r as the
     final position of every sample, extend attention_mask. The token attends to
     all image+question tokens via causal attention (pads are masked).
  2. A forward pre-hook on the final retrieval layer's self_attn captures the
     (post-input_layernorm) hidden_states the attention actually projects.
  3. From that hidden:  query = W_r(h[retrieval_token]) ;
     per image f, key_f = mean over the image's tokens of v_proj(h)  (value space).
     score_f = mean_kv_heads( cos(query, key_f) ) * clamp(exp(tau)) + bias.
  4. Class-balanced BCE vs per-image relevance labels.

Nothing here touches code outside the InternVL-ReToken clone; the model itself is
loaded unmodified via trust_remote_code and patched in-process at train start.
"""

import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

# Per-call store for hidden states captured at retrieval layers.
# {layer_idx: hidden_states tensor (B, seq, hidden)}. Reset each forward.
_CAPTURED = {}


def _make_capture_hook(layer_idx):
    def hook(module, args, kwargs):
        hs = kwargs.get('hidden_states', None)
        if hs is None and len(args) > 0:
            hs = args[0]
        _CAPTURED[layer_idx] = hs
        return None
    return hook


def get_llm_layers(model):
    """layers ModuleList of the Qwen3 backbone inside InternVLChatModel."""
    return model.language_model.model.layers


def add_retoken_modules(model, retrieval_layer_idx):
    """Create X_r and a single W_r/tau/bias on the final retrieval layer."""
    lm = model.language_model
    retrieval_layer_idx = [max(retrieval_layer_idx)]

    # X_r: mean of input embeddings (matches Qwen reference init).
    embed_weight = lm.get_input_embeddings().weight
    mean_embedding = embed_weight.to(torch.float32).mean(dim=0, keepdim=True).to(embed_weight.dtype)
    lm.retriever_prompt_token = nn.Parameter(mean_embedding.clone())  # (1, hidden)

    layers = get_llm_layers(model)
    handles = []
    for L in retrieval_layer_idx:
        attn = layers[L].self_attn
        v_proj = attn.v_proj
        proj = nn.Linear(v_proj.in_features, v_proj.out_features,
                         bias=v_proj.bias is not None)
        proj.weight.data.copy_(v_proj.weight.data)
        if v_proj.bias is not None:
            proj.bias.data.copy_(v_proj.bias.data)
        proj = proj.to(device=v_proj.weight.device, dtype=v_proj.weight.dtype)
        attn.retriever_prompt_proj = proj
        attn.retriever_gate_temperature = nn.Parameter(
            torch.tensor(math.log(10.0), dtype=v_proj.weight.dtype, device=v_proj.weight.device))
        # Negative bias prior: initial sigmoid scores are low, matching that most
        # frames are irrelevant. Same init as the Qwen trainer.
        attn.retriever_gate_bias = nn.Parameter(
            torch.full((1,), -1.0, dtype=v_proj.weight.dtype, device=v_proj.weight.device))
        handles.append(attn.register_forward_pre_hook(_make_capture_hook(L), with_kwargs=True))

    model.config.retrieval_layer_idx = retrieval_layer_idx
    return handles


def freeze_for_retoken(model, verbose=True):
    """Freeze everything; train only params whose name contains 'retriever_'."""
    for p in model.parameters():
        p.requires_grad = False
    for n, p in model.named_parameters():
        if 'retriever_' in n:
            p.requires_grad = True
    if verbose:
        trainable = [(n, tuple(p.shape)) for n, p in model.named_parameters() if p.requires_grad]
        n_train = sum(p.numel() for _, p in [(n, p) for n, p in model.named_parameters() if p.requires_grad])
        n_total = sum(p.numel() for p in model.parameters())
        print('--------------- Trainable Parameters (ReToken) ---------------')
        for n, s in trainable:
            print(f'  {n}  {s}')
        print(f'Trainable params: {n_train:,} / {n_total:,} '
              f'({100.0 * n_train / n_total:.4f}%)')
        print('--------------------------------------------------------------')


def _image_spans(input_ids_1d, img_context_token_id, n_images, num_image_token):
    """Return a list of LongTensors, one per image, of token indices for that
    image's <IMG_CONTEXT> tokens. Each image owns num_image_token contiguous ctx
    tokens; we chunk the sorted ctx positions into n_images groups."""
    pos = (input_ids_1d == img_context_token_id).nonzero(as_tuple=False).flatten()
    assert pos.numel() == n_images * num_image_token, \
        f"ctx tokens {pos.numel()} != {n_images}*{num_image_token}"
    return [pos[i * num_image_token:(i + 1) * num_image_token] for i in range(n_images)]


def _retrieval_pass(self, prompt_ids, prompt_mask, pixel_values, image_flags,
                    num_images, relevant_images):
    """Run the RETRIEVAL pass: prompt tokens (system+images+question up to the
    question's <|im_end|>, NO assistant header, NO answer) with X_r appended,
    then per-image value-mean cosine scoring + class-balanced BCE. The answer is
    absent from this pass, so it cannot influence X_r; X_r takes the position id
    of the question's <|im_end|> (matching the Qwen reference)."""
    device = prompt_ids.device
    B, P = prompt_ids.shape

    # vision splice into the prompt (mirror of stock InternVLChatModel.forward)
    input_embeds = self.language_model.get_input_embeddings()(prompt_ids).clone()
    C = input_embeds.shape[-1]
    vit_embeds = self.extract_feature(pixel_values)[image_flags == 1]
    ie = input_embeds.reshape(B * P, C)
    selected = (prompt_ids.reshape(B * P) == self.img_context_token_id)
    ie[selected] = ie[selected] * 0.0 + vit_embeds.reshape(-1, C).to(ie.dtype)
    input_embeds = ie.reshape(B, P, C)

    # append X_r as the last physical position; its position id = the question's
    # <|im_end|> index (prompt_len - 1), so its RoPE phase equals "appended right
    # at the end of the question" -- identical to the Qwen reference.
    x_r = self.language_model.retriever_prompt_token.to(input_embeds.dtype).unsqueeze(0).expand(B, 1, C)
    input_embeds = torch.cat([input_embeds, x_r], dim=1)                       # (B, P+1, C)
    prompt_len = prompt_mask.sum(dim=1)                                        # (B,) == question_end
    attn = torch.cat([prompt_mask, prompt_mask.new_ones(B, 1)], dim=1)         # (B, P+1)
    base_pos = torch.arange(P, device=device).unsqueeze(0).expand(B, P)
    position_ids = torch.cat([base_pos, (prompt_len - 1).unsqueeze(1)], dim=1) # X_r at question im_end
    rt_pos = P

    _CAPTURED.clear()
    self.language_model(inputs_embeds=input_embeds, attention_mask=attn,
                        position_ids=position_ids, use_cache=False,
                        output_hidden_states=False, return_dict=True)

    retrieval_layer_idx = list(self.config.retrieval_layer_idx)
    layers = get_llm_layers(self)
    # labels: 1 = relevant, 0 = irrelevant, -1 = boundary ignore band (video
    # data only; excluded from both BCE terms). Image data passes plain 0/1.
    rel_raw = torch.cat([r.to(device) for r in relevant_images]).long()
    pos_mask = rel_raw == 1
    neg_mask = rel_raw == 0
    kv_heads = self.language_model.config.num_key_value_heads
    head_dim = getattr(self.language_model.config, 'head_dim',
                       self.language_model.config.hidden_size // self.language_model.config.num_attention_heads)

    total_loss = input_embeds.new_zeros(()).float()
    n_used = 0
    aux = {}
    for L in retrieval_layer_idx:
        h = _CAPTURED.get(L, None)
        if h is None:
            continue
        attn_mod = layers[L].self_attn
        temp = torch.clamp(attn_mod.retriever_gate_temperature.float().exp(), 1e-4, 100.0)
        bias = attn_mod.retriever_gate_bias.float()
        layer_logits = []
        for b in range(B):
            n_img = int(num_images[b])
            q = attn_mod.retriever_prompt_proj(h[b, rt_pos]).view(kv_heads, head_dim).float()
            q = F.normalize(q, p=2, dim=-1, eps=1e-6)
            spans = _image_spans(prompt_ids[b], self.img_context_token_id, n_img, self.num_image_token)
            for span in spans:
                v = attn_mod.v_proj(h[b, span]).view(-1, kv_heads, head_dim).mean(dim=0).float()
                v = F.normalize(v, p=2, dim=-1, eps=1e-6)
                logit = (q * v).sum(dim=-1).mean() * temp + bias              # mean over kv heads
                layer_logits.append(logit.squeeze())
        logits = torch.stack(layer_logits)
        if pos_mask.any() and neg_mask.any():
            layer_loss = -F.logsigmoid(logits[pos_mask]).mean() - F.logsigmoid(-logits[neg_mask]).mean()
        else:
            layer_loss = -F.logsigmoid(logits * (2 * pos_mask.float() - 1)).mean()
        total_loss = total_loss + layer_loss
        n_used += 1
        with torch.no_grad():
            s = torch.sigmoid(logits)
            aux[f'pos_neg_gap_layer{L}'] = float(s[pos_mask].mean() - s[neg_mask].mean()) \
                if (pos_mask.any() and neg_mask.any()) else 0.0
    return total_loss / max(n_used, 1), aux


def _retoken_forward(self, pixel_values, input_ids, attention_mask=None, labels=None,
                     answer_start=None, question_end=None, image_flags=None,
                     relevant_images=None, num_images=None, position_ids=None, **kwargs):
    """Two-pass InternVLChatModel.forward for ReToken training.

    Pass 1 (always): retrieval BCE on the question region (system+images+question
    up to its <|im_end|>, no assistant header, no answer) + X_r.
    Pass 2 (loss_type='combination'): standard LM cross-entropy on the FULL
    sequence (prompt + answer) via the ORIGINAL InternVL forward, with NO X_r --
    so the retrieval token never affects answer generation, and the answer never
    affects the retrieval token.
    """
    assert self.img_context_token_id is not None, "set model.img_context_token_id first"
    device = input_ids.device
    iflags = image_flags.squeeze(-1)
    B, max_len = input_ids.shape

    # retrieval pass operates on the QUESTION region [0, question_end)
    if torch.is_tensor(question_end):
        qend = question_end.to(device)
    else:
        qend = torch.tensor([int(a) for a in question_end], device=device)
    P = int(qend.max())
    prompt_mask = (torch.arange(P, device=device)[None, :] < qend[:, None]).long()  # (B, P)
    prompt_ids = (input_ids[:, :P] * prompt_mask)                                    # zero out >= question_end

    bce_loss, aux = _retrieval_pass(self, prompt_ids, prompt_mask, pixel_values,
                                    iflags, num_images, relevant_images)
    loss = bce_loss

    loss_type = getattr(self, 'retoken_loss_type', 'retrieval')
    if loss_type == 'combination' and labels is not None:
        lm_out = self._orig_forward(pixel_values=pixel_values, input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    image_flags=image_flags, labels=labels)
        lm_loss = lm_out.loss
        loss = bce_loss + lm_loss
        aux['bce_loss'] = float(bce_loss.detach())
        aux['lm_loss'] = float(lm_loss.detach())

    self._retoken_aux = aux  # last micro-batch (kept for the smoke test)
    # Also buffer per-micro-batch aux so the Trainer can log the gap AVERAGED
    # over a full optimizer step (all grad-accum micro-batches) -> stable signal.
    if not hasattr(self, '_retoken_aux_buffer'):
        self._retoken_aux_buffer = []
    self._retoken_aux_buffer.append(aux)
    return CausalLMOutputWithPast(loss=loss, logits=None,
                                  past_key_values=None, hidden_states=None,
                                  attentions=None)


def enable_retoken(model, tokenizer, retrieval_layer_idx=None, loss_type='retrieval',
                   verbose=True):
    """Attach X_r/W_r/tau, freeze the VLM, set img_context_token_id, and patch
    the forward (two-pass). retrieval_layer_idx defaults to [last layer] from config.
    loss_type: 'retrieval' (BCE only) or 'combination' (BCE + LM)."""
    from internvl.train.constants import IMG_CONTEXT_TOKEN
    if retrieval_layer_idx is None:
        retrieval_layer_idx = [model.language_model.config.num_hidden_layers - 1]
    handles = add_retoken_modules(model, retrieval_layer_idx)
    freeze_for_retoken(model, verbose=verbose)
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model._retoken_hook_handles = handles
    model.retoken_loss_type = loss_type
    # keep the stock forward for the LM (answer) pass in combination mode
    model._orig_forward = model.forward
    model.forward = types.MethodType(_retoken_forward, model)
    if verbose:
        print(f"[ReToken] enabled on layers {retrieval_layer_idx} | loss_type={loss_type} "
              f"(hidden={model.language_model.config.hidden_size}, "
              f"kv_heads={model.language_model.config.num_key_value_heads})")
    return model
