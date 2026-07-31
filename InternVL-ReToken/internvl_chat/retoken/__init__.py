"""ReToken port for InternVL3.5-8B (OpenGVLab/InternVL3_5-8B).

Adds a single learnable retrieval token X_r, a per-retrieval-layer projection
W_r, and a learnable logit scale tau to a FROZEN InternVLChatModel, trained with
a class-balanced BCE retrieval loss. Mirrors the Qwen3-VL ReToken training in
qwen-vl-finetune, with the model loaded via trust_remote_code.
"""
