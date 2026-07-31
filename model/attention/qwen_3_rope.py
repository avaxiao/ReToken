import torch
from typing import Callable, Optional
from transformers.modeling_rope_utils import dynamic_rope_update, ROPE_INIT_FUNCTIONS
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig


class RotaryEmbeddingQwen3VL(torch.nn.Module):
    """
    Rotary position embeddings based on those in
    https://github.com/huggingface/transformers/blob/0fa49db1205e0a2745161ccac46184e7e46b6e2b/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L278
    """
    inv_freq: torch.Tensor  # fix linting for `register_buffer`
    def __init__(self, config: Qwen3VLTextConfig, device, mrope_section):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self._position_embedding_init = None

        self.config = config
        self.mrope_section = mrope_section
        self.rope_type = self.config.rope_scaling["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = inv_freq

        self.mrope_section = config.rope_scaling.get("mrope_section", [24, 20, 20])

        self._seq_len_cached = -1
        self._cos_cached = None
        self._sin_cached = None

    def rotate_half(self, x):
        # https://github.com/huggingface/transformers/blob/0fa49db1205e0a2745161ccac46184e7e46b6e2b/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L109
        """Rotates half the hidden dims of the input."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    @staticmethod
    def compute_default_rope_parameters(
        config: Optional[Qwen3VLTextConfig] = None,
        device: Optional["torch.device"] = None,
        seq_len: Optional[int] = None,
    ) -> tuple["torch.Tensor", float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
            device (`torch.device`):
                The device to use for initialization of the inverse frequencies.
            seq_len (`int`, *optional*):
                The current sequence length. Unused for this type of RoPE.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """

        base = getattr(config, "rope_theta", None)
        if base is None and getattr(config, "rope_scaling", None):
            base = config.rope_scaling["rope_theta"]

        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

        attention_factor = 1.0  # Unused in this type of RoPE

        # Compute the inverse frequencies
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, attention_factor

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, device, position_ids):
        # In contrast to other models, Qwen3VL has different position ids for the grids
        # So we expand the inv_freq to shape (3, ...)
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)

        device_type = device.type if isinstance(device.type, str) and device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(device), sin.to(device)

    def apply_interleaved_mrope(self, freqs, mrope_section):
        """Apply interleaved MRoPE to 3D rotary embeddings.
        Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
        interleaved [THWTHWTHW...TT], preserving frequency continuity.
        args:
            x: (3, bs, seq_len, head_dim // 2)
            mrope_section: (3,)
        returns:
            x_t: (bs, seq_len, head_dim // 2)
        """
        freqs_t = freqs[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    def concat_pe(
        self, pe_a: tuple[torch.Tensor, torch.Tensor], pe_b: tuple[torch.Tensor, torch.Tensor], seq_dim= -2
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_a, sin_a = pe_a
        cos_b, sin_b = pe_b
        # pe_a is often the init PE, pinned to the device it was built on, while
        # pe_b follows the calling layer's device under device_map="auto".
        if cos_a.device != cos_b.device:
            cos_a = cos_a.to(cos_b.device)
            sin_a = sin_a.to(cos_b.device)
        cos = torch.cat([cos_a, cos_b], dim=seq_dim)
        sin = torch.cat([sin_a, sin_b], dim=seq_dim)
        return (cos, sin)

    def apply_rotary_pos_emb_one_angle(
        self, x: torch.Tensor, position_embeddings
    ):
        dtype = x.dtype
        cos, sin = position_embeddings

        if cos.dim() == 3:
            cos = cos[:, -1:, :]
            sin = sin[:, -1:, :]
        elif  cos.dim() == 4:
            cos = cos[:, :, -1:, :]
            sin = sin[:, :, -1:, :]
        return ((x.float() * cos) + (self.rotate_half(x).float() * sin)).to(dtype)


    def apply_rotary_pos_emb_adapt(self, x: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor], seq_dim= -2):
        dtype = x.dtype
        cos, sin = position_embeddings
        target_len = x.shape[seq_dim]
        if cos.shape[seq_dim] > target_len:
            cos = cos[:, -target_len:]
            sin = sin[:, -target_len:]
        return ((x.float() * cos) + (self.rotate_half(x).float() * sin)).to(dtype)

    def apply_rotary_pos_emb_shift(self, x, length, right, cos, sin):
        if cos.shape[-2] > length and right > length:
            if cos.dim() == 2:
                cos = cos[right-length:right, :]
                sin = sin[right-length:right, :]
            elif cos.dim() == 3:
                cos = cos[:, right-length:right, :]
                sin = sin[:, right-length:right, :]
            elif  cos.dim() == 4:
                cos = cos[:, :, right-length:right, :]
                sin = sin[:, :, right-length:right, :]
        dtype = x.dtype
        return ((x.float() * cos) + (self.rotate_half(x).float() * sin)).to(dtype)

    def apply_rotary_pos_emb_vision(
        self, q: torch.Tensor, k: torch.Tensor, pe_q: tuple[torch.Tensor, torch.Tensor], pe_k: tuple[torch.Tensor, torch.Tensor], seq_dim= -2
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_q, sin_q = pe_q
        cos_k, sin_k = pe_k
        return (
            self.apply_rotary_pos_emb_shift(q, q.size(seq_dim), k.size(seq_dim), cos_q, sin_q),
            self.apply_rotary_pos_emb_shift(k, k.size(seq_dim), k.size(seq_dim), cos_k, sin_k),
        )
