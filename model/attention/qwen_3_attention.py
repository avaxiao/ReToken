import numpy as np
import torch


from .qwen_retoken_kv_cache_manager import QwenReTokenContextManager
from .dot_production_attention import get_multi_stage_dot_production_attention
from typing import Optional
from typing import List
import torch.nn.functional as F
import math


def qwen_3_attention_forward(
    n_local, n_init, topk, chunk_size,
    block_size, max_cached_block,
    exc_block_size, _attn_implementation,
    async_global_stream=True,
    pin_memory=False,
    *args, **kwargs
):
    # https://github.com/huggingface/transformers/blob/0fa49db1205e0a2745161ccac46184e7e46b6e2b/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L416

    if _attn_implementation == "flash_attention_2":
        fattn = True
        Attn, _ = get_multi_stage_dot_production_attention(fattn)
    else:
        raise NotImplementedError(f"Attention implementation {_attn_implementation} not supported")

    def forward(self, query : torch.Tensor,
                    key_value : torch.Tensor,
                    position_bias : Optional[torch.Tensor],
                    use_cache: bool,
                    past_key_value,
                    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]],
                    project_q, project_k, project_v, attention_out, q_norm, k_norm,
                    dim_head, num_heads, num_heads_kv,
                    token_count_list: List or None,
                    need_retrieve_flag: List or None,
                    position_embeddings_cache: List or None,
                    position_ids_cache: List or None,
                    visualize: bool = False,
    ):

        """ 1. Project QKV """
        batch_size = query.size(0)
        len_q = query.size(1)
        len_k = key_value.size(1)

        assert use_cache

        query_shape = query.shape[:-1]
        query_shape = (*query_shape, -1, dim_head)
        key_value_shape = key_value.shape[:-1]
        key_value_shape = (*key_value_shape, -1, dim_head)

        h_q = q_norm(project_q(query).view(query_shape)).transpose(1, 2)
        h_k = k_norm(project_k(key_value).view(key_value_shape)).transpose(1, 2)
        h_v = project_v(key_value).view(key_value_shape).transpose(1, 2)

        # cos, sin = position_embeddings
        # h_q, h_k = position_bias.apply_rotary_pos_emb_vision(h_q, h_k, cos, sin)
        local_q, local_k, local_v = h_q, h_k, h_v
        global_q, global_k, global_v = h_q, h_k, h_v

        if past_key_value is None:
            past_key_value = QwenReTokenContextManager(
                position_bias,
                n_init, n_local, 
                block_size, max_cached_block, topk, chunk_size, exc_block_size,
                fattn,
                async_global_stream,
                pin_memory,
                self.config.rope_scaling["mrope_section"],
            )

        # NOTE: Question-answering, fall back to sliding-window attention (infinite_lm)
        if type(past_key_value) is not QwenReTokenContextManager or past_key_value.to_retrieve:

            if type(past_key_value) is QwenReTokenContextManager:  # retrieval
                self.retrieval_stage = True
                self.decoding_stage = False
                gate_temperature = gate_bias = None
                self.retrieval_logs = {}

                compute_retrieved_attention = getattr(past_key_value, 'compute_retrieved_attention', True)
                retreive_all = past_key_value.topk >= need_retrieve_flag.sum()

                if past_key_value.retrieved_block_indices is None and not retreive_all:  # retrieve based on global_q (question's query)

                    if getattr(past_key_value, "trained_module","") == "retrieval_token":
                        retriever_prompt_proj = getattr(self, "retriever_prompt_proj", None)
                        if retriever_prompt_proj is not None:
                            n_heads_t = num_heads_kv if past_key_value.retrieve_with_V_V else num_heads
                            prompt_hidden = query[:, -1:, :]                     # (1, 1, hidden_dim)
                            projected = retriever_prompt_proj(prompt_hidden)     # (1, 1, n_heads_t * head_dim)
                            proj_q = projected.view(1, 1, n_heads_t, dim_head)   # (1, 1, heads, head_dim)
                            proj_q = F.normalize(proj_q, p=2, dim=-1, eps=1e-6)
                            target = proj_q.transpose(1, 2)                      # (1, heads, 1, head_dim)
                        elif past_key_value.retrieve_with_V_V:
                            target = h_v[:, :, -1:]
                            gate_temperature = getattr(self, "retriever_gate_temperature", torch.tensor(math.log(10.0)))
                            gate_temperature = torch.clamp(gate_temperature.exp(), min=1e-4, max=100.0)
                            gate_bias = getattr(self, "retriever_gate_bias", torch.tensor([-1.0]))
                        else:
                            target = h_q[:, :, -1:]

                    else:
                        retrieve_with_V_V = getattr(past_key_value, "retrieve_with_V_V", False)
                        target = h_v if retrieve_with_V_V else h_q

                    past_k, past_v = past_key_value.get_retrieved_kv(
                            target, 
                            token_count_list=token_count_list, 
                            need_retrieve_flag=need_retrieve_flag,
                            gate_temperature=gate_temperature,
                            gate_bias=gate_bias,
                            q_norm=q_norm,
                            k_norm=k_norm
                        )
                else:  # retrieve based on pre-computed retrieved_block_indices
                    if past_key_value.retrieved_block_indices is None:
                        # only reachable when every block is retrieved (retreive_all)
                        past_key_value.set_retrieved_block_indices([list(range(len(token_count_list)))])
                    else:
                        retreive_all = False

                    past_k, past_v = past_key_value.get_retrieved_kv(token_count_list=token_count_list, need_retrieve_flag=need_retrieve_flag)

                update_kv_cache = False  # We do not update KV cache with the input KV (h_k, h_v) because we only use it for retrieval
                self.retrieved_block_indices = past_key_value.retrieved_block_indices
                self.retrieval_logs = getattr(past_key_value, 'retrieval_logs', {})
                recompute_position_embeddings = position_embeddings_cache is None

                _dev = key_value.device
                if position_ids_cache is not None:
                    position_ids_cache = position_ids_cache.to(_dev)
                if position_embeddings_cache is not None:
                    position_embeddings_cache = tuple(
                        _t.to(_dev) for _t in position_embeddings_cache)

                if position_ids_cache is not None:
                    assert position_ids_cache.shape[-1] == token_count_list.sum()
                    position_ids_start_retrieved = position_ids_cache[:, :, :1]
                    if retreive_all:
                        position_ids_start_retrieved = torch.zeros_like(position_ids_start_retrieved) + position_ids_cache[:, :, -1:].max() + 1
                    else:
                        token_cumsum = np.cumsum(token_count_list)
                        position_ids_retrieved_all = []

                        for retrieved_frame_idx in past_key_value.retrieved_block_indices[0]:
                            token_end_idx = int(token_cumsum[retrieved_frame_idx])
                            token_start_idx = token_end_idx - int(token_count_list[retrieved_frame_idx])
                            token_ids_retrieved = position_ids_cache[:, :, token_start_idx:token_end_idx]

                            if recompute_position_embeddings:
                                # compute the real used position embeddings of the retrieved tokens used for RoPE
                                position_ids_gap = token_ids_retrieved[:, :, :1] - position_ids_start_retrieved
                                token_ids_retrieved = token_ids_retrieved - position_ids_gap
                                position_ids_retrieved_all.append(token_ids_retrieved)

                            # update the start position of the next retrieved tokens
                            position_ids_start_retrieved = torch.zeros_like(position_ids_start_retrieved) + token_ids_retrieved[:, :, -1:].max() + 1
                    self.position_ids_start_retrieved = position_ids_start_retrieved

                if position_embeddings_cache is not None:
                    cos_cache, sin_cache = position_embeddings_cache
                    if retreive_all:
                        cos_retrieved, sin_retrieved = cos_cache, sin_cache
                    else:
                        token_cumsum = np.cumsum(token_count_list)
                        cos_retrieved, sin_retrieved = [], []
                        for retrieved_frame_idx in past_key_value.retrieved_block_indices[0]:
                            token_end_idx = int(token_cumsum[retrieved_frame_idx])
                            token_start_idx = token_end_idx - int(token_count_list[retrieved_frame_idx])
                            cos_retrieved.append(cos_cache[:, token_start_idx:token_end_idx])
                            sin_retrieved.append(sin_cache[:, token_start_idx:token_end_idx])
                        cos_retrieved = torch.cat(cos_retrieved, dim=-2)
                        sin_retrieved = torch.cat(sin_retrieved, dim=-2)

                    self.retrieved_position_embeddings = (cos_retrieved, sin_retrieved)
                    cos_q, sin_q = position_embeddings
                    cos_retrieved = torch.cat([cos_retrieved, cos_q], dim=-2)
                    sin_retrieved = torch.cat([sin_retrieved, sin_q], dim=-2)

                else:
                    assert position_ids_cache is not None
                    token_ids_prompt = torch.arange(len_q, device=key_value.device) + position_ids_start_retrieved
                    position_ids_retrieved_all.append(token_ids_prompt)
                    position_ids_retrieved_all = torch.cat(position_ids_retrieved_all, dim=-1)
                    cos_retrieved, sin_retrieved = position_bias.forward(key_value, position_ids_retrieved_all)
                    self.retrieved_position_embeddings = (cos_retrieved[:, :-len_q], sin_retrieved[:, :-len_q])
                    position_embeddings = (cos_retrieved[:, -len_q:], sin_retrieved[:, -len_q:])

            else:  # sliding-window attention
                self.retrieval_stage = False
                past_k = past_key_value[0]
                past_v = past_key_value[1]
                update_kv_cache = True

            """ 2. Update KV w/ past KV cache """

            if past_k is not None and past_v is not None:

                h_k = torch.cat([past_k, h_k], dim=-2)
                h_v = torch.cat([past_v, h_v], dim=-2)
                len_k += past_k.shape[2]

            """ 3. Update KV cache """
            if update_kv_cache:
                if len_k <= n_local + n_init:
                    h_k_cache = h_k
                    h_v_cache = h_v
                else:
                    h_k_cache = torch.cat([h_k[:,:, :n_init, :], h_k[:, :, max(0, h_k.size(-2) - n_local):, :]], dim=2)
                    h_v_cache = torch.cat([h_v[:,:, :n_init, :], h_v[:, :, max(0, h_k.size(-2) - n_local):, :]], dim=2)
                current_key_value = (h_k_cache, h_v_cache)
            else:
                current_key_value = (past_k, past_v)
                if not compute_retrieved_attention or getattr(past_key_value, 'fixed_embedding', False):
                    return key_value, current_key_value

            """ 4. Get local QKV and apply RoPE to local QK """
            h_q_, h_k_, h_v_ = h_q, h_k, h_v
            # h_k_ may exceed n_local when retreive_all loads all blocks

            cos_init, sin_init = position_bias._position_embedding_init
            # _position_embedding_init is a singleton built once on the device
            # of the init-prompt encode; under device_map="auto" this layer may
            # live on another GPU. Moving is a no-op when they already match.
            if cos_init.device != h_q_.device:
                cos_init = cos_init.to(h_q_.device)
                sin_init = sin_init.to(h_q_.device)
            cos_k, sin_k = getattr(self, 'retrieved_position_embeddings', (None, None))
            cos_q, sin_q = position_embeddings
            # device_map: the init/retrieved PE may live on another layer's
            # GPU (the shared rotary module sits on the first device); pin
            # everything to this layer's device before the cats below
            _dev = cos_q.device
            cos_init, sin_init = cos_init.to(_dev), sin_init.to(_dev)
            if cos_k is not None:
                cos_k, sin_k = cos_k.to(_dev), sin_k.to(_dev)

            if cos_q.shape[-2] == 1:
                if h_k_.shape[-2] > cos_init.shape[-2] + cos_k.shape[-2] + cos_q.shape[-2]:
                    self.decoding_stage = True

            if self.retrieval_stage:
                cos_k = torch.cat([cos_init, cos_retrieved], dim=-2)
                sin_k = torch.cat([sin_init, sin_retrieved], dim=-2)
            elif self.decoding_stage:
                cos_prompt, sin_prompt = self._position_embedding_prompt
                cos_k = torch.cat([cos_prompt, cos_q], dim=-2)
                sin_k = torch.cat([sin_prompt, sin_q], dim=-2)
            else: # prefilling stage
                if past_k.shape[-2] == n_init:
                    cos_k = torch.cat([cos_init, cos_q], dim=-2)
                    sin_k = torch.cat([sin_init, sin_q], dim=-2)
                else:
                    cos_k = torch.cat([cos_init, cos_k, cos_q], dim=-2)
                    sin_k = torch.cat([sin_init, sin_k, sin_q], dim=-2)

            pe_k = (cos_k, sin_k)
            local_h_q, local_h_k = position_bias.apply_rotary_pos_emb_vision(
                h_q_, h_k_, position_embeddings, pe_k
            )
            self._position_embedding_prompt = pe_k

            local_h_v = h_v_

            """ 5. Get init QKV and apply RoPE to init Q (Infinite-LM assigns the same position_ids to initial tokens) """
            if len_k > n_local and not self.retrieval_stage:
                assert NotImplementedError("Not implemented")

            else:
                init_h_q = h_q
                init_h_k = torch.empty(
                    (batch_size, num_heads_kv, 0, dim_head),
                    device=h_k.device,
                    dtype=h_k.dtype
                )
                init_h_v = torch.empty(
                    (batch_size, num_heads_kv, 0, dim_head),
                    device=h_v.device,
                    dtype=h_v.dtype
                )

            """ 6. Sliding Window Attention """
            attn = Attn(local_h_q.shape, local_h_q.dtype, local_h_q.device)
            attn.append(local_h_q, local_h_k, local_h_v, sliding_window=n_local)
            attn.append(init_h_q, init_h_k, init_h_v, end=True, sliding_window=(len_k - len_q, n_local), complement_sliding_window=True)
            score, _ = attn.get_result()

            score = score.view(batch_size, num_heads, len_q, dim_head).permute(0, 2, 1, 3) # (batch, len_q, num_heads, dim_head)
            score = score.reshape(batch_size, len_q, num_heads * dim_head) # (batch, len_q, num_heads * dim_head)
            score = attention_out(score)

            return score, current_key_value

        # NOTE: Encode video, managed by the KVCacheManager
        else:
            past_key_value._k_norm = k_norm
            o = past_key_value.append(
                local_q, local_k, local_v,
                global_q, global_k, global_v,
                token_count_list=token_count_list,
                position_embeddings=position_embeddings,
                position_embeddings_cache=position_embeddings_cache,
            )

            o = o.view(batch_size, num_heads, len_q, dim_head).permute(0, 2, 1, 3)
            o = o.reshape(batch_size, len_q, dim_head * num_heads)
            o = attention_out(o)

            return o, past_key_value

    return forward
