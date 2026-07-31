import torch

import numpy as np
from typing import Optional, Tuple
from typing import List


from .dot_production_attention import get_multi_stage_dot_production_attention


# Allocate a fixed-size block of GPU memory specifically for storing the KV-Cache of the local_window.
class CudaCache:
    def __init__(self, num_units, unit_size, dtype, dynamic=False, device="cuda"):
        self.device = device  # the owning layer's GPU (multi-GPU device_map support)
        self.num_units = num_units  # n_block
        self.unit_size = unit_size  # block_size * hidden_dim * 2
        self.dtype = dtype

        if dynamic:
            self.data = [None] * num_units
        else:
            self.data = torch.empty(
                (num_units, unit_size),
                device = device,
                dtype=dtype
            )
        self.idle_set = set(list(range(num_units)))

    def alloc(self):
        assert len(self.idle_set) > 0
        idx = self.idle_set.pop()
        return self.data[idx], idx

    def delete(self, idx):
        assert idx not in self.idle_set
        self.idle_set.add(idx)


# The KV-Cache management unit supports data transfer between the CPU and GPU.
class MemoryUnit:
    # Initialize the KV-Cache management unit and store it on the CPU.
    def __init__(
        self, 
        kv: Tuple[torch.Tensor, torch.Tensor], 
        cache: CudaCache, 
        load_to_cache: bool = False, 
        pin_memory: bool = False,
    ):
        self.cache = cache

        if kv[0].is_cuda:
            # Synchronous offload: a non_blocking GPU->CPU copy allocates a pinned
            # staging buffer each time, and this runs ~120k times per long video
            # until cudaHostAlloc fails with GPU memory still free.
            cpu_data = tuple(_t.contiguous().to("cpu", non_blocking=False) for _t in kv)
        else:
            cpu_data = tuple(_t.contiguous() for _t in kv)

        if pin_memory:
            cpu_data = tuple(_t.pin_memory() for _t in cpu_data)

        if load_to_cache:
            gpu_data, gpu_data_id = cache.alloc()
            gpu_data = gpu_data.view((2,) + kv[0].shape)
            gpu_data[0].copy_(kv[0], non_blocking=True)
            gpu_data[1].copy_(kv[1], non_blocking=True)
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream())
        else:
            gpu_data, gpu_data_id = None, None
            event = None

        self.cpu_data = cpu_data
        self.gpu_data = gpu_data
        self.gpu_data_id = gpu_data_id
        self.event = event

    # Load data from the CPU to the GPU and copy it to 'target' when necessary.
    # target: 2x (n_head, n_token, head_dim), on GPU
    def load(self, target: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> bool:
        if self.gpu_data is not None:
            if target is not None:
                target[0].copy_(self.gpu_data[0], non_blocking=True)
                target[1].copy_(self.gpu_data[1], non_blocking=True)
                target_event = torch.cuda.Event()
                target_event.record(torch.cuda.current_stream())
            else:
                target_event = None

            return False, target_event

        gpu_data, gpu_data_id = self.cache.alloc()
        if gpu_data is None:
            data_size = 2 * self.cpu_data[0].numel()
            gpu_data = torch.empty(data_size, device = getattr(self.cache, "device", "cuda"), dtype=self.cache.dtype)

        gpu_data = gpu_data.view((2,) + self.cpu_data[0].shape)
        if target is not None:
            target[0].copy_(self.cpu_data[0], non_blocking=True)
            target[1].copy_(self.cpu_data[1], non_blocking=True)
            target_event = torch.cuda.Event()
            target_event.record(torch.cuda.current_stream())
            gpu_data[0].copy_(target[0], non_blocking=True)
            gpu_data[1].copy_(target[1], non_blocking=True)

        else:
            gpu_data[0].copy_(self.cpu_data[0], non_blocking=True)
            gpu_data[1].copy_(self.cpu_data[1], non_blocking=True)

        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream())
        self.event = event
        self.gpu_data = gpu_data
        self.gpu_data_id = gpu_data_id

        return True, target_event

    # Get the KV-Cache stored on GPU
    def get(self):
        assert self.gpu_data is not None
        self.event.wait()
        return self.gpu_data

    # Clear the KV-Cache stored on GPU
    def offload(self):
        assert self.gpu_data is not None
        self.event.wait()
        self.gpu_data = None
        self.cache.delete(self.gpu_data_id)
        self.gpu_data_id = None

    def calculate_cpu_memory(self):
        return len(self.cpu_data) * self.cpu_data[0].numel() * self.cpu_data[0].element_size()


# A dynamically growing vector cache on the GPU, used to store representative vectors of video frames.
class VectorTensor:
    # Initialize an empty cache of size (16, hidden_dim) on the GPU.
    def __init__(
        self, 
        hidden_size,
        element_dtype,
        device
    ):
        init_cached_size = 16
        self.data = torch.empty(
            (init_cached_size, hidden_size),
            dtype=element_dtype,
            device=device
        )
        self.length = 0
        self.cache_size = init_cached_size
        self.hidden_size = hidden_size

    # Double the size of the cache.
    def append_cache(self):
        new_cache_size = self.cache_size * 2
        data_shape = self.data.shape
        new_data = torch.empty(
            (new_cache_size,) + data_shape[1:],
            device=self.data.device,
            dtype=self.data.dtype
        )
        new_data[:self.cache_size,...].copy_(self.data)
        self.data = new_data
        self.cache_size = new_cache_size

    # Append a frame vector to the cache, and expand the cache if it exceeds the current cache size.
    def append(self, tensor: torch.Tensor):
        assert tensor.dtype == self.data.dtype
        assert tensor.size(1) == self.hidden_size, f'{tensor.size(1)}, {self.hidden_size}'
        assert tensor.is_contiguous()
        if tensor.device != self.data.device:
            tensor = tensor.to(self.data.device, non_blocking=False)

        append_l = tensor.size(0)

        while self.length + append_l > self.cache_size:
            self.append_cache()

        self.data[self.length: self.length+append_l, ...].copy_(tensor)

        self.length += append_l

    # Get the cached frame vectors
    def to(self, device):
        device = torch.device(device)
        if self.data.device != device:
            self.data = self.data.to(device, non_blocking=False)
        return self

    def get_cosine_similarity(self, tensor: torch.Tensor, head_num, dim_head, normalize=False, q_norm=None, k_norm=None):
        # Keys are already normalized during offloading (k_norm for K, raw for V)
        key = self.data[:self.length].float()
        query = tensor[None, :].float()

        query_dim = tensor.size(0)
        if query_dim != self.hidden_size:
            stored_heads = self.hidden_size // dim_head
            query_heads = query_dim // dim_head
            group_size = stored_heads // query_heads
            key = key.reshape(-1, stored_heads, dim_head)
            key = key.reshape(-1, query_heads, group_size, dim_head).mean(dim=2)
            key = key.reshape(-1, query_dim)

        logits = torch.matmul(query, key.T)
        logits = logits[0]   # (T,)
        assert logits.dim() == 1 and logits.size(0) == self.length
        return logits

    def __len__(self):
        return self.length


GLOBAL_STREAM = None


class QwenReTokenContextManager:
    def __init__(self, 
                 position_embedding,
                 n_init, n_local, 
                 block_size, max_cached_block, topk, chunk_size, exc_block_size, 
                 fattn: bool = False,
                 async_global_stream: bool = False,
                 pin_memory: bool = False,
                 mrope_section: List[int] = None,
    ):
        self.length = 0  # number of tokens in the KV-Cache
        self.position_embedding = position_embedding
        self.n_init = n_init
        self.n_local = n_local
        self.block_size = block_size
        self.max_cached_block = max_cached_block
        self.exc_block_size = exc_block_size
        assert exc_block_size <= n_local # no global token in input
        self.topk = topk
        self.chunk_size = chunk_size
        self.Attn, _ = get_multi_stage_dot_production_attention(fattn)
        self.fattn = fattn
        self.initialized = False
        self.load_count = 0
        self.async_global_stream = async_global_stream
        self.pin_memory = pin_memory
        self.mrope_section = mrope_section

        global GLOBAL_STREAM
        if self.async_global_stream and GLOBAL_STREAM is None:
            GLOBAL_STREAM = torch.cuda.Stream()

        self.reset_retrieval()

    def _remove_lru_blocks(self, u, num_remove: Optional[int] = None, ignore_blocks = None):
        if num_remove is None:
            num_remove = len(self.cached_blocks[u]) - self.max_cached_block

        if num_remove <= 0:
            return

        lst = list(self.cached_blocks[u].items())
        lst.sort(key=lambda x: x[1])

        removed = 0
        for i in range(len(lst)):
            idx = lst[i][0]
            if ignore_blocks is None or (idx not in ignore_blocks):
                self.global_blocks[u][idx].offload()
                self.cached_blocks[u].pop(idx)
                removed += 1

            if removed >= num_remove:
                return

    # handle GQA, k: (batch_size, n_head_kv, length, dim_head) -> (batch_size, n_head, length, dim_head)
    def _from_group_kv(self, tensor):
        # tensor: (batch_size, n_head_kv, length, dim_head)
        assert tensor.dim() == 4 
        assert tensor.size(1) == self.num_heads_kv
        if self.num_heads == self.num_heads_kv:
            return tensor
        _, _, length, dim_head = tensor.shape
        num_group = self.num_heads // self.num_heads_kv
        tensor = tensor.view((self.num_units, self.unit_size_kv, 1, length, dim_head))  # (batch_size, n_head_kv, 1, length, dim_head)
        tensor = tensor.expand((self.num_units, self.unit_size_kv, num_group, length, dim_head)).reshape((self.num_units, self.num_heads, length, dim_head))  # (batch_size, n_head, length, dim_head)
        return tensor

    def init(
        self, 
        local_q, local_k, local_v,
        global_q, global_k, global_v,
        dynamic=False,
        position_embeddings=None,
    ):
        """
        Only use the metadata of these parameters, such as shape, dtype, and device.
        """
        assert local_q.dim() == 4
        batch_size, num_heads, len_q, dim_head = local_q.shape
        num_heads_kv = local_k.size(1)

        for _t in [local_q, local_k, local_v, global_q, global_k, global_v]:
            assert _t.size(0) == batch_size
            assert (_t.size(1) == num_heads or _t.size(1) == num_heads_kv)
            assert _t.size(2) == len_q
            assert _t.size(3) == dim_head
            assert _t.is_cuda

        self.batch_size = batch_size
        self.num_heads = num_heads
        self.num_heads_kv = num_heads_kv
        self.dim_head = dim_head
        self.num_units = batch_size
        self.unit_size = num_heads
        self.unit_size_kv = num_heads_kv

        self.global_blocks = [[] for _ in range(self.num_units)] # context memory's KV-Cache: [ batch_size x [memory_unit] ]
        self.cached_blocks = [{} for _ in range(self.num_units)] # relavency scores of blocks: batch_size x {block_id: block_score}
        self.num_global_block = 0

        self._local_frame_id = 0
        self._global_frame_id = 0
        self._global_offload_frame_id = 0

        # context memory's representative keys/values: batch_size x (n_blocks, hidden_dim)
        block_k_device = global_k.device
        self.block_k = [VectorTensor(
            dim_head * self.unit_size, global_k.dtype, block_k_device
        ) for _ in range(self.num_units)]
        self.block_v = [VectorTensor(
            dim_head * self.num_heads_kv, global_k.dtype, global_k.device
        ) for _ in range(self.num_units)]

        # local KV
        self.local_k = torch.empty((self.num_units, self.unit_size_kv, 0, dim_head), dtype=local_k.dtype, device=local_k.device)  # (batch_size, n_head_kv, 0, dim_head)
        self.local_v = torch.empty((self.num_units, self.unit_size_kv, 0, dim_head), dtype=local_v.dtype, device=local_v.device)

        # global KV that are not yet processed into blocks.
        # 2 x (batch_size, n_head_kv, length, dim_head)
        self.global_remainder = (
            torch.empty((self.num_units, self.unit_size_kv, 0, dim_head), dtype=global_k.dtype, device=global_k.device),
            torch.empty((self.num_units, self.unit_size_kv, 0, dim_head), dtype=global_v.dtype, device=global_v.device),
        )

        # init KV
        self.init_k = torch.empty((self.num_units, self.unit_size_kv, 0, dim_head), dtype=global_k.dtype, device=global_k.device)
        self.init_v = torch.empty((self.num_units, self.unit_size_kv, 0, dim_head), dtype=global_k.dtype, device=global_k.device)
        self.init_exc = False
        self.dtype = local_q.dtype

        if self.position_embedding is not None:
            self.position_embedding._position_embedding_init = position_embeddings

        # buffering global KV during attention computations
        # (2, batch_size, n_head_kv, L, dim_head)
        self.buffer_len = (self.topk * self.block_size + self.n_init) * 1
        self.global_buffer = torch.zeros(
                (2, self.num_units, self.unit_size_kv, self.buffer_len , dim_head),
                dtype = global_k.dtype, device=global_k.device
            )
        self.global_buffer_init_st = 0
        self.global_buffer_init_ed = 0
        self.cuda_cache = CudaCache(
            self.max_cached_block * self.num_units,
            self.unit_size_kv * self.block_size * dim_head * 2,
            local_k.dtype,
            dynamic=dynamic,
            device=local_k.device,
        )  # (max_cached_block * batch_size, block_size * D * 2)

        self.initialized = True

    def set_retrieval(self):
        self.to_retrieve = True

    def reset_retrieval(self):
        self.similarity = None
        self.retrieved_block_indices = None
        self.to_retrieve = False

    def set_retrieved_block_indices(self, retrieved_block_indices):
        # retrieved_block_indices (list): batch_size x n_frames
        if isinstance(retrieved_block_indices, torch.Tensor):
            retrieved_block_indices = retrieved_block_indices.cpu().tolist()
        self.retrieved_block_indices = retrieved_block_indices

    def get_retrieved_kv(self, query=None, token_count_list=None, need_retrieve_flag=None, gate_temperature=None, gate_bias=None, q_norm=None, k_norm=None):
        """retrieve context blocks with retrieved_block_indices
        query: (batch_size, num_heads, length, dim_head)
        return [init_k, retrieved_k] and the respective v
        """

        if query is not None:  # retrieve based on the attention score between query and context's representative keys
            block_topk = self._calc_block_topk(query, token_count_list=token_count_list, need_retrieve_flag=need_retrieve_flag, gate_temperature=gate_temperature, gate_bias=gate_bias, q_norm=q_norm, k_norm=k_norm)
            self.set_retrieved_block_indices(block_topk)

        assert len(self.retrieved_block_indices) == self.num_units

        global_h_k = self.global_buffer[0]
        global_h_v = self.global_buffer[1]

        if token_count_list is None:
            token_count_sum = None
        else:
            token_count_sum = np.cumsum(token_count_list)

        with torch.cuda.stream(GLOBAL_STREAM):
            if self.init_exc:  # init KV were loaded in global_h_k, context KV were offloaded in global_blocks
                # offload LRU blocks
                for u in range(self.num_units):
                    num_remove = len(self.cached_blocks[u]) - self.max_cached_block
                    for b_idx in self.retrieved_block_indices[u]:
                        if b_idx not in self.cached_blocks[u]:
                            num_remove += 1
                    self._remove_lru_blocks(u, num_remove, self.retrieved_block_indices[u])

                self.load_count += 1
                for u in range(self.num_units):
                    for b_idx in self.retrieved_block_indices[u]:
                        self.cached_blocks[u][b_idx] = self.load_count

                # no need to load init KV
                init_st = 0
                init_ed = init_st + self.init_k.size(-2)
                ed = init_ed
                assert self.global_buffer_init_st == init_st or self.global_buffer_init_ed == init_ed

                # load retrieved context KV
                for u in range(self.num_units):
                    var_block_size_sum = 0
                    assert self.retrieved_block_indices[u][-1] < self.num_global_block, f'{self.retrieved_block_indices[u][-1]}, {self.num_global_block}'
                    for cnt, b_idx in enumerate(self.retrieved_block_indices[u]):
                        if token_count_sum is None:
                            # load global_blocks[u][b_idx] onto GPU and make a copy to (global_h_k, global_h_v)
                            st = init_ed + cnt * self.block_size
                            ed = st + self.block_size
                            self.global_blocks[u][b_idx].load((global_h_k[u, :, st:ed, :], global_h_v[u, :, st:ed, :]))
                        else:
                            st = init_ed + var_block_size_sum
                            ed = st + token_count_list[b_idx]
                            var_block_size_sum += token_count_list[b_idx]
                            if global_h_k[u, :, st:ed, :].shape[-2] != ed - st:
                                pad_tensor = torch.zeros(
                                    (self.num_units, self.unit_size_kv, token_count_list[b_idx], global_h_k.shape[-1]), 
                                    dtype=global_h_k.dtype, device=global_h_k.device
                                    )
                                global_h_k = torch.cat([global_h_k, pad_tensor], dim=-2)
                                global_h_v = torch.cat([global_h_v, pad_tensor], dim=-2)
                            self.global_blocks[u][b_idx].load((global_h_k[u, :, st:ed, :], global_h_v[u, :, st:ed, :]))

            else:  # init KV and context are in self.global_remainder
                # load init KV
                init_st = 0
                init_ed = init_st + self.n_init
                global_h_k[:, :, init_st:init_ed] = self.global_remainder[0][:, :, init_st:init_ed]
                global_h_v[:, :, init_st:init_ed] = self.global_remainder[1][:, :, init_st:init_ed]
                ed = init_ed

                # load retrieved context KV
                for u in range(self.num_units):
                    if token_count_sum is not None:
                        selected_token_count_list = np.array(token_count_list)[self.retrieved_block_indices[u]]
                        selected_token_count_sum = np.cumsum(selected_token_count_list)
                    for cnt, b_idx in enumerate(self.retrieved_block_indices[u]):
                        if token_count_sum is None:
                            remainder_st = init_ed + b_idx * self.block_size
                            remainder_ed = remainder_st + self.block_size
                            if remainder_st >= self.global_remainder[0].size(2):
                                break
                            st = init_ed + cnt * self.block_size
                            ed = st + self.block_size
                            global_h_k[u, :, st:ed] = self.global_remainder[0][u, :, remainder_st:remainder_ed]
                            global_h_v[u, :, st:ed] = self.global_remainder[1][u, :, remainder_st:remainder_ed]
                        else:
                            remainder_ed = init_ed + token_count_sum[b_idx]
                            remainder_st = remainder_ed - token_count_list[b_idx]
                            assert remainder_st == init_ed + token_count_sum[b_idx-1] if b_idx > 0 else init_ed
                            if remainder_st >= self.global_remainder[0].size(2):
                                break
                            ed = init_ed + selected_token_count_sum[cnt]
                            st = ed - selected_token_count_list[cnt]
                            try:
                                global_h_k[u, :, st:ed] = self.global_remainder[0][u, :, remainder_st:remainder_ed]
                            except Exception:
                                pad_tensor = torch.zeros(
                                    (self.num_units, self.unit_size_kv, selected_token_count_list[cnt], global_h_k.shape[-1]), 
                                    dtype=global_h_k.dtype, device=global_h_k.device
                                    )
                                global_h_k = torch.cat([global_h_k, pad_tensor], dim=-2)
                                global_h_v = torch.cat([global_h_v, pad_tensor], dim=-2)
                                global_h_k[u, :, st:ed] = self.global_remainder[0][u, :, remainder_st:remainder_ed]
                            global_h_v[u, :, st:ed] = self.global_remainder[1][u, :, remainder_st:remainder_ed]

            global_h_k = global_h_k[:, :, :ed, :]
            global_h_v = global_h_v[:, :, :ed, :]

        if self.async_global_stream:
            torch.cuda.current_stream().wait_stream(GLOBAL_STREAM)

        # global_h_k may exceed n_init + n_local when retreive_all loads all blocks
        return global_h_k, global_h_v 

    def get_vision_kv_representative_token(self, all_patch_tokens, token_count_list, normalize, retrieve_with_V_V, k_norm, unit_size):
        if not retrieve_with_V_V:
            all_patch_tokens = self._from_group_kv(all_patch_tokens)  # (batch_size, num_heads, length - n_init, dim_head)
        assert all_patch_tokens.size(-2) == sum(token_count_list), f'{all_patch_tokens.shape}, {sum(token_count_list)}'
        all_patch_tokens = all_patch_tokens.transpose(1, 2)  # (batch_size, length - n_init, num_heads, dim_head)
        all_patch_tokens = all_patch_tokens.reshape(self.num_units, sum(token_count_list), unit_size * self.dim_head)

        start_idx = 0
        patch_chunk_list = []
        token_count_sum = np.cumsum(token_count_list)

        for i, end_idx in enumerate(token_count_sum):
            patch_chunk = all_patch_tokens[:, start_idx:end_idx, :]

            #         frame_idx += 1

            patch_chunk = patch_chunk.mean(dim=-2, keepdim=False)
            patch_chunk_list.append(patch_chunk)
            start_idx = end_idx

        vision_tokens = torch.stack(patch_chunk_list, dim=1)  # (batch_size, block_num, dim)
        if normalize:
            block_num = len(token_count_list)
            vision_tokens = vision_tokens.reshape(self.num_units, block_num, unit_size, self.dim_head)
            if retrieve_with_V_V:
                vision_tokens = torch.nn.functional.normalize(vision_tokens, p=2, dim=-1)
            else:
                vision_tokens = k_norm(vision_tokens)
            vision_tokens = vision_tokens.reshape(self.num_units, block_num, unit_size * self.dim_head)
        return vision_tokens

    # Get the indices of the top-k vectors in self.block_k[u] that have the highest similarity with global_h_q[u].
    # ret: batch_size x topk
    def _calc_block_topk(
        self, global_h_q, token_count_list, need_retrieve_flag=None, visualize=False, gate_temperature=None, gate_bias=None, q_norm=None, k_norm=None
    ):

        logits = None
        self.retrieval_logs = {}
        assert self.num_units == 1, f'{self.num_units}'
        query_token_num = self.num_units

        retrieve_with_V_V = getattr(self, 'retrieve_with_V_V', False)

        if retrieve_with_V_V:
            normalize = False
        else:
            normalize = True

        if retrieve_with_V_V:
            unit_size = self.num_heads_kv
        else:
            unit_size = self.unit_size

        global_h_q = global_h_q.mean(dim=2, keepdim=False)  # (batch_size, num_heads, dim_head)
        assert global_h_q.shape == (query_token_num, unit_size, self.dim_head)

        if normalize:
            if retrieve_with_V_V:
                global_h_q = torch.nn.functional.normalize(global_h_q, p=2, dim=-1)
            else:
                global_h_q = q_norm(global_h_q)
        global_h_q = global_h_q.reshape(-1, self.dim_head * unit_size)  # (batch_size, dim_head * num_heads)

        if self.num_global_block <= self.topk:
            if not self.init_exc:  # The local window has not yet been filled, i.e., KV-Cache offloading has not been activated. Retrieval needs to be performed within the local window.
                assert self.global_remainder[0].size(-2) > self.n_init, f'{self.global_remainder[0].shape}'

                block_num = len(token_count_list)
                if block_num <= self.topk:
                    ret = [list(range(block_num)) for _ in range(self.num_units)]

                else:
                    if retrieve_with_V_V:  # directly use value as key
                        global_k = self.global_remainder[1][:, :, self.n_init:, :]  # (batch_size, n_head_kv, length - n_init, dim_head)
                    else:
                        global_k = self.global_remainder[0][:, :, self.n_init:, :]  # (batch_size, n_head_kv, length - n_init, dim_head)

                    global_h_q_chunk = global_h_q[:, :, None]
                    global_k = self.get_vision_kv_representative_token(global_k, token_count_list, normalize, retrieve_with_V_V, k_norm, unit_size)

                    logits = torch.matmul(global_k, global_h_q_chunk).squeeze(dim=-1)  # (batch_size, block_num)

            else:  # The local window is already filled, but the number of input frames is less than 'topk'.
                ret = [list(range(len(self.global_blocks[0]))) for _ in range(self.num_units)]
        else:
            block_rep = self.block_v if retrieve_with_V_V else self.block_k
            logits = torch.stack([block_rep[u].get_cosine_similarity(global_h_q[u], self.unit_size, self.dim_head, normalize, q_norm=q_norm, k_norm=k_norm) for u in range(self.num_units)])  # (batch_size, block_num)
            if token_count_list is not None and len(token_count_list) > 0:
                assert logits.size(-1) == len(token_count_list), f'{logits.shape}, {sum(token_count_list)}' 

        if logits is not None:

            if need_retrieve_flag is not None:
                logits[:, ~need_retrieve_flag] = min(logits.min(), 0) - 100

            self.similarity = logits
            assert self.topk % self.chunk_size == 0
            remainder_size = logits.shape[1] % self.chunk_size
            chunked_logits = logits[:, :logits.shape[1]-remainder_size].reshape(self.num_units, -1, self.chunk_size).mean(dim=-1)  # (batch_size, block_num // chunk_size)
            if remainder_size > 0:
                remainder_logits = logits[:, -remainder_size:].mean(dim=-1, keepdim=True)  # (batch_size, 1)
                chunked_logits = torch.cat([chunked_logits, remainder_logits], dim=1)
            retrieved_logits, ret = chunked_logits.topk(self.topk//self.chunk_size, dim=1)

            self.retrieval_logs['retrieved_logits'] = {}
            for idx, logit in zip(ret[0], retrieved_logits[0]):
                self.retrieval_logs['retrieved_logits'][idx.item()] = logit.item()

            ret = ret.sort(dim=1)[0]
            #         # +1 to retrieve the <|vision_start|> and the <|vision_end|> tokens
            retrieval_indices = ret[0]

            ret = retrieval_indices[None, :, None]  # (batch_size, topk//chunk_size, 1)
            ret = ret * self.chunk_size + torch.arange(self.chunk_size, device=ret.device)[None, None, :]  # (batch_size, topk//chunk_size, chunk_size)
            ret = ret.reshape(self.num_units, -1)  # (batch_size, topk)
            ret = ret.cpu().tolist()

            # NOTE: The last chunk might cause an index overflow
            for u in range(self.num_units):
                ret[u] = list(filter(lambda idx: idx < logits.shape[1], ret[u]))

        return ret

    # load init KV
    def get_global_hidden_and_mask(self, exc_length, token_count_list_local=None):
        global_h_k = self.global_buffer[0]
        global_h_v = self.global_buffer[1]

        if token_count_list_local is not None:
            assert exc_length == token_count_list_local[self._local_frame_id]
            self._local_frame_id += 1

        global_remainder_ed = self._global_remainder_ed + exc_length
        global_remainder_st = self._global_remainder_st
        global_remainder_len = global_remainder_ed - global_remainder_st

        # prepare init KV-Cache until it's full
        if not self.init_exc and global_remainder_len > self.n_local:
            global_k = self.global_remainder[0]
            global_v = self.global_remainder[1]

            append_init_len = self.n_init - self.init_k.size(-2)
            self.init_k = torch.cat(
                (self.init_k, global_k[:, :, global_remainder_st:global_remainder_st + append_init_len, :]), dim=-2
            )
            self.init_v = torch.cat(
                (self.init_v, global_v[:, :, global_remainder_st:global_remainder_st + append_init_len, :]), dim=-2
            )
            global_remainder_st += append_init_len
            global_remainder_len -= append_init_len

            if self.init_k.size(-2) == self.n_init:
                self.init_exc = True  # init KV-Cache is full

        self._global_remainder_ed = global_remainder_ed
        self._global_remainder_st = global_remainder_st

        # load init KV
        init_st = 0
        init_ed = init_st + self.init_k.size(-2)
        if self.global_buffer_init_st != init_st or self.global_buffer_init_ed != init_ed:  # init KV haven't been loaded into global_h_kv
            global_h_k[:, :, init_st: init_ed, :].copy_(self.init_k, non_blocking=True)
            global_h_v[:, :, init_st: init_ed, :].copy_(self.init_v, non_blocking=True)

        self.global_buffer_init_st = init_st
        self.global_buffer_init_ed = init_ed

        global_h_k = global_h_k[:, :, :init_ed, :]
        global_h_v = global_h_v[:, :, :init_ed, :]

        return global_h_k, global_h_v

    def _append(
        self,
        local_q, local_k, local_v, global_q,
        token_count_list_local=None,
        token_count_list=None,
        position_embeddings=None,
    ):
        """calculate attention results 

        Args:
            local_q (_type_): (batch_size, num_heads, length, dim_head)
            local_k (_type_): (batch_size, num_heads, length, dim_head)
            local_v (_type_): (batch_size, num_heads, length, dim_head)
            global_q (_type_): (batch_size, num_heads, length, dim_head)

        Returns:
            chunk_o: (batch_size, num_heads, length, dim_head)
        """
        # apply RoPE to input QKV
        if self.position_embedding is None:
            local_h_q, local_h_k = local_q, local_k
        else:
            if position_embeddings is None:
                local_h_q, local_h_k = self.position_embedding(local_q, local_k)
            else:
                local_h_q, local_h_k = self.position_embedding.apply_rotary_pos_emb_vision(
                        local_q, local_k, position_embeddings, position_embeddings
                    )
        local_h_v = local_v

        # input Q attends to input + local KV
        attn = self.Attn(local_h_q.shape, local_h_q.dtype, local_h_q.device)
        attn.append(
            local_h_q, local_h_k, local_h_v, 
            get_score=False, sliding_window=self.n_local
        )

        # load init KV
        with torch.cuda.stream(GLOBAL_STREAM):
            global_h_q = global_q
            global_h_k, global_h_v = self.get_global_hidden_and_mask(exc_length=global_q.size(-2), token_count_list_local=token_count_list_local)

        if self.async_global_stream:
            torch.cuda.current_stream().wait_stream(GLOBAL_STREAM)

        # input Q attends to init KV
        attn.append(
            global_h_q, global_h_k, global_h_v, 
            end=True,  # the final append operation
            get_score=False, 
            sliding_window=None,
            complement_sliding_window=True,
        )

        o, _ = attn.get_result()

        if self.async_global_stream:
            GLOBAL_STREAM.wait_stream(torch.cuda.current_stream())

        return o.view((self.batch_size, self.num_heads, -1, self.dim_head))

    def _append_global(
        self, token_count_list=None
    ):
        """offload context memory
        """

        global_remainder_ed = self._global_remainder_ed
        global_remainder_st = self._global_remainder_st

        global_remainder_len = global_remainder_ed - global_remainder_st

        # offload context KV to CPU
        if self.init_exc:
            if token_count_list is None:
                assert global_remainder_len % self.block_size == 0, f'global_remainder_len: {global_remainder_len}, block_size: {self.block_size}'
                while global_remainder_len > 0:
                    global_remainder_len -= self.block_size

                    # Context KV-Cache
                    for u in range(self.num_units):
                        self.global_blocks[u].append((
                            MemoryUnit(
                                (
                                    self.global_remainder[0][u, :, global_remainder_st:global_remainder_st + self.block_size, :],
                                    self.global_remainder[1][u, :, global_remainder_st:global_remainder_st + self.block_size, :]
                                ),
                                self.cuda_cache,
                                False,
                                self.pin_memory
                            )
                        ))

                    # K representative: mean of key stream, k_norm'd
                    raw_k = self.global_remainder[0][:, :, global_remainder_st:global_remainder_st + self.block_size, :]
                    raw_k = self._from_group_kv(raw_k)
                    rep_k = raw_k.mean(dim=-2, keepdim=False)
                    k_norm_fn = getattr(self, '_k_norm', None)
                    if k_norm_fn is not None:
                        rep_k = k_norm_fn(rep_k)
                    rep_k = rep_k.reshape(self.num_units, -1)[:, None, :]
                    for u in range(self.num_units):
                        self.block_k[u].append(rep_k[u])

                    # V representative: mean of value stream, NO normalization
                    raw_v = self.global_remainder[1][:, :, global_remainder_st:global_remainder_st + self.block_size, :]
                    rep_v = raw_v.mean(dim=-2, keepdim=False)
                    rep_v = rep_v.reshape(self.num_units, -1)[:, None, :]
                    for u in range(self.num_units):
                        self.block_v[u].append(rep_v[u])

                    self.num_global_block += 1
                    global_remainder_st += self.block_size

            else:
                token_count_list_local = token_count_list[self._global_offload_frame_id : self._global_frame_id + self._local_frame_id]
                assert global_remainder_len == sum(token_count_list_local), f'global_remainder_len: {global_remainder_len}, token num: {sum(token_count_list_local)}'

                cnt = 0
                while global_remainder_len > 0:
                    global_remainder_len -= token_count_list_local[cnt]

                    # Context KV-Cache
                    for u in range(self.num_units):
                        self.global_blocks[u].append((
                            MemoryUnit(
                                (
                                    self.global_remainder[0][u, :, global_remainder_st:global_remainder_st + token_count_list_local[cnt], :],
                                    self.global_remainder[1][u, :, global_remainder_st:global_remainder_st + token_count_list_local[cnt], :]
                                ),
                                self.cuda_cache,
                                False,
                                self.pin_memory
                            )
                        ))

                    # K representative: k_norm'd
                    blk_len = token_count_list_local[cnt]
                    raw_k = self.global_remainder[0][:, :, global_remainder_st:global_remainder_st + blk_len, :]
                    raw_k = self._from_group_kv(raw_k)
                    rep_k = raw_k.mean(dim=-2, keepdim=False)
                    k_norm_fn = getattr(self, '_k_norm', None)
                    if k_norm_fn is not None:
                        rep_k = k_norm_fn(rep_k)
                    rep_k = rep_k.reshape(self.num_units, -1)[:, None, :]
                    for u in range(self.num_units):
                        self.block_k[u].append(rep_k[u])

                    # V representative: NO normalization
                    raw_v = self.global_remainder[1][:, :, global_remainder_st:global_remainder_st + blk_len, :]
                    rep_v = raw_v.mean(dim=-2, keepdim=False)
                    rep_v = rep_v.reshape(self.num_units, -1)[:, None, :]
                    for u in range(self.num_units):
                        self.block_v[u].append(rep_v[u])

                    global_remainder_st += token_count_list_local[cnt]
                    cnt += 1
                    self._global_offload_frame_id += 1
                    self.num_global_block += 1

        self._global_remainder_ed = global_remainder_ed
        self._global_remainder_st = global_remainder_st

    def append(
        self,
        local_q, local_k, local_v,
        global_q, global_k, global_v,
        token_count_list=None,
        position_embeddings=None,
        position_embeddings_cache=None,
        dynamic=True,
    ):
        # Pre-allocate GPU Memory.
        if not self.initialized:
            self.init(
                local_q, local_k, local_v,
                global_q, global_k, global_v,
                dynamic=dynamic,
                position_embeddings=position_embeddings
            )

        input_length = local_q.size(-2)

        if self.async_global_stream:
            GLOBAL_STREAM.wait_stream(torch.cuda.current_stream())

        # append local KV
        self.local_k = torch.cat((self.local_k, local_k), dim=-2)
        self.local_v = torch.cat((self.local_v, local_v), dim=-2)
        kv_length = self.local_k.size(-2)

        # append global remainder
        with torch.cuda.stream(GLOBAL_STREAM):
            self._global_remainder_st = 0
            self._global_remainder_ed = self.global_remainder[0].size(-2)
            if self._global_remainder_ed > 0:
                pass

            self.global_remainder = (
                torch.cat((self.global_remainder[0], global_k), dim=-2),
                torch.cat((self.global_remainder[1], global_v), dim=-2),
            )

        # apply RoPE to global_q
        with torch.cuda.stream(GLOBAL_STREAM):
            if self.position_embedding is not None:
                if position_embeddings is None:
                    global_q = self.position_embedding.apply_rotary_pos_emb_one_angle(
                            global_q, self.n_local
                        )
                else:
                    global_q = self.position_embedding.apply_rotary_pos_emb_adapt(
                            global_q, position_embeddings
                        )

        o_list = []
        if token_count_list is None:
            for st in range(0, input_length, self.exc_block_size):  # Process the input tokens in blocks.
                ed = min(st + self.exc_block_size, input_length)
                # calculate attention results
                kv_st = max(kv_length + st - input_length - self.n_local, 0)
                kv_ed = kv_length + ed - input_length
                chunk_o = self._append(
                    local_q[:, :, st:ed, :],
                    self.local_k[:, :, kv_st: kv_ed, :],
                    self.local_v[:, :, kv_st: kv_ed, :],
                    global_q[:, :, st:ed, :],
                    position_embeddings=position_embeddings
                )
                o_list.append(chunk_o)
                # offload context memory
                with torch.cuda.stream(GLOBAL_STREAM):
                    self._append_global()
                if self.async_global_stream:
                    torch.cuda.current_stream().wait_stream(GLOBAL_STREAM)
        else:
            self._global_frame_id += self._local_frame_id
            token_count_list_local = token_count_list[self._global_frame_id:]
            self._local_frame_id = 0

            assert sum(token_count_list_local) == input_length
            token_count_sum = np.cumsum(token_count_list_local)

            cos, sin = position_embeddings
            multi_chunk = (
                position_embeddings_cache is not None
                and position_embeddings_cache[0].shape[-2] > input_length
            )
            if multi_chunk:
                pe_emb = self.position_embedding
                _pe_dev = cos.device
                cache_key = (id(position_embeddings_cache), kv_length, str(_pe_dev))
                cached = getattr(pe_emb, "_full_pe_cache", None)
                if cached is None or cached[0] != cache_key:
                    cos_init, sin_init = pe_emb._position_embedding_init
                    cos_cum, sin_cum = position_embeddings_cache
                    full_cos = torch.cat([cos_init.to(_pe_dev), cos_cum.to(_pe_dev)], dim=-2)
                    full_sin = torch.cat([sin_init.to(_pe_dev), sin_cum.to(_pe_dev)], dim=-2)

                    pe_off = full_cos.shape[-2] - kv_length
                    if pe_off < 0:
                        n_missing = -pe_off
                        last_cos = full_cos[:, -1:, ...].expand(
                            full_cos.shape[0], n_missing, *full_cos.shape[2:]
                        )
                        last_sin = full_sin[:, -1:, ...].expand(
                            full_sin.shape[0], n_missing, *full_sin.shape[2:]
                        )
                        full_cos = torch.cat([full_cos, last_cos], dim=-2)
                        full_sin = torch.cat([full_sin, last_sin], dim=-2)
                        # One-time warn so the user sees this is happening.
                        if not getattr(pe_emb, "_pe_extend_warned", False):
                            print(
                                f"[PE EXTEND] cumulative PE was {n_missing} "
                                f"tokens short of KV ({full_cos.shape[-2] - n_missing} "
                                f"< {kv_length}); padded with last PE position. "
                                f"This is a multi-chunk edge case; "
                                f"silenced for the rest of the run."
                            )
                            pe_emb._pe_extend_warned = True
                    pe_emb._full_pe_cache = (cache_key, full_cos, full_sin)
                else:
                    _, full_cos, full_sin = cached
            else:
                full_cos, full_sin = cos, sin
                if full_cos.shape[-2] < kv_length:
                    n_missing = kv_length - full_cos.shape[-2]
                    last_cos = full_cos[:, -1:, ...].expand(
                        full_cos.shape[0], n_missing, *full_cos.shape[2:]
                    )
                    last_sin = full_sin[:, -1:, ...].expand(
                        full_sin.shape[0], n_missing, *full_sin.shape[2:]
                    )
                    full_cos = torch.cat([full_cos, last_cos], dim=-2)
                    full_sin = torch.cat([full_sin, last_sin], dim=-2)

            for i, ed in enumerate(token_count_sum):  # Process the input tokens in blocks.
                st = ed - token_count_list_local[i]
                if st >= input_length:
                    break
                ed = min(ed, input_length)

                kv_ed = kv_length + ed - input_length
                kv_st = max(kv_length + st - input_length - self.n_local, 0)
                pe_off = full_cos.shape[-2] - kv_length
                pe_local = (
                    full_cos[:, pe_off + kv_st: pe_off + kv_ed],
                    full_sin[:, pe_off + kv_st: pe_off + kv_ed],
                )
                local_k = self.local_k[:, :, kv_st: kv_ed, :]
                local_v = self.local_v[:, :, kv_st: kv_ed, :]

                chunk_o = self._append(
                    local_q[:, :, st:ed, :],
                    local_k,
                    local_v,
                    global_q[:, :, st:ed, :],
                    token_count_list_local,
                    token_count_list,
                    position_embeddings=pe_local
                )
                o_list.append(chunk_o)
                # offload context memory
                with torch.cuda.stream(GLOBAL_STREAM):
                    self._append_global(token_count_list)
                if self.async_global_stream:
                    torch.cuda.current_stream().wait_stream(GLOBAL_STREAM)

        self.length += input_length

        # restrict the length of local KV-cache to self.n_local
        if self.local_k.size(-2) >= self.n_local:
            self.local_k = self.local_k[:, :, -self.n_local:, :]
            self.local_v = self.local_v[:, :, -self.n_local:, :]

        # update global remainder
        assert self._global_remainder_ed == self.global_remainder[0].size(-2)
        assert not self.init_exc or self._global_remainder_st == self._global_remainder_ed, f'self.init_exc: {self.init_exc}, global_remainder_st: {self._global_remainder_st}, global_remainder_ed: {self._global_remainder_ed}'
        with torch.cuda.stream(GLOBAL_STREAM):
            self.global_remainder = (
                self.global_remainder[0][:, :, self._global_remainder_st:, :],
                self.global_remainder[1][:, :, self._global_remainder_st:, :]
            )

        ret = torch.cat(o_list, dim=-2)

        return ret

    def size(self, *args, **kwargs):
        return self.length

    def calculate_cpu_memory(self):
        memory = 0
        for u in range(self.num_units):
            for block in self.global_blocks[u]:
                memory += block.calculate_cpu_memory()
        return memory
