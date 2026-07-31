"""The evaluation loop: encode each video once, then run every strategy
against that one cache.

Adding a strategy or dataset does not require changes here -- see
strategies.py (STRATEGIES + select_blocks) and datasets.py (DATASET_LOADERS).
"""
import math
import os

import pandas as pd
import torch
from logzero import logger
from tqdm import tqdm

from video_qa_ReToken.retoken_vqa import ReTokenVQA
from video_qa_ReToken.datasets import format_question_prompt, videomme_extract_letter
from video_qa_ReToken.strategies import select_blocks



class MultiEvalVQA(ReTokenVQA):
    """Encode once, evaluate with multiple retrieval strategies."""

    def __init__(self, strategies, **kwargs):
        kwargs['evenly_sample'] = False
        kwargs['use_gt_frames'] = False
        super().__init__(**kwargs)
        self.strategies = list(strategies)
        # Separate records per strategy
        self.multi_records = {s: [] for s in self.strategies}

    def analyze_a_video(self, video_sample):
        video_path = video_sample['video_path']
        video_id = video_sample['video_id']

        # Every strategy shares one encode of the video (see the class docstring).
        if self.strategies:
            # Drop the previous video's snapshot before allocating the new one
            # so the old kv_cache views aren't held alive by self.
            self._post_encoding_state = None
            import gc
            gc.collect()
            torch.cuda.empty_cache()

            # YouTube-sourced benchmarks accumulate unreadable files (truncated
            # downloads, audio-only merges). One bad file should cost its own
            # video, not the whole run -- skip it and keep going. Downstream
            # scoring drops the affected questions.
            try:
                video_frames = self.load_video(video_path)
            except Exception as e:
                logger.warning(
                    f"[skip] cannot decode {video_path} ({type(e).__name__}: "
                    f"{str(e)[:120]}) -- skipping video {video_id}")
                self._undecodable_videos = getattr(self, '_undecodable_videos', [])
                self._undecodable_videos.append(video_id)
                return
            logger.debug(f"Encoding {len(video_frames)} frames for video {video_id}")
            # Don't re-encode the init prompt per video — it leaks GPU memory
            # (each call deepcopies a new init_prompt_kv_cache; the old buffers
            # only get freed at the next GC pass). _encode_frames already
            # deepcopies from the existing init_prompt_kv_cache set at model load.
            self.qa_model.clear_cache()
            torch.cuda.empty_cache()
            n_frames = self._encode_frames(video_frames)
            n_layers = len(self.qa_model.kv_cache)

            # Snapshot the post-encoding clean state once per video. Every
            # question restores to THIS state so that prior questions' QA
            # decoding (and voting's extra forward2) cannot drift the cache
            # between questions.
            self._post_encoding_state = self._save_kv_state()

            for sample in video_sample['conversations']:
                self._run_stored_kv_strategies(
                    video_id, video_path, sample, self.strategies, n_frames, n_layers,
                )

    def _run_stored_kv_strategies(self, video_id, video_path, sample,
                                  strategies, n_frames, n_layers):
        question = sample['question']
        answer = sample['answer']

        gt_frames = []
        gt_temporal_windows = sample.get('temporal_windows', None)
        if gt_temporal_windows:
            for window in gt_temporal_windows:
                start_time, end_time = window
                start_frame = math.floor(start_time * self.sample_fps)
                end_frame = math.ceil(end_time * self.sample_fps)
                gt_frames.extend(range(start_frame, end_frame + 1))

        choices = sample.get('choices', None)
        if choices:
            if answer is None:
                answer = choices[0]
            correct_choice = self.choice_letters[choices.index(answer)]
            question_prompt = format_question_prompt(self.dataset, question, choices)
        else:
            correct_choice = None
            question_prompt = question

        # Restore to the post-encoding snapshot at the START of every question
        # (not just per-strategy). This keeps each question independent of
        # previous questions' QA decoding and voting forward2 mutations, so
        # voting's broadcast pick equals layer-35's standalone pick from a
        # clean forward1.
        clean_state = getattr(self, '_post_encoding_state', None)
        if clean_state is not None:
            self._restore_kv_state(clean_state)
        # Clear the per-layer attention state left on self_attn by the previous
        # question: retrieved_position_embeddings is reused to build RoPE for the
        # keys, so a stale value corrupts this question's retrieval.
        for layer in self.qa_model.language_model.base_model.layers:
            attn = layer.self_attn
            for k in (
                'retrieved_position_embeddings', 'retrieval_stage',
                'decoding_stage', 'retrieval_logs', 'retrieved_block_indices',
                '_position_embedding_prompt', 'position_ids_start_retrieved',
            ):
                if hasattr(attn, k):
                    delattr(attn, k)
        # Voting clears compute_retrieved_attention to skip recomputation, and
        # reset_retrieval() does not restore it -- leaving it False would break
        # retrieval for the next question.
        for layer_kv in self.qa_model.kv_cache:
            layer_kv.compute_retrieved_attention = True
        saved_kv_state = self._save_kv_state()

        for si, strategy in enumerate(strategies):
            # Skip strategies that already have a result for this pair —
            # supports the `analyze()` workflow where a save_dir contains
            # CSVs for some strategies but is missing the rest.
            existing = getattr(self, '_existing_per_strategy', {}).get(strategy)
            if existing is not None and (video_id, question) in existing:
                continue

            self._restore_kv_state(saved_kv_state)

            # Set per-layer topk per question. Otherwise layer_kv.topk keeps the
            # load-time effective_topk, voting sees a mass of tied votes, and every
            # query on a video returns the lowest-indexed block.
            self._apply_per_question_layer_topk()

            # The only strategy using per-layer retrieval-token queries:
            # early layers use early_layer_budget, the retrieval layer retrieve_size.
            perlayer_retrieval = (strategy == 'retoken')
            if perlayer_retrieval:
                self._enter_perlayer_retrieval()

            retrieved_indices = self._get_retrieved_indices(
                strategy, n_frames, n_layers, gt_frames,
            )

            # Snapshot per-layer picks from forward1 BEFORE voting
            # broadcasts the retrieval layer's pick to every layer
            # but harmless if added.
            pre_voting_capture = None
            if strategy == 'retoken':
                pre_voting_capture = self._capture_pre_voting_picks()

            self._run_qa_and_record(
                strategy, video_id, question, question_prompt, answer,
                choices, correct_choice,
                sample.get('temporal_windows', None), gt_frames,
                n_frames, retrieved_indices, sample,
            )

            if pre_voting_capture is not None:
                restore, snapshot = pre_voting_capture
                restore()
                picks = snapshot['picks']
                if (picks is not None and any(p is not None for p in picks)
                        and self.multi_records[strategy]):
                    # Replace any None (layer never set picks) with empty list.
                    picks = [p if p is not None else [] for p in picks]
                    # Wrap each layer's pick in a single-batch list to match the
                    # standard retrieved_block_indices format: n_layers x [batch].
                    self.multi_records[strategy][-1]['retrieved_block_indices'] = picks

            if perlayer_retrieval:
                self._exit_perlayer_retrieval()

    def _run_qa_and_record(self, strategy, video_id, question, question_prompt,
                           answer, choices, correct_choice,
                           gt_temporal_windows, gt_frames,
                           n_frames, retrieved_indices, sample):
        """Run QA and append result to multi_records."""
        if choices:
            # mc=True teacher-forces the prefix 'Best option: (' (see
            # qwen3_VL_retoken.get_prompt), which is right for A/B/C/D datasets.
            response, retrieved_block_indices = self._answer_question(
                question_prompt, question, n_frames,
                max_new_tokens=16,
                retrieved_indices=retrieved_indices,
                mc=True,
            )
            # Video-MME's official protocol uses a stricter regex-based
            # letter extractor; for any other dataset, keep the existing
            # behavior to preserve back-compat with prior CSVs.
            if self.dataset == 'videomme':
                pred_letter = videomme_extract_letter(response) or "X"
            else:
                pred_letter = self.extract_characters_regex(response) if response.strip() else "X"

            if retrieved_indices is not None:
                retrieved_block_indices = retrieved_indices

            record = {
                'video_id': video_id,
                'question': question,
                'choices': choices,
                'answer': answer,
                'correct_choice': correct_choice,
                'pred_answer': response.replace('\n', ''),
                'pred_choice': pred_letter,
                'qa_acc': float(pred_letter == correct_choice) * 100,
                'gt_temporal_windows': gt_temporal_windows,
                'gt_frames': gt_frames,
                'retrieved_block_indices': retrieved_block_indices,
                'retrieve_size': self.retrieve_size,
                'chunk_size': self.chunk_size,
            }
            # Pass through dataset-specific metadata so offline scoring
            # (Video-MME by short/medium/long/domain/sub_category/task_type;
            # LVBench by question_type) can split results.
            for k in ('duration', 'domain', 'sub_category',
                      'question_type', 'task_type', 'video_type',
                      'question_id', 'uid'):
                if k in sample and sample[k] is not None:
                    record[k] = sample[k]
            self.multi_records[strategy].append(record)
        else:
            response, retrieved_block_indices = self._answer_question(
                question_prompt, question, n_frames,
                max_new_tokens=128,
                retrieved_indices=retrieved_indices,
            )
            self.multi_records[strategy].append({
                'video_id': video_id,
                'question': question,
                'answer': answer,
                'pred_answer': response.replace('\n', ''),
                'retrieve_size': self.retrieve_size,
                'chunk_size': self.chunk_size,
            })

        if 'question_type' in sample:
            self.multi_records[strategy][-1]['task'] = sample['question_type']

    def _apply_per_question_layer_topk(self):
        """Set layer_kv.topk per question, mirroring the multi-image solver.

        For two_pass_inference models, retrieval layers (>= voting_layers_range[0])
        get topk = retrieve_size; non-retrieval layers get early_layer_budget.
        For non-two_pass_inference models, every layer gets topk = retrieve_size.
        """
        retrieve_size = int(self.retrieve_size)
        skip_n = int(getattr(self.qa_model, 'early_layer_budget', 0) or 0)
        voting_range = getattr(self.qa_model, 'voting_layers_range', None) or []
        voting_start = voting_range[0] if voting_range else 0
        multi_scale = bool(getattr(self.qa_model, 'two_pass_inference', False))
        for layer_idx, layer_kv in enumerate(self.qa_model.kv_cache):
            if multi_scale and layer_idx < voting_start:
                layer_kv.topk = skip_n if skip_n > 0 else retrieve_size
            else:
                layer_kv.topk = retrieve_size




    def _capture_pre_voting_picks(self):
        """For the standard `retoken` strategy: capture each layer_kv's
        per-layer pick from forward1 BEFORE voting at
        qwen3_VL_retoken.py:855-859 overwrites every layer with the
        broadcast pick.

        Approach: monkey-patch each layer_kv.set_retrieved_block_indices to
        record the FIRST call per layer (= forward1's per-layer pick from
        qwen_retoken_kv_cache_manager.py:398). Voting's later
        set_retrieved_block_indices(broadcast) is ignored because the slot
        is already filled.

        Returns (handle, snapshot_dict). `handle` is callable — invoking it
        restores the original methods. Caller must call it after the QA
        call to undo the patch.
        """
        qa = self.qa_model
        n = len(qa.kv_cache)
        snapshot = {'picks': [None] * n}
        originals = [lk.set_retrieved_block_indices for lk in qa.kv_cache]

        def _make_wrapper(idx, orig):
            def wrapped(rbi):
                if snapshot['picks'][idx] is None:
                    val = rbi
                    if isinstance(val, torch.Tensor):
                        val = val.cpu().tolist()
                    if isinstance(val, list) and val and isinstance(val[0], list):
                        snapshot['picks'][idx] = list(val[0])
                    elif isinstance(val, list):
                        snapshot['picks'][idx] = list(val)
                    else:
                        snapshot['picks'][idx] = val
                return orig(rbi)
            return wrapped

        for i, lk in enumerate(qa.kv_cache):
            lk.set_retrieved_block_indices = _make_wrapper(i, originals[i])

        def _restore():
            for lk, orig in zip(qa.kv_cache, originals):
                lk.set_retrieved_block_indices = orig

        return _restore, snapshot

    def _enter_perlayer_retrieval(self):
        """Make every layer retrieve with the retrieval token's own per-layer
        hidden state as the query (V_V path), instead of the mean-pooled prompt.

        Voting stays on, so voting_layers_range broadcasts the retrieval layer's
        pick to the rest for forward2, and the per-layer topk set by
        _apply_per_question_layer_topk is kept. The pre-hook re-asserts
        retrieve_by_AVG/retrieve_with_V_V on every retrieval forward, which
        internal_retrieval would otherwise reset.
        """
        qa = self.qa_model
        self._poa_saved_voting = qa.retrieval_by_voting
        self._poa_saved_multi = qa.two_pass_inference
        self._poa_saved_topks = [lk.topk for lk in qa.kv_cache]

        def _lm_pre_hook(module, args):
            if getattr(qa.language_model, 'process_stage', 'decoding') == 'retrieval':
                for layer_kv in qa.kv_cache:
                    layer_kv.retrieve_by_AVG = False
                    layer_kv.retrieve_with_V_V = True
            return None
        self._poa_pre_handle = qa.language_model.register_forward_pre_hook(_lm_pre_hook)

    def _exit_perlayer_retrieval(self):
        h = getattr(self, '_poa_pre_handle', None)
        if h is not None:
            h.remove()
            self._poa_pre_handle = None
        qa = self.qa_model
        qa.retrieval_by_voting = self._poa_saved_voting
        qa.two_pass_inference = self._poa_saved_multi
        for lk, t in zip(qa.kv_cache, self._poa_saved_topks):
            lk.topk = t

    def _save_kv_state(self):
        """Save KV cache local window sizes so we can truncate back after Q&A."""
        state = {
            'layers': [],
            'pos_cache_len': len(self.qa_model.language_model.base_model.position_ids_cache)
                if self.qa_model.language_model.base_model.position_ids_cache else 0,
        }
        for layer_kv in self.qa_model.kv_cache:
            state['layers'].append({
                'gr_size': layer_kv.global_remainder[0].size(-2),
                'local_size': layer_kv.local_k.size(-2),
                'length': layer_kv.length,
            })
        return state

    def _restore_kv_state(self, state):
        """Restore KV cache to saved state by truncating appended Q&A tokens.

        Also clears state that previous strategies' voting forward2 may have
        left on layer_kv / self_attn modules — `compute_retrieved_attention`
        gets set False by voting's broadcast (qwen3_VL_retoken.py:860) and
        attn-module attributes (`retrieved_position_embeddings` etc.) carry
        RoPE state from the previous retrieval call. Without resetting them,
        the next strategy's forward1 reads stale flags and either short-
        circuits at qwen_3_attention.py:416-417 or builds RoPE from a
        broadcast-context cache snapshot — corrupting layer-35 V_V picks.
        """
        for layer_kv, ls in zip(self.qa_model.kv_cache, state['layers']):
            gr_size = ls['gr_size']
            local_size = ls['local_size']
            layer_kv.global_remainder = (
                layer_kv.global_remainder[0][:, :, :gr_size, :],
                layer_kv.global_remainder[1][:, :, :gr_size, :],
            )
            layer_kv._global_remainder_ed = gr_size
            layer_kv._global_remainder_st = 0
            layer_kv.local_k = layer_kv.local_k[:, :, :local_size, :]
            layer_kv.local_v = layer_kv.local_v[:, :, :local_size, :]
            layer_kv.length = ls['length']
            layer_kv.reset_retrieval()
            layer_kv.compute_retrieved_attention = True
        # Clear leaked attention-module state from previous strategy/question.
        for layer in self.qa_model.language_model.base_model.layers:
            attn = layer.self_attn
            for k in (
                'retrieved_position_embeddings', 'retrieval_stage',
                'decoding_stage', 'retrieval_logs', 'retrieved_block_indices',
                '_position_embedding_prompt', 'position_ids_start_retrieved',
            ):
                if hasattr(attn, k):
                    delattr(attn, k)
        # Restore position_ids_cache
        pos_cache = self.qa_model.language_model.base_model.position_ids_cache
        if pos_cache is not None:
            saved_len = state['pos_cache_len']
            while len(pos_cache) > saved_len:
                pos_cache.pop()

    def _get_retrieved_indices(self, strategy, n_frames, n_layers, gt_frames):
        """Thin wrapper: the selection logic lives in strategies.select_blocks."""
        return select_blocks(strategy, n_frames, n_layers, gt_frames,
                             self.retrieve_size, self._frame_to_block_indices)

    def analyze(self, debug=False):
        """Override base analyze to use multi_records and save per-strategy CSVs.

        A (video_id, question) pair is treated as "fully done" only when
        EVERY requested strategy already has it. If at least one strategy is
        missing the pair, the video is re-processed and the inner loop skips
        only the strategies that already have it (see
        `_run_stored_kv_strategies`). This lets users add new strategies to
        a save_dir that already contains older runs.
        """
        # Per-strategy completed pairs (used by the inner loop to skip
        # individual strategies that already have a result for a pair).
        self._existing_per_strategy = {s: set() for s in self.strategies}
        for strategy in self.strategies:
            csv_path = os.path.join(self.save_dir, strategy, f'{self.num_chunks}_{self.chunk_idx}.csv')
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                for _, row in df.iterrows():
                    self._existing_per_strategy[strategy].add((row['video_id'], row['question']))
                self.multi_records[strategy] = df.to_dict('records')

        # Intersection across all requested strategies — a pair is fully
        # done only when present in every strategy's CSV.
        if self._existing_per_strategy:
            sets = [self._existing_per_strategy[s] for s in self.strategies]
            fully_done = set.intersection(*sets) if sets else set()
        else:
            fully_done = set()

        video_annos = self.anno.copy()
        new_annos = []
        for video_sample in video_annos:
            video_id = video_sample['video_id']
            convs = video_sample['conversations']
            remaining_convs = [
                conv for conv in convs
                if (video_id, conv['question']) not in fully_done
            ]
            if remaining_convs:
                new_sample = video_sample.copy()
                new_sample['conversations'] = remaining_convs
                new_annos.append(new_sample)

        n_partial = sum(
            1 for s in self.strategies
            for p in self._existing_per_strategy[s] if p not in fully_done
        )
        print(f"Load stored results: {len(fully_done)} fully-done pairs, "
              f"{n_partial} partial entries across strategies, "
              f"remaining {len(new_annos)} videos")
        new_annos = new_annos[:1] if debug else new_annos
        # save every 2 videos (was len//10): CSV writes are cheap, and crash
        # recovery loses everything since the last save
        save_every = 2

        for vid_idx, video_sample in enumerate(tqdm(new_annos)):
            logger.debug(f'video_id: {video_sample["video_id"]}')
            self.analyze_a_video(video_sample)

            if (vid_idx + 1) % save_every == 0 or vid_idx == len(new_annos) - 1:
                self._save_results()

    def _save_results(self):
        """Save per-strategy CSVs."""
        for strategy, records in self.multi_records.items():
            if not records:
                continue
            strategy_dir = os.path.join(self.save_dir, strategy)
            os.makedirs(strategy_dir, exist_ok=True)
            df = pd.DataFrame(records)
            df.to_csv(
                os.path.join(strategy_dir, f'{self.num_chunks}_{self.chunk_idx}.csv'),
                index=False,
            )
