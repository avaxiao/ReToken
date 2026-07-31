"""CLI entry point: encode each video once, evaluate multiple retrieval
strategies against that single cache.

    python -m video_qa_ReToken.run_multi_eval \
        --save_dir results/qaego4d --dataset qaego4d \
        --data_root /path/to/datasets --strategies gt_frames evenly_sample retoken

Where things live:
    datasets.py    annotation loaders + dataset paths   (add a dataset)
    strategies.py  which blocks each strategy selects   (add a strategy)
    analyzer.py    the per-video evaluation loop
    reporting.py   official per-subset breakdowns
"""
import argparse
import json
import os
import random
import warnings

import pandas as pd
import logzero
from logzero import logger
from transformers import logging as hf_logging

from video_qa_ReToken.base import str2bool
from video_qa_ReToken.retoken_vqa import DEFAULT_MODEL_PATH, load_retoken_model
from video_qa_ReToken.datasets import (
    DEFAULT_DATA_ROOT, DATASET_LOADERS, DATASETS_WITHOUT_TEMPORAL_GT,
    load_dataset_anno,
)
from video_qa_ReToken.strategies import STRATEGIES
from video_qa_ReToken.analyzer import MultiEvalVQA
from video_qa_ReToken.reporting import print_videomme_subsets, print_lvbench_subsets

def main():
    hf_logging.set_verbosity_error()

    parser = argparse.ArgumentParser(
        description="Encode once, evaluate with multiple retrieval strategies."
    )
    parser.add_argument("--sample_fps", type=float, default=0.5)
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--chunk_idx", type=int, default=0)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument(
        "--data_root", type=str, default=DEFAULT_DATA_ROOT,
        help="Dataset root. Annotation and video paths are derived from it via "
             "DATASET_ANNO_RELPATH / DATASET_VIDEO_RELPATH at the top of this file.",
    )
    parser.add_argument(
        "--anno_path", type=str, default=None,
        help="Annotation path, overriding the one derived from --data_root for "
             "this run. Video directories always come from --data_root.",
    )
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--n_local", type=int, default=30000)
    parser.add_argument("--retrieve_size", type=int, default=1)
    parser.add_argument(
        "--early_layer_budget", type=int, default=None,
        help=(
            "Override the model's early_layer_budget (per-layer topk "
            "for non-retrieval layers when multi_scale is on). Default: keep "
            "the value the model was loaded with (typically 256)."
        ),
    )
    parser.add_argument(
        "--pin_memory", type=str2bool, nargs='?', const=True, default=True,
        help=(
            "Pin host memory for offloaded KV cache blocks (default: True). "
            "Set False for very long videos (e.g. LVBench 140-min clips at "
            "long videos at high fps, where pinned RAM peaks and risks "
            "OOM). pin_memory=False uses ordinary host malloc — slower CPU"
            "↔GPU transfer, but no risk of cudaHostAlloc failure."
        ),
    )
    parser.add_argument("--encode_chunk_size", type=int, default=128)
    parser.add_argument("--debug", type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument("--dataset", type=str, default=None,
                        choices=sorted(DATASET_LOADERS))
    parser.add_argument("--n_debug_videos", type=int, default=None)
    parser.add_argument("--target_pixels", type=int, default=None)
    parser.add_argument("--strategies", nargs='+',
                        default=list(STRATEGIES), choices=list(STRATEGIES),
                        help="Retrieval strategies to evaluate")
    parser.add_argument("--merge_template_blocks", type=str2bool, nargs='?',
                        const=True, default=True,
                        help="Merge <vision_start>/<vision_end> into vision blocks")
    parser.add_argument("--normalize_vv", type=str2bool, nargs='?',
                        const=True, default=False,
                        help="L2-normalize query and block_v in V_V scoring "
                             "(tests the V-magnitude hypothesis for retoken)")
    args = parser.parse_args()

    if 'gt_frames' in args.strategies and args.dataset in DATASETS_WITHOUT_TEMPORAL_GT:
        parser.error(
            f"--strategies gt_frames is not available for --dataset {args.dataset}: "
            f"the benchmark ships no temporal annotations, so there are no GT "
            f"frames to retrieve. Drop it and use evenly_sample as the "
            f"no-retrieval baseline."
        )

    if args.normalize_vv:
        # Force normalize=True for V_V retrieval, making it pure cosine instead
        # of a magnitude-aware dot product. The default skips L2 on both the query
        # and the stored block_v when retrieve_with_V_V is set.
        from model.attention.qwen_retoken_kv_cache_manager import (
            QwenReTokenContextManager,
        )
        import inspect, textwrap, re as _re
        _orig_calc = QwenReTokenContextManager._calc_block_topk
        src = textwrap.dedent(inspect.getsource(_orig_calc))
        new_src = _re.sub(
            r"if retrieve_with_V_V:\s*\n\s*normalize = False\s*\n\s*else:\s*\n\s*normalize = True",
            "normalize = True  # forced by --normalize_vv",
            src,
        )
        local_ns = {}
        exec(new_src, _orig_calc.__globals__, local_ns)
        QwenReTokenContextManager._calc_block_topk = next(
            v for v in local_ns.values() if callable(v)
        )
        print("[PATCH] V_V normalization FORCED ON (cosine scoring)")

    if not args.debug:
        logzero.loglevel(20)
        warnings.filterwarnings('ignore')

    os.makedirs(args.save_dir, exist_ok=True)
    random.seed(2026)


    logger.info(f"Loading model from: {args.model_path}")
    qa_model, qa_processor = load_retoken_model(
        model_path=args.model_path,
        topk=args.retrieve_size,
        n_local=args.n_local,
        early_layer_budget=args.early_layer_budget,
    )

    # projected_V_V_ checkpoints train retriever_prompt_proj at v_proj shape, so
    # the non-V_V reshape would crash. Sync only the language-model sub-config
    # flag, which applies V_V to the retrieval layer alone -- setting
    # qa_model.retrieve_with_V_V would broadcast it to every layer.
    try:
        ckpt_cfg_path = os.path.join(args.model_path, 'config.json')
        if os.path.exists(ckpt_cfg_path):
            with open(ckpt_cfg_path) as f:
                ckpt_cfg = json.load(f)
            ckpt_v_v = ckpt_cfg.get('retrieve_with_V_V', None)
            cur = getattr(qa_model.language_model.config, 'retrieve_with_V_V', False)
            if ckpt_v_v is not None and bool(ckpt_v_v) != bool(cur):
                qa_model.language_model.config.retrieve_with_V_V = bool(ckpt_v_v)
                print(f"[CONFIG SYNC] language_model.config.retrieve_with_V_V "
                      f"set to {ckpt_v_v} (per-layer override; non-retrieval "
                      f"layers keep qa_model.retrieve_with_V_V={qa_model.retrieve_with_V_V})")
    except Exception as e:
        print(f"[CONFIG SYNC] could not read checkpoint config.json: {e}")

    anno = load_dataset_anno(args.dataset, args.anno_path, args.data_root)
    if args.n_debug_videos is not None:
        seen = set()
        filtered = []
        for item in anno:
            vid = item.get('video_id', item.get('video_path', ''))
            if vid not in seen:
                seen.add(vid)
            if len(seen) <= args.n_debug_videos:
                filtered.append(item)
        anno = filtered

    analyzer = MultiEvalVQA(
        strategies=args.strategies,
        anno=anno,
        sample_fps=args.sample_fps,
        qa_model=qa_model,
        qa_processor=qa_processor,
        retrieve_size=args.retrieve_size,
        chunk_size=1,
        num_chunks=args.num_chunks,
        chunk_idx=args.chunk_idx,
        save_dir=args.save_dir,
        dataset=args.dataset,
        encode_chunk_size=args.encode_chunk_size,
        target_pixels=args.target_pixels,
        merge_template_blocks=args.merge_template_blocks,
    )
    # Mirror the global normalize_vv flag inside the analyzer so retrieval
    # applies the same normalization.
    analyzer._force_normalize_vv = bool(args.normalize_vv)
    # Remember the requested host-pinning policy on the model too. _encode_frames
    # deep-copies the init-prompt cache at every video boundary, so it re-applies
    # this value after each copy.
    qa_model._retoken_pin_memory = bool(args.pin_memory)

    def _set_kv_pin_memory(cache, enabled):
        """Apply host pinning policy to a cache list/tuple in-place.

        The long-video encoder starts each video by deep-copying
        qa_model.init_prompt_kv_cache, not qa_model.kv_cache. Updating only the
        live cache silently loses --pin_memory False at the next encode.
        """
        if cache is None:
            return 0
        changed = 0
        for layer_kv in cache:
            if hasattr(layer_kv, 'pin_memory'):
                layer_kv.pin_memory = enabled
                changed += 1
        return changed

    # Offload KV blocks to ordinary (non-pinned) host memory. pin_memory is on
    # by default; very long videos would otherwise exceed the system's pinned-RAM
    # limit.
    if not args.pin_memory:
        live_n = _set_kv_pin_memory(qa_model.kv_cache, False)
        init_n = _set_kv_pin_memory(
            getattr(qa_model, 'init_prompt_kv_cache', None), False
        )
        print(f"[PIN MEMORY] disabled on {live_n} live-cache layers and "
              f"{init_n} init-cache layers — "
              f"offloaded KV will use ordinary host malloc (slower transfer, "
              f"no cudaHostAlloc cap).")

    if args.early_layer_budget is not None:
        qa_model.early_layer_budget = int(args.early_layer_budget)
        # max_cached_block is sized at load time from the model config. A larger
        # --early_layer_budget needs a bigger GPU block pool, so raise it before
        # the first forward pass -- the pool is created lazily from this attribute.
        eff_topk = max(args.retrieve_size, qa_model.early_layer_budget * 2)
        new_max_cached = max(eff_topk + 64, 128)
        bumped = 0
        for layer_kv in qa_model.kv_cache:
            if layer_kv.max_cached_block < new_max_cached:
                layer_kv.max_cached_block = new_max_cached
                bumped += 1
        if bumped:
            print(f"[CACHE BUMP] max_cached_block raised to {new_max_cached} "
                  f"on {bumped} layers (CLI early_layer_budget="
                  f"{qa_model.early_layer_budget} → eff_topk={eff_topk}).")

    print(f"Strategies:         {args.strategies}")
    print(f"Dataset:            {args.dataset}")
    print(f"Sample FPS:         {args.sample_fps}")
    print(f"Retrieve size:      {args.retrieve_size}")
    print(f"Encode chunk size:  {args.encode_chunk_size}")
    print(f"n_local:            {args.n_local}")
    print(f"Target pixels:      {args.target_pixels or '153664 (default, matches LLaVA)'}")
    print(f"Model path:         {args.model_path}")
    print(f"Merge template:     {args.merge_template_blocks}")

    analyzer.analyze(debug=args.debug)

    # Print summary
    print("\n" + "=" * 50)
    print("Results summary:")
    print("=" * 50)
    for strategy in analyzer.strategies:
        records = analyzer.multi_records[strategy]
        if records:
            df = pd.DataFrame(records)
            if 'qa_acc' in df.columns:
                n_correct = (df['qa_acc'] == 100.0).sum()
                print(f"  {strategy:30s}: {n_correct}/{len(df)} = {n_correct/len(df)*100:.1f}%")

    # Per-dataset subset breakdowns matching the official eval protocols.
    if args.dataset == 'videomme':
        for strategy in analyzer.strategies:
            df = pd.DataFrame(analyzer.multi_records[strategy])
            if len(df):
                print_videomme_subsets(strategy, df)
    elif args.dataset == 'lvbench':
        for strategy in analyzer.strategies:
            df = pd.DataFrame(analyzer.multi_records[strategy])
            if len(df):
                print_lvbench_subsets(strategy, df)


if __name__ == "__main__":
    main()
