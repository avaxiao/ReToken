"""Retrieval strategies: which encoded blocks the model attends to.

All strategies share one encode of the video, so comparisons between them are
exact rather than confounded by re-encoding.

Adding a strategy: add an entry to STRATEGIES and a branch to select_blocks().
The --strategies CLI choices derive from STRATEGIES.
"""
import numpy as np

# The single source of truth for --strategies: the CLI choices, the default and
# the help text all derive from this dict.
STRATEGIES = {
    'gt_frames': "oracle -- the annotated ground-truth window "
                 "(requires temporal annotations; see DATASETS_WITHOUT_TEMPORAL_GT)",
    'evenly_sample': "baseline -- retrieve_size blocks spaced evenly over the video",
    'retoken': "this repo's method -- the trained retrieval token picks the blocks",
}


def select_blocks(strategy, n_frames, n_layers, gt_frames, retrieve_size,
                  frame_to_block):
    """Return per-layer block indices for `strategy`, or None.

    None means "no externally supplied indices": the model runs its own
    retrieval during the QA forward pass (what 'retoken' does).

    `frame_to_block` maps frame indices to block indices in token_count_list
    (it accounts for template token blocks).
    """
    if strategy == 'gt_frames':
        gt_blocks = sorted({b for b in gt_frames if b < n_frames})
        if len(gt_blocks) == 0:
            # This question has no usable window: fall back to even sampling.
            # A dataset with NO windows at all is rejected up front instead,
            # see DATASETS_WITHOUT_TEMPORAL_GT in datasets.py.
            frame_indices = sorted(set(
                np.linspace(0, n_frames - 1, retrieve_size, dtype=int)))
        elif len(gt_blocks) < retrieve_size:
            frame_indices = gt_blocks
        else:
            frame_indices = sorted(set(np.array(gt_blocks)[
                np.linspace(0, len(gt_blocks) - 1, retrieve_size, dtype=int)]))
        return [frame_to_block(frame_indices)] * n_layers

    elif strategy == 'evenly_sample':
        frame_indices = sorted(set(
            np.linspace(0, n_frames - 1, retrieve_size, dtype=int)))
        return [frame_to_block(frame_indices)] * n_layers

    elif strategy == 'retoken':
        return None

    raise ValueError(f"Unknown strategy: {strategy}. Known: {sorted(STRATEGIES)}")
