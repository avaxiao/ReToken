"""Dataset loading for long-video QA.

Every loader returns the canonical annotation format the rest of the pipeline
expects::

    [{'video_id', 'video_path',
      'conversations': [{'question', 'choices', 'answer',
                         'temporal_windows'?, 'question_type'?, ...}]}]

Adding a dataset: write a loader (anno_path, video_dir) -> list, register it in
DATASET_LOADERS, and add its paths to DATASET_ANNO_RELPATH / DATASET_VIDEO_RELPATH.
The --dataset CLI choices derive from DATASET_LOADERS below.
"""
import json
import os
import re


# --- dataset layout ----------------------------------------------------------
# Annotation and video paths are derived from one dataset root, passed per run
# with --data_root (default below, edit it to skip the flag). The relative layout
# matches what the README's download commands produce -- change it here if yours
# differs. --anno_path overrides the annotation for a single run.
DEFAULT_DATA_ROOT = '/path/to/datasets'

DATASET_ANNO_RELPATH = {
    'qaego4d': 'qaego4d/test_mc.json',
    'lvbench': 'lvbench/video_info.meta.jsonl',
    'videomme': 'videomme/videomme/test-00000-of-00001.parquet',
}

# QAEgo4D is absent by design: its annotation carries an absolute video_path per
# entry, so nothing is derived from the root for it. The videos still live in
# <root>/qaego4d/videos by convention -- the paths inside the annotation must
# point there (see the README).
DATASET_VIDEO_RELPATH = {
    'lvbench': 'lvbench/videos',
    'videomme': 'videomme/videos',
}


# --- retrieval strategies -----------------------------------------------------
# The single source of truth for --strategies: the CLI choices, the default and
# the help text all derive from this dict. Adding a strategy means adding one
DATASETS_WITHOUT_TEMPORAL_GT = {'videomme'}


def dataset_anno_path(dataset, data_root):
    rel = DATASET_ANNO_RELPATH.get(dataset)
    return None if rel is None else os.path.join(data_root, rel)


def dataset_video_dir(dataset, data_root):
    rel = DATASET_VIDEO_RELPATH.get(dataset)
    return None if rel is None else os.path.join(data_root, rel)



def _to_seconds(t):
    """Parse 'MM:SS' or 'HH:MM:SS' (or plain int seconds) to int seconds."""
    parts = str(t).strip().split(':')
    if len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    return int(parts[0])


def _parse_lvbench_question(text):
    """LVBench packs the question + 4 options into one string. Split them.

    Format: 'Stem text?\n(A) opt1\n(B) opt2\n(C) opt3\n(D) opt4'.
    """
    m = re.search(r'\n\([A-Z]\)\s+', text)
    if not m:
        return text.strip(), []
    stem = text[:m.start()].strip()
    rest = text[m.start():]
    parts = re.split(r'\n\([A-Z]\)\s+', rest)
    choices = [p.strip() for p in parts if p.strip()]
    return stem, choices


def _parse_lvbench_time(time_ref):
    """Convert 'MM:SS-MM:SS' (or HH:MM:SS) to [[start_sec, end_sec]]."""
    if not time_ref or '-' not in str(time_ref):
        return None
    try:
        a, b = str(time_ref).split('-', 1)
        return [[_to_seconds(a), _to_seconds(b)]]
    except Exception:
        return None


def _load_lvbench(anno_path, video_dir):
    """Load LVBench from video_info.meta.jsonl. Skip videos whose mp4 is missing
    (10/103 are unavailable on YouTube as of 2026-04 — terminated/copyright)."""
    out = []
    skipped_missing = 0
    skipped_qa = 0
    with open(anno_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            key = entry['key']
            video_path = os.path.join(video_dir, f'{key}.mp4')
            if not os.path.exists(video_path):
                skipped_missing += 1
                continue
            video_type = entry.get('type')
            convs = []
            for qa in entry.get('qa', []):
                stem, choices = _parse_lvbench_question(qa.get('question', ''))
                if len(choices) < 2:
                    skipped_qa += 1
                    continue
                ans_letter = str(qa.get('answer', '')).strip().upper()
                idx = ord(ans_letter[0]) - ord('A') if ans_letter else -1
                if idx < 0 or idx >= len(choices):
                    skipped_qa += 1
                    continue
                convs.append({
                    'question': stem,
                    'choices': choices,
                    'answer': choices[idx],
                    'temporal_windows': _parse_lvbench_time(qa.get('time_reference')),
                    # LVBench scoring buckets: a question can have multiple
                    # types — its result counts toward each one. We store the
                    # original list and a comma-joined string for CSV.
                    'question_type': qa.get('question_type'),
                    'video_type': video_type,
                    'uid': qa.get('uid'),
                })
            if convs:
                out.append({
                    'video_id': key,
                    'video_path': video_path,
                    'duration_minutes':
                        entry.get('video_info', {}).get('duration_minutes'),
                    'conversations': convs,
                })
    print(f"[lvbench] {len(out)} videos, "
          f"{sum(len(s['conversations']) for s in out)} questions "
          f"(skipped {skipped_missing} missing-video entries, "
          f"{skipped_qa} malformed QAs)")
    return out


def _load_videomme(anno_path, video_dir):
    """Load Video-MME from the test parquet, group rows by videoID into one
    conversation list per video. Video-MME has no temporal GT, so the gt_frames
    strategy is rejected for this dataset (see DATASETS_WITHOUT_TEMPORAL_GT)."""
    import pandas as pd  # local to keep startup light when not used
    df = pd.read_parquet(anno_path)
    grouped = {}
    skipped_missing = 0
    skipped_qa = 0
    opt_prefix_re = re.compile(r'^[\(\[]?[A-Za-z][\)\.\]]\s*')
    for _, row in df.iterrows():
        vid = str(row['videoID'])
        path = os.path.join(video_dir, f'{vid}.mp4')
        if not os.path.exists(path):
            skipped_missing += 1
            continue
        opts = list(row['options']) if row['options'] is not None else []
        choices = []
        for opt in opts:
            s = str(opt).strip()
            m = opt_prefix_re.match(s)
            if m:
                s = s[m.end():]
            choices.append(s.strip())
        if len(choices) < 2:
            skipped_qa += 1
            continue
        ans_letter = str(row['answer']).strip().upper()
        idx = ord(ans_letter[0]) - ord('A') if ans_letter else -1
        if idx < 0 or idx >= len(choices):
            skipped_qa += 1
            continue
        if vid not in grouped:
            grouped[vid] = {
                'video_id': vid,
                'video_path': path,
                'duration': row.get('duration'),
                'domain': row.get('domain'),
                'sub_category': row.get('sub_category'),
                'conversations': [],
            }
        # Video-MME scoring buckets: each question is tallied into its
        # video duration (short/medium/long), domain, sub_category, and
        # task_type. We propagate all four onto the conversation so they
        # land in the saved CSV for offline subset scoring.
        grouped[vid]['conversations'].append({
            'question': str(row['question']),
            'choices': choices,
            'answer': choices[idx],
            'temporal_windows': None,  # not annotated in Video-MME
            'question_type': row.get('task_type'),
            'question_id': row.get('question_id'),
            'duration': row.get('duration'),
            'domain': row.get('domain'),
            'sub_category': row.get('sub_category'),
        })
    out = list(grouped.values())
    print(f"[videomme] {len(out)} videos, "
          f"{sum(len(s['conversations']) for s in out)} questions "
          f"(skipped {skipped_missing} missing-video rows, "
          f"{skipped_qa} malformed QAs)")
    return out


_VIDEOMME_ANSWER_PREFIXES = [
    "The best answer is",
    "The correct answer is",
    "The answer is",
    "The answer",
    "The best option is",
    "The correct option is",
    "Best answer:",
    "Best option:",
    "Answer:",
    "Option:",
    "The correct answer",
    "The correct option",
]


def videomme_extract_letter(s):
    """Mirror Video-MME's official `extract_characters_regex`. Returns the
    extracted letter ("A".."D") or "" if nothing extractable."""
    if s is None:
        return ""
    s = str(s).strip()
    for p in _VIDEOMME_ANSWER_PREFIXES:
        s = s.replace(p, "")
    if len(s.split()) > 10 and not re.search("[ABCD]", s):
        return ""
    m = re.search(r"[ABCD]", s)
    return m.group(0) if m else ""


def format_question_prompt(dataset, question, choices):
    """Dataset-specific MC prompt. Returns the prompt string."""
    letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
    if dataset == 'videomme':
        # Official Video-MME w/o-subtitle prompt (see thanku-all/parse_answer
        # eval_your_results.py + Video-MME README).
        opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
        return (
            "Select the best answer to the following multiple-choice question "
            "based on the video. Respond with only the letter "
            "(A, B, C, or D) of the correct option.\n"
            f"{question}\n{opts}\nThe best answer is:"
        )
    if dataset == 'lvbench':
        opts = "\n".join(f"({letters[i]}) {c}" for i, c in enumerate(choices))
        return (
            f"Question: {question}\nOptions:\n{opts}\n"
            "Respond with only the letter (A, B, C, or D) of the correct option."
        )
    # Default (qaego4d and any other) — keeps existing behavior byte-for-byte.
    opts = "\n".join(f"({letters[i]}) {c}" for i, c in enumerate(choices))
    return (
        f"Question: {question}\nOptions:\n{opts}\n"
        "Only give the best option."
    )


def _load_qaego4d(anno_path, video_dir):
    """QAEgo4D is already in the canonical format and carries absolute video
    paths, so it needs no video_dir."""
    return json.load(open(anno_path))


# --- dataset registry ---------------------------------------------------------
# Adding a dataset means: one loader returning the canonical format documented at
# the top of this file, one entry here, and one entry in DATASET_ANNO_RELPATH
# (plus DATASET_VIDEO_RELPATH if its videos are not named in the annotation).
# --dataset choices derive from this dict.
DATASET_LOADERS = {
    'qaego4d': _load_qaego4d,
    'lvbench': _load_lvbench,
    'videomme': _load_videomme,
}


def load_dataset_anno(dataset, anno_path, data_root=DEFAULT_DATA_ROOT):
    """Dispatch to the right per-dataset loader. Returns canonical anno list."""
    loader = DATASET_LOADERS.get(dataset)
    if loader is None:
        raise ValueError(
            f"Unknown dataset: {dataset}. Known: {sorted(DATASET_LOADERS)}")
    if anno_path is None:
        anno_path = dataset_anno_path(dataset, data_root)
        if anno_path is None:
            raise ValueError(f"--anno_path is required for dataset={dataset}")
    return loader(anno_path, dataset_video_dir(dataset, data_root))
