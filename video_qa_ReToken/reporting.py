"""Official per-subset breakdowns, printed at the end of a run."""

# Official-protocol subset scoring (called from main() and reusable from CSVs).
# ---------------------------------------------------------------------------
VIDEOMME_DURATIONS = ['short', 'medium', 'long']
VIDEOMME_CATEGORIES = [
    'Knowledge', 'Film & Television', 'Sports Competition',
    'Artistic Performance', 'Life Record', 'Multilingual',
]
VIDEOMME_TASK_CATEGORIES = [
    'Temporal Perception', 'Spatial Perception', 'Attribute Perception',
    'Action Recognition', 'Object Recognition', 'OCR Problem',
    'Counting Problem', 'Temporal Reasoning', 'Spatial Reasoning',
    'Action Reasoning', 'Object Reasoning', 'Information Synopsis',
]


def _videomme_acc(df_subset, gt_col='correct_choice', pred_col='pred_choice'):
    """Mirror Video-MME's denominator: only rows with a non-empty extracted
    letter count toward `answered`. Returns (correct, answered, acc%)."""
    if not len(df_subset):
        return 0, 0, 0.0
    answered = df_subset[df_subset[pred_col].astype(str).isin(list("ABCD"))]
    correct = (answered[pred_col] == answered[gt_col]).sum()
    n = len(answered)
    return int(correct), int(n), (100.0 * correct / n if n else 0.0)


def print_videomme_subsets(strategy, df):
    """Mirror eval_your_results.py output: per-duration, per-domain,
    per-sub_category (skipped — too long), per-task_type, plus overall."""
    print(f"\n=== Video-MME breakdown — strategy: {strategy} ===")
    if 'duration' not in df.columns:
        print("  (no `duration` column — older CSV without metadata)")
        return
    # Per-duration overall
    print("Per-duration overall:")
    for d in VIDEOMME_DURATIONS:
        sub = df[df['duration'] == d]
        c, n, acc = _videomme_acc(sub)
        print(f"  {d:7s}: {c}/{n} = {acc:.1f}%")
    # Whole-dataset overall
    c, n, acc = _videomme_acc(df)
    print(f"  {'overall':7s}: {c}/{n} = {acc:.1f}%")
    # Per-domain (across all durations)
    if 'domain' in df.columns:
        print("Per-domain:")
        for cat in VIDEOMME_CATEGORIES:
            sub = df[df['domain'] == cat]
            if len(sub):
                _, _, acc = _videomme_acc(sub)
                print(f"  {cat:25s}: {acc:.1f}% (n={len(sub)})")
    # Per-task-type
    task_col = 'task_type' if 'task_type' in df.columns else (
        'question_type' if 'question_type' in df.columns else None
    )
    if task_col is not None:
        print("Per-task-type:")
        for tt in VIDEOMME_TASK_CATEGORIES:
            sub = df[df[task_col] == tt]
            if len(sub):
                _, _, acc = _videomme_acc(sub)
                print(f"  {tt:25s}: {acc:.1f}% (n={len(sub)})")


# LVBench's official scoring: per question_type (a question can list multiple
# types — count it under each), denominator = all questions (no filter on
# extraction). Match maps to the leaderboard's short names.
LVBENCH_TYPE_SHORT = {
    "key information retrieval": "KIR",
    "event understanding": "EU",
    "summarization": "Sum",
    "entity recognition": "ER",
    "reasoning": "Rea",
    "temporal grounding": "TG",
}


def print_lvbench_subsets(strategy, df):
    """Mirror lvbench/metrics/compute_accuracy.py: per question_type accuracy,
    multi-tagging supported (one Q can fall in multiple types). qa_acc==100
    encodes match in our existing CSV format."""
    print(f"\n=== LVBench breakdown — strategy: {strategy} ===")
    if 'question_type' not in df.columns:
        print("  (no `question_type` column — older CSV without metadata)")
        return

    cat_correct = {}
    cat_total = {}
    for _, row in df.iterrows():
        types = row['question_type']
        # The column may be a Python list or a stringified list (after CSV).
        if isinstance(types, str):
            try:
                import ast as _ast
                types = _ast.literal_eval(types)
            except Exception:
                types = [types]
        if not isinstance(types, (list, tuple)):
            types = [types]
        is_correct = float(row.get('qa_acc', 0)) == 100.0
        for t in types:
            cat_total[t] = cat_total.get(t, 0) + 1
            cat_correct[t] = cat_correct.get(t, 0) + (1 if is_correct else 0)
    overall_correct = int((df['qa_acc'] == 100.0).sum())
    overall_total = len(df)
    print("Per question_type (one Q can be tagged with multiple):")
    for t in sorted(cat_total.keys()):
        n, c = cat_total[t], cat_correct[t]
        short = LVBENCH_TYPE_SHORT.get(t, t)
        print(f"  {t:30s} ({short:5s}): {c}/{n} = {100.0*c/n:.1f}%")
    print(f"  {'Overall':30s} ({'':5s}): {overall_correct}/{overall_total} = "
          f"{100.0*overall_correct/overall_total:.1f}%")
