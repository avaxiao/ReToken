"""Evaluation drivers: iterate haystack sizes, invoke the solver, collect results.

run_eval          one topk, per image-count accuracy + recall
run_detailed_eval needle-position ablation
summarize_multi_topk  cross-topk summary table for a multi-topk sweep

Solvers are not called directly here -- they expose run_fast / run_fast_multi_topk
(see solvers/base_solver.py).
"""
import os
import json
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import defaultdict


from reporting import report_number, report_recall

def run_eval(dirname, needle_mode, flag_save_name=None):
    all_files = [f for f in os.listdir(dirname) if f.endswith(".json")]
    data = [json.load(open(os.path.join(dirname, f), "r")) for f in all_files]
    num_images = len(data[0]["result"]["image_paths"])
    if needle_mode == "single_needle":
        interval = max(int(num_images // 10), 1)
        num_buckets = num_images // interval
        bucket_correct = [0] * num_buckets
        bucket_compliance = [0] * num_buckets
        bucket_total = [0] * num_buckets
    else:
        bucket_correct = []
        bucket_compliance = []
        bucket_total = []

    acc_avgs = []
    comp_avgs = []
    N = len(data)
    all_indices = list(range(N))

    # Bootstraping Evaluation
    correct = 0
    compliance = 0
    total = 0

    recall_log = None
    topk_log = None
    layer_range = None
    recall_total = None
    topk_total = None
    layer_range_total = None

    indices = all_indices
    for i in indices:
        gt = data[i]["conversations"][1]["value"]
        pred = data[i]["result"]["response"]

        log = data[i]["result"]["log"]
        if isinstance(log, dict):
            topk_log = log["topk_list"]
            recall_log = log["recall_list"]
            layer_range = log.get("layer_range", None)
        elif isinstance(log, list):
            recall_log = log
            topk_log = None

        if recall_log is not None and isinstance(recall_log, list):
            if recall_total is None:
                recall_total = defaultdict(int)
                recall_count = defaultdict(int)

        if isinstance(recall_log[0], (tuple, list)):
            for layer_idx, recall in recall_log:
                recall_total[layer_idx] += recall
                recall_count[layer_idx] += 1
        else:
            for layer_idx, recall in enumerate(recall_log):
                recall_total[layer_idx] += recall
                recall_count[layer_idx] += 1

        if topk_log is not None:
            if topk_total is None:
                topk_total = np.zeros(num_images)
            for j, topk in enumerate(topk_log):
                topk_total[topk] += 1

        if layer_range is not None:
            layer_start, layer_end = layer_range
            if layer_range_total is None:
                layer_range_total  = np.zeros(2)
            layer_range_total += [layer_start, layer_end]

        if False:
            pos_idx = data[i]["result"]["image_paths"].index(
                data[i]["pos_image"][0]
            )
            bucket_idx = pos_idx // interval
            if "yes" in nltk.word_tokenize(
                pred.lower()
            ) or "no" in nltk.word_tokenize(pred.lower()):
                compliance += 1
                bucket_compliance[bucket_idx] += 1
            if gt in nltk.word_tokenize(pred.lower()):
                correct += 1
                bucket_correct[bucket_idx] += 1
            total += 1
            bucket_total[bucket_idx] += 1
        else:
            if "yes" in nltk.word_tokenize(
                pred.lower()
            ) or "no" in nltk.word_tokenize(pred.lower()):
                compliance += 1
            if gt in nltk.word_tokenize(pred.lower()):
                correct += 1
            total += 1

    acc_avg = correct / total
    comp_avg = compliance / total
    acc_avgs.append(acc_avg)
    comp_avgs.append(comp_avg)

    report_recall(recall_total, recall_count)

    if layer_range_total is not None:
        layer_range_avg = layer_range_total / total
        print(f"Layer Range: {layer_range_avg}")

    acc_avg = np.mean(acc_avgs)
    acc_std = np.std(acc_avgs)
    comp_avg = np.mean(comp_avgs)
    comp_std = np.std(comp_avgs)
    logging.info(
        report_number(
            (bucket_correct, bucket_compliance),
            bucket_total,
            (acc_avg, acc_std),
            (comp_avg, comp_std),
            needle_mode,
        )
    )


def run_detailed_eval(dirname, needle_mode):
    all_files = [f for f in os.listdir(dirname) if f.endswith(".json")]
    data = [json.load(open(os.path.join(dirname, f), "r")) for f in all_files]
    num_responses = len(data[0]["response"])
    assert needle_mode == "single_needle"

    corrects = []
    corrects_avgs = []

    compliances = []
    compliance_avgs = []
    totals = []
    N = len(data)
    all_indices = list(range(N))

    # Bootstraping Evaluation
    for _ in range(100):
        correct = [0] * num_responses
        compliance = [0] * num_responses
        total = [0] * num_responses

        indices = np.random.choice(all_indices, N, replace=True)
        for i in indices:
            gt = data[i]["conversations"][1]["value"]
            preds = data[i]["response"]
            for j, pred in enumerate(preds):
                if len(pred) == 0:
                    total[j] += 1
                    continue
                if "yes" in nltk.word_tokenize(
                    pred.lower()
                ) or "no" in nltk.word_tokenize(pred.lower()):
                    compliance[j] += 1
                if gt in nltk.word_tokenize(pred.lower()):
                    correct[j] += 1
                total[j] += 1

        avg = np.sum(correct) / np.sum(total)
        corrects_avgs.append(avg)
        corrects.append(correct)

        compliance_avg = np.sum(compliance) / np.sum(total)
        compliance_avgs.append(compliance_avg)
        compliances.append(compliance)
        totals.append(total)
    acc_avg = np.mean(corrects_avgs)
    acc_std = np.std(corrects_avgs)
    corrects = np.array(corrects)

    comp_avg = np.mean(compliance_avgs)
    comp_std = np.std(compliance_avgs)
    compliances = np.array(compliances)
    totals = np.array(totals)
    bucket_correct = np.sum(corrects, axis=0)
    bucket_total = np.sum(totals, axis=0)

    bucket_compliance = np.sum(compliances, axis=0)
    logging.info(
        report_number(
            (bucket_correct, bucket_compliance),
            bucket_total,
            (acc_avg, acc_std),
            (comp_avg, comp_std),
            needle_mode,
        )
    )


def summarize_multi_topk(topk_values, image_counts_list, topk_output_dirs_per_img, save_dir):
    """Compute and plot recall/accuracy vs topk after all evaluations finish.

    Args:
        topk_values: List of topk values, e.g. [1, 16, 0.5].
        image_counts_list: List of image counts evaluated, e.g. [2, 50, 100].
        topk_output_dirs_per_img: dict mapping img_count -> {topk -> result_dir}.
        save_dir: Directory to save plots and summary CSV.
    """
    os.makedirs(save_dir, exist_ok=True)
    records = []  # (img_count, topk_label, resolved_topk, accuracy, best_recall, overall_recall)

    for img in image_counts_list:
        dirs = topk_output_dirs_per_img.get(img, {})
        for tk in topk_values:
            result_dir = dirs.get(tk)
            if result_dir is None or not os.path.isdir(result_dir):
                continue

            all_files = sorted([f for f in os.listdir(result_dir) if f.endswith(".json")])
            if not all_files:
                continue

            data = [json.load(open(os.path.join(result_dir, f))) for f in all_files]
            total = len(data)
            correct = 0
            recall_per_layer = defaultdict(lambda: [0, 0])  # layer_idx -> [hits, count]

            for entry in data:
                gt = entry["conversations"][1]["value"]
                pred = entry["result"]["response"]
                if gt in nltk.word_tokenize(pred.lower()):
                    correct += 1

                log = entry["result"].get("log")
                if isinstance(log, dict):
                    recall_log = log.get("recall_list")
                elif isinstance(log, list):
                    recall_log = log
                else:
                    recall_log = None

                if isinstance(recall_log, list):
                    for layer_idx, hit in recall_log:
                        recall_per_layer[layer_idx][0] += hit
                        recall_per_layer[layer_idx][1] += 1

            accuracy = correct / total if total > 0 else 0.0

            if recall_per_layer:
                layer_recalls = {
                    l: recall_per_layer[l][0] / recall_per_layer[l][1]
                    for l in recall_per_layer
                }
                best_layer = max(layer_recalls, key=layer_recalls.get)
                best_recall = layer_recalls[best_layer]
                overall_recall = np.mean(list(layer_recalls.values()))
            else:
                best_recall = None
                overall_recall = None

            records.append({
                "image_count": img,
                "topk": tk,
                "accuracy": accuracy,
                "best_recall": best_recall,
                "overall_recall": overall_recall,
                "n_samples": total,
            })

    if not records:
        print("[summarize_multi_topk] No results found.")
        return

    df = pd.DataFrame(records)

    # Print summary table
    print("\n" + "=" * 80)
    print("MULTI-TOPK SUMMARY")
    print("=" * 80)
    for img in image_counts_list:
        sub = df[df["image_count"] == img]
        if sub.empty:
            continue
        print(f"\n  {img} images:")
        print(f"  {'topk':>10s}  {'overall_recall':>14s}  {'best_recall':>12s}  {'accuracy':>10s}")
        print(f"  {'-'*10}  {'-'*14}  {'-'*12}  {'-'*10}")
        for _, row in sub.iterrows():
            acc_str = f"{row['accuracy']:.2%}"
            br_str = f"{row['best_recall']:.2%}" if row['best_recall'] is not None else "N/A"
            or_str = f"{row['overall_recall']:.2%}" if row['overall_recall'] is not None else "N/A"
            print(f"  {str(row['topk']):>10s}  {or_str:>14s}  {br_str:>12s}  {acc_str:>10s}")
    print("=" * 80 + "\n")

    # Save CSV
    csv_path = os.path.join(save_dir, "multi_topk_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"Summary CSV saved to {csv_path}")

    # --- Plot: Accuracy & Recall vs topk, one line per image_count ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    def resolve_k(tk, img):
        """Resolve fractional topk (e.g. 0.5) to actual integer K for given image count."""
        if isinstance(tk, float) and tk < 1:
            return max(1, int(img * tk))
        return int(tk)

    # Collect all resolved K values across (image_count, topk) pairs to build x-axis
    all_resolved = sorted(set(
        resolve_k(tk, img)
        for img in image_counts_list
        for tk in df[df["image_count"] == img]["topk"].unique() if type(tk) != str
    ))
    x_positions = list(range(len(all_resolved)))
    k_to_x = {k: i for i, k in enumerate(all_resolved)}
    tick_labels = [str(k) for k in all_resolved]

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for img_idx, img in enumerate(image_counts_list):
        sub = df[df["image_count"] == img].copy()
        sub["_sort_key"] = sub["topk"].apply(lambda x: -1 if isinstance(x, str) else x)
        sub = sub.sort_values("_sort_key").drop(columns=["_sort_key"])
        if sub.empty:
            continue
        c = colors[img_idx % len(colors)]
        # Filter out string topk (e.g. "GT") for plotting
        sub = sub[sub["topk"].apply(lambda x: not isinstance(x, str))]
        if sub.empty:
            continue
        # Resolve each topk to its actual K for this image count
        resolved_ks = [resolve_k(tk, img) for tk in sub["topk"]]
        # Sort by resolved K so the line follows the x-axis order
        order = sorted(range(len(resolved_ks)), key=lambda i: resolved_ks[i])
        resolved_ks = [resolved_ks[i] for i in order]
        xs = [k_to_x[k] for k in resolved_ks]

        acc_vals = (sub["accuracy"].values * 100)[order]
        axes[0].plot(xs, acc_vals, marker='o', label=f"{img} images", linewidth=2, markersize=6, color=c)
        for x, v in zip(xs, acc_vals):
            axes[0].annotate(f"{v:.1f}", (x, v), textcoords="offset points",
                             xytext=(0, 8), ha='center', fontsize=7)
        if sub["best_recall"].notna().any():
            br_vals = (sub["best_recall"].values * 100)[order]
            axes[1].plot(xs, br_vals, marker='s', label=f"{img} imgs (best layer)",
                         linewidth=2, markersize=6, color=c)
            for x, v in zip(xs, br_vals):
                axes[1].annotate(f"{v:.1f}", (x, v), textcoords="offset points",
                                 xytext=(0, 8), ha='center', fontsize=7)
        if sub["overall_recall"].notna().any():
            or_vals = (sub["overall_recall"].values * 100)[order]
            axes[1].plot(xs, or_vals, marker='^', linestyle='--', label=f"{img} imgs (avg layer)",
                         linewidth=1.5, alpha=0.7, markersize=5, color=c)
            for x, v in zip(xs, or_vals):
                axes[1].annotate(f"{v:.1f}", (x, v), textcoords="offset points",
                                 xytext=(0, -12), ha='center', fontsize=7)

    for ax in axes:
        ax.set_xticks(x_positions)
        ax.set_xticklabels(tick_labels)
        ax.set_xlabel("Top-K")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Accuracy vs Top-N")
    axes[1].set_ylabel("Recall (%)")
    axes[1].set_title("Retrieval Recall vs Top-N")

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "multi_topk_summary.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {plot_path}")
