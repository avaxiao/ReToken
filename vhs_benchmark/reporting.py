"""Scoring and console reporting for Visual Haystacks.

Both numbers a run reports live here: accuracy (did it answer correctly) and
retrieval recall (did it look at the needle). They print automatically at the end
of every run.
"""
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')

import numpy as np




def report_number(bucket_result, bucket_total, acc_stat, comp_stat, mode):
    table_str = "Result\n"
    if mode == "single_needle":
        # Header
        table_str += f"{mode} -- Needle Position Analysis\n"
        table_str += "Needle Position | Bucket Stat. (Accuracy / Compliance) | Bucket Total | Average Acc / Comp \n"
        table_str += "-" * 100 + "\n"  # Adjusted length for the new column

        # Rows
        N = len(bucket_total)
        bucket_correct = bucket_result[0]
        bucket_compliance = bucket_result[1]
        for i in range(N):
            acc = bucket_correct[i] / bucket_total[i] if bucket_total[i] > 0 else 0
            comp = bucket_compliance[i] / bucket_total[i] if bucket_total[i] > 0 else 0
            table_str += f"{i:^17} | {bucket_correct[i]:^16}/{bucket_compliance[i]:^17} | {bucket_total[i]:^12} | {acc:^10.2%}/{comp:^10.2%}\n"

        # Summary
        table_str += "-" * 100 + "\n"  # Adjusted length for the new column
    # For both modes, we need to report the average accuracy and standard deviation
    table_str += f"- Accuracy: {acc_stat[0]:.2%} ± {acc_stat[1]:.2%}\n"
    table_str += f"- Compliance: {comp_stat[0]:.2%} ± {comp_stat[1]:.2%}\n"
    return table_str


def report_recall(recall_total, recall_count):
    """Print each recorded layer's retrieval recall, then their average.

    Recall = fraction of samples where the needle's block was among those a layer
    retrieved. Which layers appear here is what distinguishes the methods, so the
    same average is the right headline for both:

      * ReKV / V.V baselines score every layer independently with that layer's
        own q/k, so all layers are recorded and the average is over all of them.
      * ReToken decides retrieval at its supervised layer(s) and broadcasts that
        selection to the rest, so only the supervised layer(s) are recorded and
        the average is over those.
    """
    if recall_total is None:
        return None

    layer_idx_list = sorted(recall_count.keys())
    layer_recall_avg = [recall_total[i] / recall_count[i] for i in layer_idx_list]
    for layer_idx, recall in zip(layer_idx_list, layer_recall_avg):
        print(f"Layer {layer_idx}: {recall:.2%}")

    overall_recall = float(np.mean(layer_recall_avg))
    print(f"Average Recall over {len(layer_idx_list)} recorded layer(s): "
          f"{overall_recall:.2%}")
    return overall_recall
