"""Recompute retrieval recall from saved Visual Haystack result JSONs.

Reads the per-sample files an eval run already wrote, so it needs no GPU and can
be re-run freely. Prints each recorded layer's recall and their average; which
layers were recorded is what distinguishes the methods, so the average is the
right headline for both:

  * ReKV / V.V baselines score every layer independently with that layer's own
    q/k, so all layers are recorded -> average over all layers.
  * ReToken decides retrieval at its supervised layer(s) and broadcasts that
    selection, so only the supervised layer(s) are recorded -> average over those.

    python vhs_benchmark/score_recall.py <result_dir> [<result_dir> ...]

`result_dir` is any directory containing `<N>_images/` subdirectories (i.e. a
solver's `output_dir`), or an `<N>_images/` directory itself.
"""

import argparse
import glob
import json
import os


def collect(images_dir):
    """Return {layer_idx: [0/1, ...]} plus the sample count."""
    per_layer = {}
    n = 0
    for path in sorted(glob.glob(os.path.join(images_dir, "*.json"))):
        with open(path) as fh:
            d = json.load(fh)
        log = d.get("result", {}).get("log") or {}
        recall_list = log.get("recall_list") if isinstance(log, dict) else log
        if not recall_list:
            continue
        n += 1
        for entry in recall_list:
            layer_idx, hit = entry
            per_layer.setdefault(int(layer_idx), []).append(int(hit))
    return per_layer, n


def report(images_dir, label=None):
    per_layer, n = collect(images_dir)
    if not per_layer:
        print(f"{label or images_dir}: no recall_list found in any sample")
        return None
    layers = sorted(per_layer)
    per_layer_recall = [100.0 * sum(per_layer[l]) / len(per_layer[l]) for l in layers]
    mean_recall = sum(per_layer_recall) / len(per_layer_recall)
    print(f"{label or images_dir}")
    print(f"    samples={n}  layers={len(layers)} (from {layers[0]} to {layers[-1]})")
    print(f"    average recall over {len(layers)} recorded layer(s): {mean_recall:.2f}")
    return {"samples": n, "layers": layers, "per_layer": per_layer_recall,
            "average_recall": mean_recall}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--per-layer", action="store_true",
                    help="also print every layer's recall")
    args = ap.parse_args()

    for d in args.dirs:
        subs = sorted(glob.glob(os.path.join(d, "*_images")))
        targets = subs if subs else [d]
        for t in targets:
            out = report(t, label=os.path.relpath(t))
            if out and args.per_layer:
                for l, r in zip(out["layers"], out["per_layer"]):
                    print(f"      layer {l:3}: {r:6.2f}")


if __name__ == "__main__":
    main()
