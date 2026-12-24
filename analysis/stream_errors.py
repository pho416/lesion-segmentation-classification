"""Where each stream of a network fails: validation errors against what the lesion looks like.

    python -m analysis.stream_errors <BUSI|BRISC|HAM10000> [--runs references/dynunet_seg references/dynunet_clf ...]

Validation images only (val_predictions.csv, written by train_compared.py), joined with the descriptions of
analysis/data_bias.py. Lesions are cut into thirds by size, by edge strength and by solidity; per third, the Dice of
the segmentation stream and the accuracy of the classification stream, averaged over the seeds, with a 95% bootstrap
over the duplicate or patient groups. The validation set also chose the epoch, so the levels are a little optimistic;
the comparison between thirds is what matters.
Writes results/stream_errors/<dataset>.json.
"""
import argparse
import os

import numpy as np
import pandas as pd

from analysis.data_bias import table
from analysis.measure_transfer import Bootstrap
from btinet.common import DATASETS, ROOT, save_json

FACTORS = {"area": ("small", "medium", "large"), "edge": ("blurred", "medium", "sharp"),
           "solidity": ("lobed", "medium", "smooth")}
TASKS = {"dynunet_seg": ("dice",), "dynunet_clf": ("correct",)}


def load(folder):
    """Per-image Dice, correctness and predicted mask area, averaged over the seeds."""
    seeds = [os.path.join(folder, s, "val_predictions.csv") for s in sorted(os.listdir(folder))] if os.path.isdir(folder) else []
    runs = [pd.read_csv(p, dtype={"file": str, "group": str}).set_index("file").sort_index() for p in seeds if os.path.isfile(p)]
    if not runs:
        return None, 0
    if any(not r.index.equals(runs[0].index) for r in runs):
        raise SystemExit(folder + ": the seeds were not validated on the same images")
    out = runs[0][["true", "group"]].copy()
    for c in ("dice", "correct"):
        out[c] = np.mean([r[c].to_numpy(float) for r in runs], 0)
    out["drawn"] = np.mean([(r["mask_area"] > 0).to_numpy(float) for r in runs], 0)
    return out, len(runs)


def errors(pred, looks, metrics, empty):
    t = pred.join(looks[list(FACTORS)], how="left")
    boot = Bootstrap(t["group"].to_numpy())
    pick = lambda col, mask: {**boot(np.where(mask, t[col], np.nan)), "images": int(mask.sum())}
    out = {}
    for m in metrics:
        r = {"per class": {c: pick(m, (t["true"] == c).to_numpy()) for c in sorted(t["true"].unique())
                           if m != "dice" or c != empty}}
        for f, names in FACTORS.items():
            has = t[f].notna() & (t["area"] > 0)
            third = pd.qcut(t.loc[has, f].rank(method="first"), 3, labels=names).reindex(t.index)
            r[f] = {n: pick(m, (third == n).to_numpy()) for n in names}
        out[m] = r
    if "dice" in metrics and empty is not None and (t["true"] == empty).any():
        out["mask drawn on healthy images"] = pick("drawn", (t["true"] == empty).to_numpy())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=list(DATASETS))
    p.add_argument("--runs", nargs="+", default=["references/dynunet_seg", "references/dynunet_clf", "multitask/dynunet"])
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    a = p.parse_args()
    looks, out = table(a.dataset, ("val",)).set_index("file"), {}
    for run in a.runs:
        group, method = run.split("/")
        pred, seeds = load(os.path.join(a.results, group, a.dataset, method))
        if pred is None:
            print("\n%s: no finished run" % run)
            continue
        r = out[run] = errors(pred, looks, TASKS.get(method, ("dice", "correct")), DATASETS[a.dataset]["empty"])
        print("\n%s (%d seeds, %d validation images)" % (run, seeds, len(pred)))
        for m, v in r.items():
            if m == "mask drawn on healthy images":
                print("  %s: %.1f%% [%.1f, %.1f], %d images" % (m, v["value"], v["low"], v["high"], v["images"]))
                continue
            print("  " + {"dice": "Dice", "correct": "Accuracy"}[m])
            for f, cells in v.items():
                print("    %-10s" % f + " | ".join("%s %.1f [%.1f, %.1f] n=%d" % (n, c["value"], c["low"], c["high"], c["images"])
                                                  for n, c in cells.items()))
    if out:
        save_json(out, os.path.join(a.results, "stream_errors", a.dataset + ".json"))


if __name__ == "__main__":
    main()
