"""Does the encoder matter? The plain U-Net (v0) with four pretrained encoders, on the three data sets.

    python -m analysis.compare_encoders

effb4          EfficientNet-B4, ImageNet labels: the encoder of DynU-Net
resnet50       ResNet-50, ImageNet labels
convnext       ConvNeXt-Tiny, ImageNet labels
convnext_dino  the same ConvNeXt-Tiny pretrained by DINOv3, without labels: against convnext, only the pretraining differs
Decoder, loss, augmentation and schedule are the same. BUSI: five folds; BRISC and HAM10000: usual partition; seed 42.

Fixed before the runs. The encoder MATTERS on a data set if one of the three comparisons differs by MIN_GAIN points or
more, with a 95% interval without 0, in the Dice over all images or in the balanced accuracy. The encoder for the next
experiments is the one with the best VALIDATION score averaged over the three data sets; the test images do not choose.
"Dice, all images": a healthy image scores 1 with an empty mask and 0 otherwise; HAM10000 has no healthy images.
Intervals: 95% bootstrap over the groups (duplicates, lesions). They do not include the variation between trainings, so
on BRISC and HAM10000, with one training each, a verdict is provisional. Writes results/versions/encoders.json.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from analysis.branch_agreement import load_folds
from analysis.contrast import LOW, contrast
from analysis.measure_transfer import Bootstrap
from btinet import protocol
from btinet.common import DATASETS, ROOT, save_json
from btinet.data import N_FOLDS

ENCODERS = ("effb4", "resnet50", "convnext", "convnext_dino")
PAIRS = (("resnet50", "effb4"), ("convnext", "effb4"), ("convnext_dino", "convnext"))
ALL, BAL = "Dice, all images", "balanced accuracy"
MIN_GAIN = 2.0


def read(results, ds, encoder):
    """The test images sorted by file and the results.json of each training, or None if a training is missing."""
    method = "v0_" + encoder
    if ds == "BUSI":
        folder = os.path.join(results, "folds", ds, method)
        runs = [os.path.join(folder, "fold%d" % k) for k in range(N_FOLDS)]
    else:
        runs = [os.path.join(results, "encoders", ds, method, "seed42")]
    done = [os.path.isfile(os.path.join(r, "results.json")) for r in runs]
    if not all(done):
        if any(done):
            print("%s %s: %d of %d folds finished, left out" % (ds, encoder, sum(done), len(runs)))
        return None
    df = load_folds(folder) if ds == "BUSI" else \
        pd.read_csv(os.path.join(runs[0], "test_predictions.csv"), dtype={"file": str, "group": str})
    return df.sort_values("file").reset_index(drop=True), [json.load(open(os.path.join(r, "results.json"))) for r in runs]


def outcome(df, ds, low):
    """{metric: value per image, NaN where it does not apply}; balanced accuracy is averaged over the classes later."""
    healthy = (df["true"] == DATASETS[ds]["empty"]).to_numpy()
    dice, none = df["dice"].to_numpy(float), df["mask_area"].to_numpy() == 0
    q = {ALL: np.where(healthy, none, dice).astype(float), "Dice, lesion images": np.where(healthy, np.nan, dice)}
    if "true_area" in df:
        area = df["true_area"].to_numpy()
        q["Dice, smallest quarter"] = np.where(~healthy & (area <= np.quantile(area[~healthy], 0.25)), dice, np.nan)
    if low is not None:
        q["Dice, low contrast"] = np.where(df["file"].isin(low), dice, np.nan)
    if healthy.any():
        q["false mask, healthy images"] = np.where(healthy, ~none, np.nan).astype(float)
    q["lesion without mask"] = np.where(healthy, np.nan, none).astype(float)
    q[BAL] = df["correct"].to_numpy(float)
    return q


def compare(tables, ds, low):
    """tables: {encoder: (test images, results of the trainings)}"""
    first = next(iter(tables.values()))[0]
    for k, (df, _) in tables.items():
        if list(df["file"]) != list(first["file"]):
            raise SystemExit("%s: %s was tested on other images" % (ds, k))
    boot, cls = Bootstrap(first["group"].to_numpy()), first["true"].to_numpy()
    value = lambda m, x: boot(x, cls if m == BAL else None)
    v = {k: outcome(df, ds, low) for k, (df, _) in tables.items()}
    shared = [m for m in next(iter(v.values())) if all(m in q for q in v.values())]
    r = {"images": len(first), "validation score": {k: float(np.mean([x["best_val_score"] for x in res])) for k, (_, res) in tables.items()},
         "params_M": {k: res[0]["complexity"]["params_M"] for k, (_, res) in tables.items()},
         "encoders": {k: {m: value(m, q[m]) for m in shared} for k, q in v.items()},
         "differences": {"%s  minus  %s" % (a, b): {m: value(m, v[a][m] - v[b][m]) for m in shared}
                         for a, b in PAIRS if a in v and b in v}}
    found = ["%s (%s, %+.1f)" % (p, m, d[m]["value"]) for p, d in r["differences"].items() for m in (ALL, BAL)
             if d[m]["low"] * d[m]["high"] > 0 and abs(d[m]["value"]) >= MIN_GAIN]
    missing = [k for k in ENCODERS if k not in v]
    r["decision"] = "THE ENCODER MATTERS: " + "; ".join(found) if found else \
        "undecided, still to train: " + ", ".join(missing) if missing else "NO CLEAR EFFECT OF THE ENCODER"
    return r


def choose(r):
    """The encoder with the best validation score, averaged over the data sets; None until all runs are there."""
    if set(r) != set(DATASETS) or any(set(x["validation score"]) != set(ENCODERS) for x in r.values()):
        return None
    mean = {k: float(np.mean([x["validation score"][k] for x in r.values()])) for k in ENCODERS}
    return {"mean validation score": mean, "chosen": max(mean, key=mean.get)}


def report(ds, r):
    names = list(r["encoders"])
    line = lambda name, vals, f: print("%-30s" % name + "".join(f % x for x in vals))
    print("\n=== %s, %d test images" % (ds, r["images"]))
    line("%", names, "%15s")
    for m in r["encoders"][names[0]]:
        line(m, [r["encoders"][n][m]["value"] for n in names], "%15.1f")
    line("parameters (M)", [r["params_M"][n] for n in names], "%15.1f")
    line("validation score", [r["validation score"][n] for n in names], "%15.4f")
    for pair, d in r["differences"].items():
        print("\n" + pair)
        for m, x in d.items():
            print("  %-30s%+6.1f [%+5.1f, %+5.1f]" % (m, x["value"], x["low"], x["high"]))
    for n, d in r.get("darkness", {}).items():
        print("reliance on darkness, %-14s" % n + " | ".join("%s: %+.1f [%+.1f, %+.1f]" % (k, x["value"], x["low"], x["high"]) for k, x in d.items()))
    print("\n%s: %s" % (ds, r["decision"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    res, out = p.parse_args().results, {}
    for ds in DATASETS:
        tables = {k: t for k in ENCODERS if (t := read(res, ds, k)) is not None}
        if not tables:
            continue
        low = None
        if ds == "BUSI":
            d = protocol.load(ds)
            low = [f for f, x, m in zip(d["FILES"], d["X"], d["M"] > 0) if m.any() and contrast(x.mean(-1), m) <= LOW]
        out[ds] = compare(tables, ds, low)
        if ds == "BUSI":
            for k in tables:
                path = os.path.join(res, "agreement", "BUSI_darkness_v0_%s.json" % k)
                if os.path.isfile(path):
                    with open(path) as f:
                        out[ds].setdefault("darkness", {})[k] = {n.split(",")[0]: next(iter(x["difference"].values()))
                                                                 for n, x in json.load(f).items() if isinstance(x, dict)}
        report(ds, out[ds])
    if not out:
        raise SystemExit("no finished encoder in " + res)
    choice = choose(out)
    print("\nencoder for the next experiments: " + ("%s (mean validation score: %s)" % (
        choice["chosen"], ", ".join("%s %.4f" % kv for kv in choice["mean validation score"].items())) if choice else
        "open until all %d encoders are trained on all data sets" % len(ENCODERS)))
    save_json({**out, "choice": choice}, os.path.join(res, "versions", "encoders.json"))


if __name__ == "__main__":
    main()
