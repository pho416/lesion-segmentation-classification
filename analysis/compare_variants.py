"""Does the diagnosis-preserving loss help? The variants of DynU-Net, compared image by image.

    python -m analysis.compare_variants <BUSI|BRISC|HAM10000> [--split val|test]

Reads the per-image predictions of the runs in results/multitask/<dataset>/. Use the validation split (default) while
the method is still being changed and the test split once, at the end. For each variant: Dice and HD95 on the lesion
images, HD95 and recall per class, balanced accuracy, and how often a lesion is drawn on a healthy image. Then the
paired differences, seed by seed, with a 95% bootstrap over the duplicate or patient groups (test images only: the
variation between seeds is printed next to it).
Writes results/diagnosis/<dataset>_<split>.json.
"""
import argparse
import os

import numpy as np

from analysis.measure_transfer import Bootstrap, load_runs
from btinet.common import DATASETS, ROOT, save_json

VARIANTS = {"A": "dynunet", "B": "dynunet_guided", "C": "dynunet_diag", "D": "dynunet_guided_diag",
            "control": "dynunet_guided_control"}
PAIRS = {"D - B": "the loss, on top of mask guidance (the hypothesis)", "D - control": "diagnosis, not just any reader",
         "C - A": "the loss alone", "B - A": "mask guidance alone", "D - A": "everything"}


def values(df, classes, empty):
    """{metric: (value per image or NaN, strata, True if higher is better)}"""
    true = df["true"].to_numpy()
    only = lambda col, mask: np.where(mask, df[col].to_numpy(float), np.nan)
    lesion = true != empty if empty else np.ones(len(df), bool)
    out = {"Dice": (only("dice", lesion), None, True), "HD95": (only("hd95", lesion) / 100, None, False)}
    for c in classes:
        if c != empty:
            out["HD95 " + c] = (only("hd95", true == c) / 100, None, False)
        out["Recall " + c] = (only("correct", true == c), None, True)
    out["Bal. Acc"] = (df["correct"].to_numpy(float), true, True)
    if empty:
        out["mask on healthy images"] = (np.where(lesion, np.nan, (df["mask_area"] > 0).to_numpy(float)), None, False)
    return out


def compare(runs, classes, empty):
    ref = next(iter(next(iter(runs.values())).values()))
    for r in runs.values():
        for df in r.values():
            if not (df["file"].equals(ref["file"]) and df["true"].equals(ref["true"])):
                raise SystemExit("the runs were not evaluated on the same images")
    boot = Bootstrap(ref["group"].to_numpy())
    v = {k: {s: values(df, classes, empty) for s, df in r.items()} for k, r in runs.items()}
    names = {n: up for n, (_, _, up) in values(ref, classes, empty).items()}
    out = {"images": len(ref), "variants": {}, "differences": {}}
    for k, seeds in v.items():
        out["variants"][k] = {"seeds": sorted(seeds), **{
            n: boot(np.mean([q[n][0] for q in seeds.values()], 0), next(iter(seeds.values()))[n][1]) for n in names}}
    for pair in PAIRS:
        a, b = pair.split(" - ")
        common = sorted(set(v.get(a, ())) & set(v.get(b, ())))
        if not common:
            continue
        rows = {}
        for n, up in names.items():
            diff = {s: v[a][s][n][0] - v[b][s][n][0] for s in common}
            strata = v[a][common[0]][n][1]
            d = boot(np.mean(list(diff.values()), 0), strata)
            sign = 1 if up else -1
            d["verdict"] = "better" if min(sign * d["low"], sign * d["high"]) > 0 else \
                "worse" if max(sign * d["low"], sign * d["high"]) < 0 else "unclear"
            d["per seed"] = {s: boot(x, strata)["value"] for s, x in diff.items()}
            rows[n] = d
        out["differences"][pair] = {"seeds": common, "metrics": rows}
    return out


def report(r):
    print("%d images; %% except HD95 in pixels" % r["images"])
    names = [n for n in next(iter(r["variants"].values())) if n != "seeds"]
    print("%-24s" % "" + "".join("%10s" % k for k in r["variants"]))
    for n in names:
        print("%-24s" % n + "".join("%10.2f" % x[n]["value"] for x in r["variants"].values()))
    print("%-24s" % "seeds" + "".join("%10d" % len(x["seeds"]) for x in r["variants"].values()))
    for pair, d in r["differences"].items():
        print("\n%s: %s (%d seeds)" % (pair, PAIRS[pair], len(d["seeds"])))
        for n, x in d["metrics"].items():
            print("  %-24s%+7.2f [%+7.2f, %+7.2f]  %-8s per seed %s" % (
                n, x["value"], x["low"], x["high"], x["verdict"], ", ".join("%+.2f" % q for q in x["per seed"].values())))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=list(DATASETS))
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    a = p.parse_args()
    runs = {k: load_runs(os.path.join(a.results, "multitask", a.dataset, m), a.split) for k, m in VARIANTS.items()}
    runs = {k: r for k, r in runs.items() if r}
    if not runs:
        raise SystemExit("no finished run in " + os.path.join(a.results, "multitask", a.dataset))
    r = compare(runs, DATASETS[a.dataset]["classes"], DATASETS[a.dataset]["empty"])
    report(r)
    save_json(r, os.path.join(a.results, "diagnosis", "%s_%s.json" % (a.dataset, a.split)))


if __name__ == "__main__":
    main()
