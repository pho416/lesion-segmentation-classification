"""Negative transfer and mask-label contradictions of a multi-task method, from the per-image test predictions.

    python -m analysis.measure_transfer <BUSI|BRISC|HAM10000> [--mtl dynunet --seg dynunet_seg --clf dynunet_clf]

Negative transfer: the multi-task run minus the single-task run of the same seed, image by image. The two single-task
networks should share the architecture of the multi-task one.
Contradiction: the predicted class is the empty-mask class but the mask is not empty ("normal + mask"), or the predicted
class is a lesion but the mask is empty ("lesion + no mask"). The pair of single-task networks is the reference: two
networks that never saw each other's task.
Intervals: 95% bootstrap over the duplicate or patient groups of the test set, after averaging over the seeds; they
do not include the variation between seeds, printed separately.
Writes results/transfer/<dataset>/<mtl>.json.
"""
import argparse
import os

import numpy as np
import pandas as pd

from btinet.common import DATASETS, ROOT, save_json

RESAMPLES = 5000


def load_runs(folder, split="test"):
    """{seed: per-image predictions} of the finished runs."""
    runs = {}
    for s in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
        p = os.path.join(folder, s, split + "_predictions.csv")
        if s.startswith("seed") and os.path.isfile(p):
            df = pd.read_csv(p, dtype={"file": str, "group": str})
            if "mask_area" not in df:
                raise SystemExit(p + " has no mask_area column (written before it was added): test this run again")
            runs[int(s[4:])] = df.sort_values("file").reset_index(drop=True)
    return runs


class Bootstrap:
    """Mean over images, or mean of the class means, with whole groups resampled."""

    def __init__(self, groups, seed=0):
        g = np.unique(groups, return_inverse=True)[1]
        k = g.max() + 1
        self.w = np.random.RandomState(seed).multinomial(k, np.full(k, 1 / k), RESAMPLES)[:, g].astype(float)

    def __call__(self, v, strata=None):
        """v: one value per image, NaN where the metric does not apply."""
        ok = np.isfinite(v)
        strata = np.zeros(len(v), int) if strata is None else strata
        parts = [ok & (strata == c) for c in np.unique(strata[ok])]
        point = np.mean([v[i].mean() for i in parts])
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = np.mean([self.w[:, i] @ v[i] / self.w[:, i].sum(1) for i in parts], 0)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        return {"value": 100 * point, "low": 100 * lo, "high": 100 * hi}


def contradictions(cls, area, empty, min_area):
    """Per-image flags from the predicted classes and the predicted mask areas (fraction of the image)."""
    normal, mask = cls == empty, area > min_area
    return {"contradiction": (normal == mask).astype(float), "normal + mask": (normal & mask).astype(float),
            "lesion + no mask": (~normal & ~mask).astype(float)}


def verdict(d):
    return "negative transfer" if d["high"] < 0 else "positive transfer" if d["low"] > 0 else "inconclusive"


def measure(mtl, seg, clf, empty, min_areas=(0.0, 0.001)):
    """mtl, seg, clf: {seed: per-image predictions}."""
    seeds = sorted(set(mtl) & set(seg) & set(clf))
    if not seeds:
        raise SystemExit("no seed with all three runs: multi-task %s, segmentation %s, classification %s"
                         % (sorted(mtl), sorted(seg), sorted(clf)))
    ref = mtl[seeds[0]]
    for runs in (mtl, seg, clf):
        for s in seeds:
            if not (runs[s]["file"].equals(ref["file"]) and runs[s]["true"].equals(ref["true"])):
                raise SystemExit("the runs were not tested on the same images")
    true, boot = ref["true"].to_numpy(), Bootstrap(ref["group"].to_numpy())
    avg = lambda f: np.mean([f(s) for s in seeds], 0)
    out = {"seeds": seeds, "images": len(ref), "transfer": {}, "contradictions": {}}

    for name, single, col, strata in (("Dice", seg, "dice", None), ("IoU", seg, "iou", None),
                                      ("Acc", clf, "correct", None), ("Bal. Acc", clf, "correct", true)):
        diff = {s: (mtl[s][col] - single[s][col]).to_numpy(float) for s in seeds}
        d = boot(avg(diff.get), strata)
        out["transfer"][name] = {
            "single-task": boot(avg(lambda s: single[s][col].to_numpy(float)), strata)["value"],
            "multi-task": boot(avg(lambda s: mtl[s][col].to_numpy(float)), strata)["value"], "difference": d,
            "per seed": {s: boot(diff[s], strata)["value"] for s in seeds}, "verdict": verdict(d)}

    if empty is None:
        return out
    healthy = true == empty
    for a in min_areas:
        m = {s: contradictions(mtl[s]["pred"].to_numpy(), mtl[s]["mask_area"].to_numpy(), empty, a) for s in seeds}
        p = {s: contradictions(clf[s]["pred"].to_numpy(), seg[s]["mask_area"].to_numpy(), empty, a) for s in seeds}
        r = {}
        for k in m[seeds[0]]:
            vm, vp = avg(lambda s: m[s][k]), avg(lambda s: p[s][k])
            r[k] = {"multi-task": boot(vm), "single-task pair": boot(vp), "difference": boot(vm - vp)}
        r["mask on healthy images"] = {
            n: boot(np.where(healthy, avg(lambda s: (q[s]["mask_area"] > a).to_numpy(float)), np.nan))
            for n, q in (("multi-task", mtl), ("single-task pair", seg))} if healthy.any() else None
        flag = np.concatenate([m[s]["contradiction"] for s in seeds]) > 0
        right = np.concatenate([mtl[s]["correct"].to_numpy(float) for s in seeds])
        r["multi-task Acc"] = {"contradictory": 100 * right[flag].mean() if flag.any() else None,
                               "consistent": 100 * right[~flag].mean() if (~flag).any() else None}
        out["contradictions"]["mask area > %g%%" % (100 * a)] = r
    return out


def gradient_summary(folder, seeds):
    """Cosine of the task gradients over the epochs (columns written by analysis/grad_conflict.py)."""
    rows = []
    for s in seeds:
        p = os.path.join(folder, "seed%d" % s, "history.csv")
        h = pd.read_csv(p) if os.path.isfile(p) else pd.DataFrame()
        if "val grad cos" in h:
            rows.append({"seed": s, "mean cos": h["val grad cos"].mean(), "last cos": h["val grad cos"].iloc[-1],
                         "conflicting batches %": 100 * h["val grad conflict share"].mean(),
                         "norm clf/seg": h["val grad norm clf/seg"].median()})
    return rows


def report(r):
    ci = lambda d: "%6.2f [%6.2f, %6.2f]" % (d["value"], d["low"], d["high"])
    print("Seeds %s, %d test images\n\nTransfer (multi-task minus single-task, points)" % (r["seeds"], r["images"]))
    for k, v in r["transfer"].items():
        print("  %-9s single %6.2f | multi %6.2f | diff %s  %s | per seed %s" % (
            k, v["single-task"], v["multi-task"], ci(v["difference"]), v["verdict"],
            ", ".join("%+.2f" % x for x in v["per seed"].values())))
    for a, c in r["contradictions"].items():
        print("\nContradictions, %% of images (%s)" % a)
        for k, v in c.items():
            if k == "multi-task Acc":
                print("  Acc of the multi-task network: " + ", ".join(
                    "%s %s" % (n, "-" if x is None else "%.1f" % x) for n, x in v.items()))
            elif v is not None:
                print("  %-23s" % k + " | ".join("%s %s" % (n, ci(x)) for n, x in v.items()))
    if r["gradients"]:
        print("\nTask gradients on the shared layers")
        for g in r["gradients"]:
            print("  " + " | ".join("%s %.3g" % x for x in g.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=list(DATASETS))
    p.add_argument("--mtl", default="dynunet")
    p.add_argument("--seg", default="dynunet_seg")
    p.add_argument("--clf", default="dynunet_clf")
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    a = p.parse_args()
    mtl = os.path.join(a.results, "multitask", a.dataset, a.mtl)
    single = [load_runs(os.path.join(a.results, "references", a.dataset, m)) for m in (a.seg, a.clf)]
    r = measure(load_runs(mtl), *single, DATASETS[a.dataset]["empty"])
    r["gradients"] = gradient_summary(mtl, r["seeds"])
    report(r)
    save_json(r, os.path.join(a.results, "transfer", a.dataset, a.mtl + ".json"))


if __name__ == "__main__":
    main()
