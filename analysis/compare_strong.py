"""Is the strong recipe (methods/strong_recipe.py) worth being the base of the next experiments? Five folds of BUSI.

    python -m analysis.compare_strong

Runs of seed 42 are in results/folds, those of seed S in results/folds_seedS. The strong and the plain U-Net are compared
on the seeds that both have: each image counts with its mean over the seeds.

Decision, fixed before the runs. The recipe is ADOPTED if
  the Dice over all images is higher than for the plain U-Net (95% interval above 0) and higher in every seed,
  and neither the lesions left without a mask (+1 point at most) nor the accuracy (-1 point at most) pays for it.
One seed gives a provisional answer only. The hard gate (mask emptied when the class is "healthy", no training) is shown
for both networks, and the DynU-Net runs of seed 42 for reference.
Intervals: 95% bootstrap over the duplicate groups. Writes results/versions/BUSI_strong.json.
"""
import argparse
import glob
import os

import numpy as np

from analysis.compare_fixes import load, outcome
from analysis.contrast import LOW, contrast
from analysis.measure_transfer import Bootstrap
from btinet import protocol
from btinet.common import DATASETS, ROOT, save_json
from btinet.data import N_FOLDS

PLAIN, STRONG = "v0_effb4", "v0_effb4_strong"
REFERENCES = ("dynunet", "dynunet_dice", "dynunet_gate")
ALL, EMPTY, ACC, LOWC = "Dice, all images", "lesion without mask", "accuracy", "Dice, low contrast"
MIN_SEEDS = 3


def folder(results, seed, method):
    return os.path.join(results, "folds" if seed == 42 else "folds_seed%d" % seed, "BUSI", method)


def complete(path):
    return all(os.path.isfile(os.path.join(path, "fold%d" % k, "results.json")) for k in range(N_FOLDS))


def judge(runs, groups):
    """runs: {name: [outcome per image of each seed]}"""
    boot, metrics = Bootstrap(groups), list(runs["plain"][0])
    mean = {n: {m: np.mean([q[m] for q in v], 0) for m in metrics} for n, v in runs.items()}
    r = {"seeds": len(runs["plain"]), "variants": {n: {m: boot(x) for m, x in q.items()} for n, q in mean.items()},
         "differences": {}, "per seed": [100 * float(np.nanmean(s[ALL]) - np.nanmean(p[ALL]))
                                         for s, p in zip(runs["strong"], runs["plain"])]}
    for a, b in (("strong", "plain"), ("strong", "plain + hard gate"), ("strong + hard gate", "plain + hard gate")):
        r["differences"]["%s  minus  %s" % (a, b)] = {m: boot(mean[a][m] - mean[b][m]) for m in metrics}
    d, why = r["differences"]["strong  minus  plain"], []
    if d[ALL]["low"] <= 0 or min(r["per seed"]) <= 0:
        why.append("no clear gain over all images")
    if d[EMPTY]["value"] > 1:
        why.append("more lesions left without a mask")
    if d[ACC]["value"] < -1:
        why.append("lower accuracy")
    r["decision"] = ("NOT ADOPTED: " + ", ".join(why) if why else "ADOPTED") + \
        ("" if r["seeds"] >= MIN_SEEDS else " (provisional: %d of %d seeds)" % (r["seeds"], MIN_SEEDS))
    return r


def report(r):
    names = list(r["variants"])
    print("%d seed(s)\n%-30s" % (r["seeds"], "%") + "".join("%20s" % n for n in names))
    for m in r["variants"]["plain"]:
        print("%-30s" % m + "".join("%20.1f" % r["variants"][n][m]["value"] for n in names))
    for pair, d in r["differences"].items():
        print("\n" + pair)
        for m, x in d.items():
            print("  %-30s%+6.1f [%+5.1f, %+5.1f]" % (m, x["value"], x["low"], x["high"]))
    print("\nstrong minus plain, all images, seed by seed: " + ", ".join("%+.1f" % x for x in r["per seed"]))
    print(r["decision"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    res = p.parse_args().results
    empty, d = DATASETS["BUSI"]["empty"], protocol.load("BUSI")
    truth, gray = ({f: g(v) for f, v in zip(d["FILES"], d[k])} for k, g in (("M", lambda m: m > 0), ("X", lambda x: x.mean(-1))))
    low = {f: t.any() and contrast(gray[f], t) <= LOW for f, t in truth.items()}
    seeds = [42] + sorted(int(p[-2:]) for p in glob.glob(os.path.join(res, "folds_seed[0-9][0-9]")))
    seeds = [s for s in seeds if all(complete(folder(res, s, m)) for m in (PLAIN, STRONG))]
    if not seeds:
        raise SystemExit("no seed has the five folds of both %s and %s" % (PLAIN, STRONG))
    runs, first = {}, None

    def add(name, path):
        nonlocal first
        df, z = load(path, truth, empty)
        first = df if first is None else first
        if list(df["file"]) != list(first["file"]):
            raise SystemExit(path + " was tested on other images")
        gate = (df["pred"] != empty).to_numpy()[:, None, None]
        for n, mask in ((name, z > 0), (name + " + hard gate", (z > 0) & gate)):
            q = outcome(df, mask, truth, empty)
            q[LOWC] = np.where([low[f] for f in df["file"]], q["Dice, lesion images"], np.nan)
            runs.setdefault(n, []).append(q)

    for s in seeds:
        add("plain", folder(res, s, PLAIN))
        add("strong", folder(res, s, STRONG))
    for m in REFERENCES:
        if complete(folder(res, 42, m)):
            add(m, folder(res, 42, m))
            if m != "dynunet":
                del runs[m + " + hard gate"]
    print("seeds:", *seeds)
    r = judge(runs, first["group"].to_numpy())
    report(r)
    save_json(r, os.path.join(res, "versions", "BUSI_strong.json"))


if __name__ == "__main__":
    main()
