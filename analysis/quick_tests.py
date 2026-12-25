"""Two quick tests on low-contrast lesions, five folds of BUSI, seed 42.

    python -m analysis.quick_tests

plain       v0_effb4          the plain U-Net, control of the other three
structure   v0_effb4_struct   the same network, blind to brightness
bright      v0_effb4_bright   the same network, random gamma, contrast and brightness in training
invert      v0_effb4_invert   as bright, and one image in four turned into its negative

Low contrast: lesions with analysis/contrast.py <= 0.8, a group fixed from the images and their true masks before these
runs. Decisions, also fixed before:
  the structure network SEES SOMETHING ELSE if, on low-contrast lesions, the better of (DynU-Net, structure) for each
    image beats the better of (DynU-Net, plain). Any second network finds some lesions the first one missed, so the plain
    network is the measure of what a second training alone gives.
  changing the brightness HELPS if it beats plain on low-contrast lesions and does not lose more than 1 point of the
    Dice over all images. If it helps, a new architecture has to beat it.
"Better of" uses the true mask: it says what a perfect choice between two proposals would give, not what a network gets.
Intervals: 95% bootstrap over the duplicate groups; they do not include the variation between trainings.
Writes results/versions/BUSI_quick.json.
"""
import argparse
import os

import numpy as np

from analysis.compare_fixes import load, outcome
from analysis.contrast import LOW, contrast
from analysis.measure_transfer import Bootstrap
from btinet import protocol
from btinet.common import DATASETS, ROOT, save_json
from btinet.data import N_FOLDS

RUNS = {"DynU-Net": "dynunet", "plain": "v0_effb4", "structure": "v0_effb4_struct", "bright": "v0_effb4_bright",
        "invert": "v0_effb4_invert"}
ALL, LESION, LOWC, CLEAR = "Dice, all images", "Dice, lesion images", "Dice, low contrast", "Dice, clear contrast"
MAX_LOSS = 1


def judge(v, groups, low):
    """v: {run: outcome per image}; low: the low-contrast lesions."""
    boot = Bootstrap(groups)
    for q in v.values():
        d = q[LESION]
        q[LOWC], q[CLEAR] = np.where(low, d, np.nan), np.where(low, np.nan, d)
        q["missed (Dice < 0.1), low contrast"] = np.where(low, (d < 0.1).astype(float), np.nan)
    r = {"variants": {k: {m: boot(x) for m, x in q.items()} for k, q in v.items()}, "differences": {}, "decision": {}}
    diff = lambda name, a, b: r["differences"].setdefault(name, {m: boot(a[m] - b[m]) for m in a})
    if "plain" not in v:
        raise SystemExit("the five folds of v0_effb4 are needed")
    if "structure" in v:
        diff("structure  minus  plain", v["structure"], v["plain"])
        if "DynU-Net" in v:
            best = {}
            for k in ("structure", "plain"):
                best[k] = {m: np.maximum(v["DynU-Net"][m], v[k][m]) for m in (LOWC, CLEAR, LESION)}
                r["variants"]["best of DynU-Net, " + k] = {m: boot(x) for m, x in best[k].items()}
            x = diff("best of (DynU-Net, structure)  minus  best of (DynU-Net, plain)", best["structure"], best["plain"])[LOWC]
            r["decision"]["structure"] = "SEES SOMETHING ELSE" if x["low"] > 0 else \
                "NOTHING NEW: no more than a second plain network" if x["high"] < 5 else "UNCLEAR"
    for k in ("bright", "invert"):
        if k in v:
            x = diff(k + "  minus  plain", v[k], v["plain"])
            r["decision"][k] = "HELPS" if x[LOWC]["low"] > 0 and x[ALL]["value"] > -MAX_LOSS else "NOT SHOWN TO HELP"
    return r


def report(r):
    names = [n for n in r["variants"] if not n.startswith("best")]
    print("%-36s" % "%" + "".join("%12s" % n for n in names))
    for m in r["variants"]["plain"]:
        print("%-36s" % m + "".join("%12.1f" % r["variants"][n][m]["value"] for n in names))
    for n in r["variants"]:
        if n.startswith("best"):
            print("%-36s" % n + "low contrast %.1f, clear contrast %.1f" % tuple(r["variants"][n][m]["value"] for m in (LOWC, CLEAR)))
    for pair, d in r["differences"].items():
        print("\n" + pair)
        for m, x in d.items():
            print("  %-36s%+6.1f [%+5.1f, %+5.1f]" % (m, x["value"], x["low"], x["high"]))
    print()
    for k, s in r["decision"].items():
        print("%s: %s" % (k, s))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    a = p.parse_args()
    empty, d = DATASETS["BUSI"]["empty"], protocol.load("BUSI")
    truth = {f: m > 0 for f, m in zip(d["FILES"], d["M"])}
    v, first = {}, None
    for name, method in RUNS.items():
        folder = os.path.join(a.results, "folds", "BUSI", method)
        n = sum(os.path.isfile(os.path.join(folder, "fold%d" % k, "results.json")) for k in range(N_FOLDS))
        if n < N_FOLDS:
            print("%s: %d of %d folds finished, left out" % (method, n, N_FOLDS))
            continue
        df, z = load(folder, truth, empty)
        first = df if first is None else first
        if list(df["file"]) != list(first["file"]):
            raise SystemExit(method + " was tested on other images")
        v[name] = outcome(df, z > 0, truth, empty)
    if first is None:
        raise SystemExit("no finished runs in " + a.results)
    gray = {f: x.mean(-1) for f, x in zip(d["FILES"], d["X"])}
    low = np.array([truth[f].any() and contrast(gray[f], truth[f]) <= LOW for f in first["file"]])
    print("low-contrast lesions: %d\n" % low.sum())
    r = judge(v, first["group"].to_numpy(), low)
    report(r)
    save_json(r, os.path.join(a.results, "versions", "BUSI_quick.json"))


if __name__ == "__main__":
    main()
