"""The one-output network of methods/one_output.py, step by step on the five folds of BUSI.

    python -m analysis.compare_versions --frame        choose the frame among the trained v0_* runs
    python -m analysis.compare_versions <frame>        compare v0, v1 and v2 of that frame, and DynU-Net if it was run

The frame is chosen by the mean VALIDATION score only; the test images are not looked at. Main metric of the comparison,
fixed before training: Dice over all images, where a healthy image scores 1 with an empty mask and 0 otherwise.
  v1 is supported if it beats v0 and v0 with its mask emptied when it says "healthy" (hard gate, no training)
  v2 is supported if it beats v1, which differs only in where the verifier looks
  the whole design is supported if v2 also beats v0, both hard gates, and DynU-Net with and without the repairs of
  analysis/compare_fixes.py; without all of those runs there is no verdict on it
Intervals: 95% bootstrap over the duplicate groups; they do not include the variation between trainings.
Writes results/versions/BUSI_frames.json and BUSI_<frame>.json.
"""
import argparse
import json
import os

import numpy as np

from analysis.compare_fixes import load, outcome
from analysis.measure_transfer import Bootstrap
from btinet import protocol
from btinet.common import DATASETS, ROOT, save_json
from btinet.data import N_FOLDS
from methods.multitask import FRAMES, HEALTHY

DS, MAIN = "BUSI", "Dice, all images"
OTHERS = {"DynU-Net": "dynunet", "DynU + dice": "dynunet_dice", "DynU + gate": "dynunet_gate"}
RIVALS = ("v0", "v0 + hard gate", *OTHERS, "DynU + hard gate")


def finished(results, method):
    """results.json of every finished fold."""
    out = []
    for k in range(N_FOLDS):
        p = os.path.join(results, "folds", DS, method, "fold%d" % k, "results.json")
        if os.path.isfile(p):
            with open(p) as f:
                out.append(json.load(f))
    return out


def choose_frame(results):
    table = {}
    for frame in FRAMES:
        r = finished(results, "v0_" + frame)
        if len(r) == N_FOLDS:
            v = [x["best_val_score"] for x in r]
            table[frame] = {"validation score": float(np.mean(v)), "per fold": v, "params_M": r[0]["complexity"]["params_M"]}
        elif r:
            print("v0_%s: %d of %d folds finished, left out" % (frame, len(r), N_FOLDS))
    if not table:
        raise SystemExit("no frame has its %d folds" % N_FOLDS)
    best = max(table, key=lambda k: table[k]["validation score"])
    for k, v in sorted(table.items(), key=lambda kv: -kv[1]["validation score"]):
        d = np.array(table[best]["per fold"]) - np.array(v["per fold"])
        print("%-15s validation %.4f | %5.1f M | best frame ahead in %d of %d folds, by %.4f on average"
              % (k, v["validation score"], v["params_M"], (d > 0).sum(), N_FOLDS, d.mean()))
    print("\nchosen frame: " + best)
    save_json({"chosen": best, "frames": table}, os.path.join(results, "versions", DS + "_frames.json"))


def compare(v, groups):
    boot = Bootstrap(groups)
    r = {"variants": {k: {m: boot(x) for m, x in q.items()} for k, q in v.items()}, "differences": {}}
    pairs = [("v1", "v0"), ("v1", "v0 + hard gate"), ("v0", "DynU-Net"), ("v2", "v1")] + [("v2", b) for b in RIVALS]
    for a, b in pairs:
        if a in v and b in v:
            r["differences"]["%s  minus  %s" % (a, b)] = {m: boot(v[a][m] - v[b][m]) for m in v[a]}
    won = lambda a, b: r["differences"]["%s  minus  %s" % (a, b)][MAIN]["low"] > 0
    word = lambda ok: "SUPPORTED" if ok else "NOT SUPPORTED"
    r["decision"] = {}
    if "v1" in v:
        r["decision"]["one output (v1)"] = word(won("v1", "v0") and won("v1", "v0 + hard gate"))
    if "v1" in v and "v2" in v:
        r["decision"]["looking at the region (v2)"] = word(won("v2", "v1"))
    if "v2" in v:
        missing = [b for b in ("v1", *RIVALS) if b not in v]
        lost = [b for b in RIVALS if b in v and not won("v2", b)]
        r["decision"]["the whole design (v2)"] = "NOT SUPPORTED: does not clearly beat " + ", ".join(lost) if lost else \
            "no verdict yet, missing: " + ", ".join(missing) if missing else word(won("v2", "v1"))
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frame", nargs="?", choices=list(FRAMES))
    p.add_argument("--frame", dest="choose", action="store_true")
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    a = p.parse_args()
    if a.choose:
        return choose_frame(a.results)
    if not a.frame:
        p.error("name a frame, or --frame to choose one")
    empty = DATASETS[DS]["empty"]
    assert DATASETS[DS]["classes"][HEALTHY] == empty
    d = protocol.load(DS)
    truth = {f: m > 0 for f, m in zip(d["FILES"], d["M"])}
    v, files, groups = {}, None, None
    for name, method in list(OTHERS.items()) + [("v%d" % i, "v%d_%s" % (i, a.frame)) for i in range(3)]:
        n = len(finished(a.results, method))
        if n < N_FOLDS:
            print("%s: %d of %d folds finished, left out" % (method, n, N_FOLDS))
            continue
        df, z = load(os.path.join(a.results, "folds", DS, method), truth, empty)
        if files is None:
            files, groups = list(df["file"]), df["group"].to_numpy()
        if list(df["file"]) != files:
            raise SystemExit(method + " was tested on other images")
        v[name] = outcome(df, z > 0, truth, empty)
        if name in ("v1", "v2"):  # guaranteed by the network: anything else is a bug
            if ((z > 0).any((1, 2)) == (df["pred"] == empty).to_numpy()).any():
                raise SystemExit(method + ": the mask and the class of some image contradict each other")
        if name in ("v0", "DynU-Net"):
            says = (df["pred"] == empty).to_numpy()
            v["v0 + hard gate" if name == "v0" else "DynU + hard gate"] = outcome(df, (z > 0) & ~says[:, None, None], truth, empty)
    if "v0" not in v:
        raise SystemExit("the five folds of v0_%s are needed" % a.frame)
    r = compare(v, groups)
    print("%-32s" % "%" + "".join("%17s" % n for n in r["variants"]))
    for m in r["variants"]["v0"]:
        print("%-32s" % m + "".join("%17.1f" % r["variants"][n][m]["value"] for n in r["variants"]))
    for pair, diff in r["differences"].items():
        print("\n" + pair)
        for m, x in diff.items():
            print("  %-32s%+6.1f [%+5.1f, %+5.1f]" % (m, x["value"], x["low"], x["high"]))
    print()
    for k, s in r["decision"].items():
        print("%s: %s" % (k, s))
    save_json(r, os.path.join(a.results, "versions", "%s_%s.json" % (DS, a.frame)))


if __name__ == "__main__":
    main()
