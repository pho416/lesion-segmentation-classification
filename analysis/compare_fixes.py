"""Which repair of the false masks on healthy images works? Five-fold BUSI runs, compared image by image.

    python -m analysis.compare_fixes [--dataset BUSI]

original     DynU-Net
+ hard gate  the same runs, the mask emptied when the class is "healthy" (N-Unet, MT-RWKV); no training
+ soft gate  the same runs, the evidence for "no lesion" added to the logits of the mask; no training
dice         trained with the Dice term computed over the batch          (dynunet_dice)
gate         trained with the soft gate inside the network               (dynunet_gate)
dice + gate  both, if it was trained                                     (dynunet_dice_gate)

Main metric, fixed before training: Dice over ALL images as in the DynU-Net paper, where a healthy image scores 1 with
an empty mask and 0 otherwise. It rises when false masks disappear and falls when true lesions are lost. The gate is
worth its place in the network only if it beats the original, the Dice repair and both gates that need no training.
Intervals: 95% bootstrap over the duplicate groups; they do not include the variation between trainings.
Writes results/agreement/<dataset>_fixes.json.
"""
import argparse
import os

import numpy as np

from analysis.branch_agreement import load_folds
from analysis.measure_transfer import Bootstrap
from btinet import protocol
from btinet.common import DATASETS, ROOT, save_json
from btinet.data import N_FOLDS
from btinet.evaluation import LOGIT_STEP

TRAINED = {"original": "dynunet", "dice": "dynunet_dice", "gate": "dynunet_gate", "dice + gate": "dynunet_dice_gate"}
RIVALS = ("original", "dice", "+ hard gate", "+ soft gate")


def lesion_evidence(p_empty):
    """log p(lesion) / p(healthy), never above 0: the gate only removes."""
    p = np.clip(p_empty, 1e-7, 1 - 1e-7)
    return np.minimum(np.log1p(-p) - np.log(p), 0)


def load(folder, truth, empty):
    """Per-image table sorted by file, and the predicted logits of the masks."""
    df = load_folds(folder)
    logit = {}
    for k in df["fold"].unique():
        z = np.load(os.path.join(folder, "fold%d" % k, "test_masks.npz"))
        logit.update(zip(z["files"].astype(str), z["logit"]))
    df = df.sort_values("file").reset_index(drop=True)
    if set(df["file"]) - set(truth):
        raise SystemExit(folder + ": unknown images")
    return df, np.stack([logit[f] for f in df["file"]])


def outcome(df, mask, truth, empty):
    """{metric: value per image, NaN where it does not apply}"""
    healthy, says = (df["true"] == empty).to_numpy(), (df["pred"] == empty).to_numpy()
    t = np.stack([truth[f] for f in df["file"]])
    any_ = mask.any((1, 2))
    dice = 2 * (mask & t).sum((1, 2)) / np.maximum(mask.sum((1, 2)) + t.sum((1, 2)), 1)
    only = lambda where, v: np.where(where, np.asarray(v, float), np.nan)
    return {"Dice, all images": np.where(healthy, ~any_, dice).astype(float), "Dice, lesion images": only(~healthy, dice),
            "false mask, healthy images": only(healthy, any_), "contradiction, healthy images": only(healthy, any_ & says),
            "lesion without mask": only(~healthy, ~any_), "accuracy": df["correct"].to_numpy(float)}


def variants(runs, truth, empty):
    out = {}
    for name, (df, z) in runs.items():
        out[name] = outcome(df, z > 0, truth, empty)
        if name == "original":
            says = (df["pred"] == empty).to_numpy()
            e = lesion_evidence(df["p_" + empty].to_numpy())
            out["+ hard gate"] = outcome(df, (z > 0) & ~says[:, None, None], truth, empty)
            out["+ soft gate"] = outcome(df, z * LOGIT_STEP + e[:, None, None] > 0, truth, empty)
    return out


def compare(v, groups):
    boot, main = Bootstrap(groups), "Dice, all images"
    r = {"variants": {k: {m: boot(x) for m, x in q.items()} for k, q in v.items()}, "differences": {}}
    pairs = [(a, "original") for a in v if a != "original"]
    pairs += [(a, b) for a in ("gate", "dice + gate") if a in v for b in RIVALS[1:] if b in v]
    for a, b in pairs:
        r["differences"]["%s  minus  %s" % (a, b)] = {m: boot(v[a][m] - v[b][m]) for m in v[a]}
    if "gate" in v and all(b in v for b in RIVALS):
        won = {b: r["differences"]["gate  minus  " + b][main]["low"] > 0 for b in RIVALS}
        r["decision"] = "SUPPORTED: the gate beats all rivals" if all(won.values()) else \
            "NOT SUPPORTED: the gate does not clearly beat " + ", ".join(b for b, w in won.items() if not w)
    else:
        r["decision"] = "the gate and the Dice repair are not both trained yet: no decision"
    return r


def report(r):
    names = list(r["variants"])
    print("%-32s" % "%" + "".join("%13s" % n for n in names))
    for m in next(iter(r["variants"].values())):
        print("%-32s" % m + "".join("%13.1f" % r["variants"][n][m]["value"] for n in names))
    for pair, d in r["differences"].items():
        print("\n" + pair)
        for m, x in d.items():
            print("  %-32s%+6.1f [%+5.1f, %+5.1f]" % (m, x["value"], x["low"], x["high"]))
    print("\n" + r["decision"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="BUSI", choices=[k for k, v in DATASETS.items() if v["empty"]])
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    a = p.parse_args()
    empty = DATASETS[a.dataset]["empty"]
    d = protocol.load(a.dataset)
    truth = {f: m > 0 for f, m in zip(d["FILES"], d["M"])}
    runs = {}
    for name, method in TRAINED.items():
        folder = os.path.join(a.results, "folds", a.dataset, method)
        done = [k for k in range(N_FOLDS) if os.path.isfile(os.path.join(folder, "fold%d" % k, "results.json"))]
        if len(done) == N_FOLDS:
            runs[name] = load(folder, truth, empty)
        else:
            print("%s: %d of %d folds finished, left out" % (method, len(done), N_FOLDS))
    if "original" not in runs:
        raise SystemExit("the five folds of dynunet are needed")
    r = compare(variants(runs, truth, empty), runs["original"][0]["group"].to_numpy())
    report(r)
    save_json(r, os.path.join(a.results, "agreement", a.dataset + "_fixes.json"))


if __name__ == "__main__":
    main()
