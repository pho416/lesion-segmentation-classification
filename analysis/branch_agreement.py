"""Do the two branches contradict each other on healthy images? And what would erasing the mask afterwards cost?

    python -m analysis.branch_agreement [--dataset BUSI] [--method dynunet] [--min-pixels 1] [--figure]

Reads the per-image TEST predictions of the runs results/folds/<dataset>/<method>/fold<k>/; over the five folds every
image is tested once, by a network that never saw it.
Contradiction: a healthy image that the classifier calls healthy while the segmentation draws a lesion on it. This is
the part of the false masks that the other branch already knows to be wrong.
Hard gate: the mask is emptied when the class is "healthy", as N-Unet and MT-RWKV do at inference; needs no training.
It removes the contradictions, and also every true lesion that the classifier misses.
Decision, fixed before training: below LIMIT % contradictions among the healthy images the hypothesis is dropped.
Intervals: 95% bootstrap over the duplicate groups; they do not include the variation between trainings.
Writes results/agreement/<dataset>_<method>.json and, with --figure, a picture of the contradictions.
"""
import argparse
import os

import numpy as np
import pandas as pd

from analysis.measure_transfer import Bootstrap
from btinet.common import DATASETS, ROOT, save_json
from btinet.data import N_FOLDS

LIMIT = 5.0
PIXELS = 224 * 224


def load_folds(folder):
    parts = []
    for k in range(N_FOLDS):
        p = os.path.join(folder, "fold%d" % k, "test_predictions.csv")
        if os.path.isfile(p):
            parts.append(pd.read_csv(p, dtype={"file": str, "group": str}).assign(fold=k))
    if not parts:
        raise SystemExit("no finished fold in " + folder)
    df = pd.concat(parts, ignore_index=True)
    if df["file"].duplicated().any():
        raise SystemExit("an image was tested in two folds: these runs do not come from one set of folds")
    return df


def flags(df, empty, min_pixels=1):
    healthy = (df["true"] == empty).to_numpy()
    says_healthy = (df["pred"] == empty).to_numpy()
    mask = df["mask_area"].to_numpy() * PIXELS > min_pixels - 0.5
    return healthy, says_healthy, mask


def measure(df, empty, min_pixels=1):
    healthy, says, mask = flags(df, empty, min_pixels)
    boot = Bootstrap(df["group"].to_numpy())
    on = lambda where, v: boot(np.where(where, np.asarray(v, float), np.nan))
    dice = df["dice"].to_numpy(float)
    return {
        "healthy images": int(healthy.sum()), "lesion images": int((~healthy).sum()), "min pixels": min_pixels,
        "counts": {"contradictions": int((healthy & says & mask).sum()), "false masks": int((healthy & mask).sum()),
                   "lesions erased by the gate": int((~healthy & says & mask).sum())},
        "healthy": {"classified healthy": on(healthy, says), "false mask": on(healthy, mask),
                    "contradiction": on(healthy, says & mask), "false mask after the gate": on(healthy, mask & ~says)},
        "lesion": {"no mask": on(~healthy, ~mask), "no mask after the gate": on(~healthy, ~mask | says),
                   "Dice": on(~healthy, dice), "Dice after the gate": on(~healthy, np.where(says, 0, dice))},
        "contradiction per fold": {int(k): 100 * float((g & says & mask)[g].mean())
                                   for k in sorted(df["fold"].unique())
                                   for g in [healthy & (df["fold"] == k).to_numpy()] if g.any()},
    }


def decision(r, folds):
    c = r["healthy"]["contradiction"]
    if folds < N_FOLDS:
        return "only %d of %d folds are finished: no decision yet" % (folds, N_FOLDS)
    s = "GO ON with the hypothesis" if c["value"] >= LIMIT else "DROP the hypothesis"
    if c["low"] < LIMIT <= c["high"]:
        s += " (weak: the interval contains the limit)"
    return "%s: %.1f%% contradictions, limit %.0f%%" % (s, c["value"], LIMIT)


def report(r):
    print("%d healthy and %d lesion images; a mask counts from %d pixel(s)" % (r["healthy images"], r["lesion images"], r["min pixels"]))
    for part in ("healthy", "lesion"):
        print("%s images, %%" % part)
        for n, x in r[part].items():
            print("  %-28s%6.1f [%5.1f, %5.1f]" % (n, x["value"], x["low"], x["high"]))
    print("contradiction per fold: " + ", ".join("%d: %.1f" % kv for kv in r["contradiction per fold"].items()))
    print("counts: " + ", ".join("%s %d" % (k, v) for k, v in r["counts"].items()))


def figure(df, empty, folder, ds, path, n=16):
    """Contradictions, largest false mask first, with the outline of the drawn mask."""
    import cv2
    from btinet import protocol
    h, says, mask = flags(df, empty)
    rows = df[h & says & mask].sort_values("mask_area", ascending=False).head(n)
    if rows.empty:
        return print("no contradiction to draw")
    d = protocol.load(ds)
    where = {f: i for i, f in enumerate(d["FILES"])}
    masks = {}
    for k in rows["fold"].unique():
        z = np.load(os.path.join(folder, "fold%d" % k, "test_masks.npz"))
        masks.update({f: m > 0 for f, m in zip(z["files"].astype(str), z["logit"])})
    tiles = []
    for r in rows.itertuples():
        im = d["X"][where[r.file]][..., ::-1].copy()
        c, _ = cv2.findContours(masks[r.file].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, c, -1, (0, 0, 255), 1)
        cv2.putText(im, os.path.basename(r.file), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(im)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    print("wrote " + path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="BUSI", choices=[k for k, v in DATASETS.items() if v["empty"]])
    p.add_argument("--method", default="dynunet")
    p.add_argument("--min-pixels", type=int, default=1)
    p.add_argument("--figure", action="store_true")
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    a = p.parse_args()
    empty = DATASETS[a.dataset]["empty"]
    folder = os.path.join(a.results, "folds", a.dataset, a.method)
    df = load_folds(folder)
    r = measure(df, empty, a.min_pixels)
    r["folds"] = int(df["fold"].nunique())
    r["decision"] = decision(r, r["folds"])
    report(r)
    # does the answer depend on what counts as a mask?
    r["contradiction by mask size"] = {n: measure(df, empty, n)["healthy"]["contradiction"]["value"] for n in (1, 10, 50, 250)}
    print("contradiction if a mask counts from 1/10/50/250 pixels: " + " / ".join("%.1f" % v for v in r["contradiction by mask size"].values()))
    print(r["decision"])
    out = os.path.join(a.results, "agreement", "%s_%s" % (a.dataset, a.method))
    save_json(r, out + ".json")
    if a.figure:
        figure(df, empty, folder, a.dataset, out + ".png")


if __name__ == "__main__":
    main()
