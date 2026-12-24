"""What the lesions of a dataset look like to the network, and which simple cue already tells the classes apart.

    python -m analysis.data_bias <BUSI|BRISC|HAM10000>

Uses the training and validation images only, at the input size of the protocol; the test set stays unseen, because the
results are meant to guide the design. Per image: size, position, contrast, edge and shape of the lesion, and global
statistics that need no mask. Then:
  cues      AUC (one class against the rest, macro average) of a small random forest on each group of cues, in 5 folds
            that keep the duplicate or patient groups together. 0.5 = no information.
  strides   Dice of the true mask after reduction to stride 4 ... 32 and back: the detail a feature map can hold.
  pooling   share of the global average pool covered by the lesion.
Writes results/data_bias/<dataset>.csv (one row per image) and .json.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from btinet import data
from btinet.common import DATASETS, ROOT, save_json
from btinet.protocol import IMG

CUES = {"size": ["area"], "position": ["cx", "cy", "touches border"], "contrast": ["contrast", "inside", "texture"],
        "colour": ["a", "b", "a spread", "b spread"], "edge": ["edge"], "shape": ["circularity", "solidity", "aspect", "parts"],
        "whole image, no mask": ["mean", "std", "dark", "sharpness"]}
STRIDES = (4, 8, 16, 32)
CHUNK = 400


def images(ds, splits):
    """(partition row, image, mask) at the input size, as protocol.load makes them, a few hundred in memory at a time."""
    if ds == "BRISC":
        files, masks, order = data._brisc_files()
        rows = data._brisc_partition(files, order)
        path = {id(r): f for r, f in zip(rows, files)}
        blank = np.zeros((data.READ_SIZE, data.READ_SIZE), np.uint8)

        def read(part):
            def one(r):
                stem = os.path.splitext(path[id(r)][2])[0].lower()
                return data.read_rgb(path[id(r)][3]), blank if r["class"] == "no_tumor" else data.read_mask([masks[stem]])
            return data._stack(data._pload(one, part))
    else:
        rows, read = data.read_partition(ds), data._build_busi if ds == "BUSI" else data._build_ham
    rows = [r for r in rows if r["split"] in splits]
    for i in range(0, len(rows), CHUNK):
        part = rows[i:i + CHUNK]
        for r, x, m in zip(part, *read(part)):
            yield r, cv2.resize(x, (IMG, IMG), interpolation=cv2.INTER_AREA), \
                (cv2.resize(m, (IMG, IMG), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)


def table(ds, splits=("train", "val")):
    """One row of describe() per image."""
    with ThreadPoolExecutor(4) as ex:
        rows, buf = [], []
        for item in images(ds, splits):
            buf.append(item)
            if len(buf) == CHUNK:
                rows += ex.map(lambda t: {**t[0], **describe(t[1], t[2])}, buf)
                buf = []
        rows += ex.map(lambda t: {**t[0], **describe(t[1], t[2])}, buf)
    return pd.DataFrame(rows)


def describe(x, m):
    """x: RGB uint8 image, m: 0/1 mask, both at the input size."""
    g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
    n = g.shape[0]
    r = {"mean": g.mean(), "std": g.std(), "dark": (g < 10).mean(), "sharpness": np.log1p(cv2.Laplacian(g, cv2.CV_32F).var()),
         "area": m.mean()}
    if not m.any():
        return r
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ring = (cv2.dilate(m, k, iterations=n // 20) > 0) & (cv2.dilate(m, k, iterations=2) == 0)
    rim = (cv2.dilate(m, k) - cv2.erode(m, k)) > 0
    ys, xs = np.nonzero(m)
    lesion = g[m > 0]
    ab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB)[m > 0][:, 1:].astype(np.float32) - 128
    cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    c = max(cs, key=cv2.contourArea)
    area, per = cv2.contourArea(c), cv2.arcLength(c, True)
    hull = cv2.contourArea(cv2.convexHull(c))
    w, h = cv2.minAreaRect(c)[1]
    grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8)
    r.update({"cx": xs.mean() / n, "cy": ys.mean() / n, "inside": lesion.mean(), "texture": lesion.std(),
              "touches border": float(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()),
              "contrast": (lesion.mean() - g[ring].mean()) / 255 if ring.any() else 0.0, "edge": grad[rim].mean() if rim.any() else 0.0,
              "circularity": 4 * np.pi * area / per ** 2 if per else 0.0, "solidity": area / hull if hull else 0.0,
              "aspect": min(w, h) / max(w, h, 1e-6), "parts": len(cs)})
    r.update({"a": ab[:, 0].mean(), "b": ab[:, 1].mean(), "a spread": ab[:, 0].std(), "b spread": ab[:, 1].std()})
    for s in STRIDES:
        low = cv2.resize(m.astype(np.float32), (n // s, n // s), interpolation=cv2.INTER_AREA)
        back = cv2.resize(low, (n, n), interpolation=cv2.INTER_LINEAR) > 0.5
        r["stride %d" % s] = 2 * (back & (m > 0)).sum() / (back.sum() + m.sum())
    return r


def cue_auc(X, y, groups, seeds=(0, 1, 2)):
    """Mean and spread over the repetitions of the out-of-fold macro AUC."""
    k = np.unique(y)
    out = []
    for s in seeds:
        p = np.zeros((len(y), len(k)))
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, groups):
            f = RandomForestClassifier(200, min_samples_leaf=5, class_weight="balanced", random_state=s, n_jobs=4).fit(X[a], y[a])
            p[np.ix_(b, np.searchsorted(k, f.classes_))] = f.predict_proba(X[b])
        out.append(np.mean([roc_auc_score(y == c, p[:, i]) for i, c in enumerate(k)]))
    return {"AUC": float(np.mean(out)), "spread": float(np.ptp(out))}


def main(ds):
    empty = DATASETS[ds]["empty"]
    t = table(ds)
    has = t["area"] > 0
    les = t[has]
    small = les["area"] <= les["area"].quantile(1 / 3)
    st = ["stride %d" % s for s in STRIDES]
    r = {"images": len(t), "empty masks per class": (~has).groupby(t["class"]).sum().to_dict(),
         "median per class": les.groupby("class")[[c for v in CUES.values() for c in v]].median().T.to_dict(),
         "area quantiles": {c: v["area"].quantile([.1, .5, .9]).tolist() for c, v in les.groupby("class")},
         "lesions under one 32 x 32 cell": float((les["area"] * IMG ** 2 < 32 ** 2).mean()),
         "strides": {"all": les[st].mean().to_dict(), "smallest third": les[small][st].mean().to_dict()}, "cues": {}}
    y, g = les["class"].to_numpy(), les["group"].to_numpy()
    cues = {n: c for n, c in CUES.items() if n != "colour" or les["a"].abs().max() > 1}  # grey images have no colour
    for n, cols in {**cues, "all": [c for v in cues.values() for c in v]}.items():
        r["cues"][n] = cue_auc(les[cols].to_numpy(float), y, g)
    if empty is not None and (~has).any():
        cols = CUES["whole image, no mask"]
        r["empty or not, whole image"] = cue_auc(t[cols].to_numpy(float), has.to_numpy(), t["group"].to_numpy())

    print("%s: %d training and validation images; empty masks %s" % (ds, len(t), r["empty masks per class"]))
    print("\nMedian per class (images with a lesion)\n" + pd.DataFrame(r["median per class"]).round(3).to_string())
    print("\nArea of the lesion = its share of the global average pool, %, quantiles 10/50/90")
    for c, q in r["area quantiles"].items():
        print("  %-12s %5.1f %5.1f %5.1f" % (c, *(100 * v for v in q)))
    print("  under one 32 x 32 cell: %.1f%% of the lesions" % (100 * r["lesions under one 32 x 32 cell"]))
    print("\nBest Dice at each stride\n" + pd.DataFrame(r["strides"]).T.round(3).to_string())
    print("\nAUC of the class from each group of cues")
    for n, v in r["cues"].items():
        print("  %-22s %.3f (spread %.3f)" % (n, v["AUC"], v["spread"]))
    if "empty or not, whole image" in r:
        print("  lesion or no lesion, from the whole image without mask: %.3f" % r["empty or not, whole image"]["AUC"])
    out = os.path.join(ROOT, "results", "data_bias", ds)
    save_json(r, out + ".json")
    t.to_csv(out + ".csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
