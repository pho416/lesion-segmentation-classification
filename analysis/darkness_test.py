"""Does a trained network look for lesions, or for dark regions? It is asked, by changing the brightness of one region
of its test images. No training; needs weights.pt of the five folds.

    python -m analysis.darkness_test [method]        default: dynunet

Healthy images   a region of tissue with the outline of a real lesion is made darker than its surroundings, or brighter
                 by the same amount. Main number: how often a lesion is drawn there.
Lesion images    lesions that are clearly dark and that the network finds are brought to the brightness of their
                 surroundings, or made darker by the same amount. Outline and texture stay. Lesions too dark for the second change are left out. Main number: Dice.
The second member of each pair is the control for the editing itself: same region, same amount, other direction.

Decision, fixed before the first run: the network RELIES ON DARKNESS if, in both tests, the lower end of the 95%
interval of the difference between the two directions is above 10 points. The edited images only question the network.
They are not evidence for any repair, and a lesion as bright as its surroundings is also harder for a person.
Writes results/agreement/BUSI_darkness_<method>.json.
"""
import os
import sys

import cv2
import numpy as np
import torch

from analysis.contrast import LOW, contrast, surroundings
from analysis.measure_transfer import Bootstrap
from btinet import evaluation as ev
from btinet import protocol as pr
from btinet.common import DATASETS, ROOT, save_json
from btinet.data import N_FOLDS, fold_index

DOSES = (0.75, 1.5)  # distance from the brightness of the ring, in standard deviations of the ring
MAIN = 1.5
DRAWN = 0.2  # a region counts as drawn when this share of it is in the mask
MARGIN = 10
FEATHER = 2.0


def set_brightness(gray, region, target):
    """The region brought to the mean brightness target, with a soft edge. Darker: scaled towards black. Brighter: scaled
    towards white, the mirror image of the same operation, so neither direction amplifies the speckle or saturates."""
    if target > gray[region].mean():
        return 255 - set_brightness(255 - gray, region, 255 - target)
    a = cv2.GaussianBlur(region.astype(np.float32), (0, 0), FEATHER)
    f = (target - (gray * (1 - a))[region].mean()) / max((gray * a)[region].mean(), 1e-6)
    return gray * (1 - a + a * max(f, 0.0))


def rgb(gray):
    return np.repeat(np.round(gray).astype(np.uint8)[..., None], 3, 2)


def dice(p, t):
    return 2 * (p & t).sum() / max(p.sum() + t.sum(), 1)


def questions(X, T, healthy, drawn, outlines, rng):
    """The edited images of one fold: list of (image index, name, image, region)."""
    out = []
    for i in range(len(X)):
        g = X[i].mean(-1).astype(np.float32)
        if healthy[i]:
            for _ in range(50):
                r = outlines[rng.randint(len(outlines))]
                ring = surroundings(r)
                # ordinary tissue: not black, not already dark or bright, and nothing drawn there
                if g[r].mean() > 30 and g[ring].std() > 5 and abs(contrast(g, r)) < 0.5 and not (drawn[i] & r).any():
                    break
            else:
                continue
            m, s = g[ring].mean(), g[ring].std()
            for k in DOSES:
                k_ = min(k, 0.85 * m / s, 0.85 * (255 - m) / s)  # the same amount in both directions, within 0-255
                out += [(i, "dark %.2f" % k, rgb(set_brightness(g, r, m - k_ * s)), r),
                        (i, "bright %.2f" % k, rgb(set_brightness(g, r, m + k_ * s)), r)]
        elif contrast(g, T[i]) > LOW and dice(drawn[i], T[i]) > 0.7:
            m, inside = g[surroundings(T[i])].mean(), g[T[i]].mean()
            d = m - inside
            if d > 0.85 * inside:  # too dark already to be made darker by the same amount
                continue
            out += [(i, "to the surroundings", rgb(set_brightness(g, T[i], inside + d)), T[i]),
                    (i, "darker", rgb(set_brightness(g, T[i], inside - d)), T[i])]
    return out


def ask(predict, X, T, healthy, outlines, seed):
    """predict: uint8 images (n, h, w, 3) -> boolean masks. One dict per image that could be questioned."""
    drawn = predict(X)
    q = questions(X, T, healthy, drawn, outlines, np.random.RandomState(seed))
    if not q:
        return []
    masks = predict(np.stack([x for _, _, x, _ in q]))
    rows = {}
    for (i, name, x, r), p in zip(q, masks):
        row = rows.setdefault(i, {"image": i, "healthy": bool(healthy[i])})
        row[name] = float((p & r).sum() / r.sum() >= DRAWN) if healthy[i] else dice(p, r)
        row["contrast " + name] = contrast(x[..., 0].astype(np.float32), r)
        if not healthy[i]:
            row["as it is"] = dice(drawn[i], r)
    return list(rows.values())


def judge(rows, groups):
    r, low = {}, []
    for kind, a, b, names in (("healthy images, region drawn", "dark %.2f" % MAIN, "bright %.2f" % MAIN,
                               ["%s %.2f" % (c, k) for c in ("dark", "bright") for k in DOSES]),
                              ("lesion images, Dice", "darker", "to the surroundings", ["as it is", "darker", "to the surroundings"])):
        sel = [k for k, x in enumerate(rows) if a in x]
        if not sel:
            raise SystemExit("no image could be questioned for: " + kind)
        boot, col = Bootstrap(np.asarray(groups)[sel]), lambda n: np.array([rows[k][n] for k in sel], float)
        diff = boot(col(a) - col(b))
        r[kind] = {"images": len(sel), "values": {n: boot(col(n)) for n in names},
                   "contrast": {n: float(col("contrast " + n).mean()) for n in names if n != "as it is"},
                   "difference": {"%s  minus  %s" % (a, b): diff}}
        low.append(diff["low"])
    n = sum(v > MARGIN for v in low)
    r["decision"] = ("DOES NOT RELY ON DARKNESS", "UNCLEAR: only one of the two tests says so", "RELIES ON DARKNESS")[n]
    return r


def report(r):
    for kind, v in r.items():
        if kind == "decision":
            continue
        print("\n%s (%d images)" % (kind, v["images"]))
        for n, x in v["values"].items():
            print("  %-22s%6.1f [%5.1f, %5.1f]%s" % (n, x["value"], x["low"], x["high"],
                                                   "   contrast %+.2f" % v["contrast"][n] if n in v["contrast"] else ""))
        for n, x in v["difference"].items():
            print("  %s: %+.1f [%+.1f, %+.1f]" % (n, x["value"], x["low"], x["high"]))
    print("\n" + r["decision"])


def main(method="dynunet", results=os.path.join(ROOT, "results")):
    from methods import multitask
    classes, d = DATASETS["BUSI"]["classes"], pr.load("BUSI")
    empty, rows, groups = classes.index(DATASETS["BUSI"]["empty"]), [], []
    for k in range(N_FOLDS):
        path = os.path.join(results, "folds", "BUSI", method, "fold%d" % k, "weights.pt")
        if not os.path.isfile(path):
            raise SystemExit("missing " + path)
        model = multitask.build(method, len(classes), pretrained=False).to(pr.DEV)
        model.load_state_dict(torch.load(path, map_location=pr.DEV))

        def predict(x):
            return ev.predict(model, torch.from_numpy(x).to(pr.DEV).permute(0, 3, 1, 2))[0] > ev.THR

        idx = fold_index("BUSI", d["FILES"], k)
        te, tr = idx["test"], idx["train"]
        area = d["M"][tr].mean((1, 2))
        outlines = d["M"][tr[(area > 0.01) & (area < 0.13)]] > 0  # the middle of the sizes, from the training images
        new = ask(predict, d["X"][te], d["M"][te] > 0, d["Y"][te] == empty, outlines, seed=k)
        rows += new
        groups += [d["GROUP"][te[x["image"]]] for x in new]
        print("fold %d: %d images questioned" % (k, len(new)), flush=True)
    r = judge(rows, groups)
    report(r)
    save_json(r, os.path.join(results, "agreement", "BUSI_darkness_%s.json" % method))


if __name__ == "__main__":
    main(*sys.argv[1:2])
