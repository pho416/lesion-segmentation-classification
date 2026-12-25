"""Compared methods: training and testing of one run, under the protocol of BTI-Net.

    python train_compared.py <BUSI|BRISC|HAM10000> <method> <seed> <output folder> [fold]

method: mtan, mti_net, densemtl, mtanet, mtl_oca, aiw, dynunet, dynunet_pcgrad, dynunet_cagrad,
        dynunet_dice, dynunet_gate, dynunet_dice_gate,
        dynunet_guided, dynunet_diag, dynunet_guided_diag, dynunet_guided_control,
        v0_<frame>, v1_<frame>, v2_<frame> with frame = effb4, resnet50, convnext, convnext_dino, each also
        with _mscf (v1 and v2: BUSI only),
        v0_effb4_struct, v0_effb4_bright, v0_effb4_invert, v0_effb4_strong (BUSI only)
        (multi-task methods);
        unet, att_unet, unet_pp, transunet, swin_unet, missformer, stl_seg, stl_clf,
        dynunet_seg, dynunet_clf (references).
fold: 0-4, one fold of splits/<dataset>_folds.csv instead of the usual partition (BUSI only).
BTINET_RAM=1 keeps the training images of the v0, v1 and v2 methods in main memory instead of on the GPU; the batches are
the same.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from analysis.grad_conflict import GradientConflict
from btinet import evaluation as ev
from btinet import protocol as pr
from btinet.common import DATASETS, ROOT, save_json
from btinet.data import fold_index
from methods import diagnosis_reader, multitask, references, strong_recipe
from methods.gradient_combination import CombinedBackward


class InRam:
    """A tensor in main memory; the rows asked for are copied to the device."""

    def __init__(self, t):
        self.t = t

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        return self.t[i.cpu()].to(pr.DEV)


def training_set(source, d, seed, ram):
    if not ram:
        return source.training_set(d, seed)
    device, pr.DEV = pr.DEV, "cpu"
    try:
        return tuple(InRam(t) for t in source.training_set(d, seed))
    finally:
        pr.DEV = device


def main(ds, method, seed, out, fold=None):
    seed, fold = int(seed), None if fold is None else int(fold)
    os.makedirs(out, exist_ok=True)
    pr.seed_everything(seed)
    if method in multitask.LABEL:
        build, label, tasks = multitask.build, multitask.LABEL[method], ("seg", "clf")
    else:
        build, label, tasks = references.build, references.LABEL[method], references.TASKS[method]
    classes = DATASETS[ds]["classes"]
    needs_healthy = multitask.VARIANT.get(method, {}).get("gate") is not None or \
        method in multitask.STRONG or multitask.ONE_OUTPUT.get(method, {}).get("version", 0) > 0
    if needs_healthy and DATASETS[ds]["empty"] != classes[multitask.HEALTHY]:
        raise SystemExit(method + " needs a data set whose first class is the healthy one: BUSI")
    d = pr.load(ds)
    if fold is not None:
        d["IDX"] = fold_index(ds, d["FILES"], fold)
    tr, va, te = (np.asarray(d["IDX"][s]) for s in ("train", "val", "test"))
    strong = method in multitask.STRONG
    Xg, Mg, Yg = training_set(strong_recipe if strong else pr, d, seed,
                              os.environ.get("BTINET_RAM") == "1" and method in multitask.ONE_OUTPUT)
    Xv, Mv, Yv = ev.to_device(d, va)
    print("%s %s seed %d%s | train %d (x4 = %d), val %d, test %d" % (ds, label, seed, "" if fold is None else " fold %d" % fold, len(tr), len(Xg), len(va), len(te)), flush=True)
    model = build(method, len(classes)).to(pr.DEV)
    if pr.CUDA:
        model = model.to(memory_format=torch.channels_last)

    if getattr(model, "diagnosis", None):
        shuffled = model.diagnosis == "shuffled"
        # training_set shuffles four copies of the training images with this permutation
        source = np.random.RandomState(seed).permutation(len(Xg)) % len(tr) if shuffled else None
        path = os.path.join(ROOT, "results", "readers", ds, "seed%d%s%s.pt" % (
            seed, "" if fold is None else "_fold%d" % fold, "_shuffled" if shuffled else ""))
        reader = diagnosis_reader.get_reader(path, Xg, Mg, Yg, len(classes), seed, source)
        model.set_reader(reader)
        print("Reader%s: balanced accuracy %.1f on the validation images with their true masks"
              % (" (shuffled classes)" if shuffled else "", diagnosis_reader.reader_accuracy(reader, Xv, Mv, Yv)), flush=True)
    rule = multitask.COMBINE.get(method)
    if pr.FP16 and (rule or getattr(model, "diagnosis", None)):
        raise SystemExit(method + " computes gradients outside the scaled loss: it needs a GPU with bfloat16")

    def step(x, m, y):
        with pr.amp():
            o = model(x)
        if rule:
            return model.task_losses(o, m, y)
        if strong:
            return torch.nn.functional.cross_entropy(o["clf_logit"], y) + strong_recipe.mask_loss(o["seg_logit"], m, y == multitask.HEALTHY)
        return model.loss(o, m, y) if hasattr(model, "loss") else pr.task_loss(o, m, y, tasks)

    conflict = GradientConflict(model, Xg, Mg, Yg) if hasattr(model, "shared_parameters") and len(tasks) == 2 else None

    def val(mdl):
        return {**ev.val_metrics(mdl, Xv, Mv, Yv, tasks), **(conflict() if conflict else {}),
                **(mdl.monitor() if hasattr(mdl, "monitor") else {})}

    step_c = pr.Compiled(step)
    t0 = time.time()
    if strong:
        average = strong_recipe.Average(model)
        hist, info = pr.fit(model, lambda x, m, y: step_c(*strong_recipe.augment(x, m), y), Xg, Mg, Yg,
                            lambda _: average.val(lambda mdl: strong_recipe.val_metrics(mdl, Xv, Mv, Yv)), seed,
                            compiled=(step_c,), backward=average)
        average.load_best()
    else:
        hist, info = pr.fit(model, step_c, Xg, Mg, Yg, val, seed, compiled=(step_c,),
                            **({"backward": CombinedBackward(model, rule)} if rule else {}))
    del conflict, Xg, Mg, Yg
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    calib = None
    if method == "aiw":
        calib = {k: [float(v) for v in vals] for k, vals in model.calibrate(d["X"][tr], 24).items()}
    ev.evaluate(model, Xv, Mv, Yv, classes, list(d["FILES"][va]), d["GROUP"][va], out, "val")
    Xt, Mt, Yt = ev.to_device(d, te)
    test = ev.evaluate(model, Xt, Mt, Yt, classes, list(d["FILES"][te]), d["GROUP"][te], out,
                       save_masks=fold is not None)
    res = {"dataset": ds, "method": method, "label": label, "tasks": list(tasks), "seed": seed, "fold": fold, **info,
           "n": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
           "validation": ev.val_metrics(model, Xv, Mv, Yv, tasks), "aiw_calibration": calib, "test": test,
           "complexity": ev.complexity(model), "minutes": round((time.time() - t0) / 60, 1)}
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(out, "weights.pt"))
    save_json(res, os.path.join(out, "results.json"))
    print("Test: IoU %.2f | Dice %.2f | HD95 %.1f | Acc %.2f | BAcc %.2f | AUC %.2f"
          % tuple(test[k] for k in ("IoU", "Dice", "HD95", "Acc", "Bal. Acc", "AUC")), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])
