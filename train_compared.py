"""Compared methods: training and testing of one run, under the protocol of BTI-Net.

    python train_compared.py <BUSI|BRISC|HAM10000> <method> <seed> <output folder>

method: mtan, mti_net, densemtl, mtanet, mtl_oca, aiw, dynunet, dynunet_pcgrad, dynunet_cagrad,
        dynunet_guided, dynunet_diag, dynunet_guided_diag, dynunet_guided_control (multi-task methods);
        unet, att_unet, unet_pp, transunet, swin_unet, missformer, stl_seg, stl_clf,
        dynunet_seg, dynunet_clf (references).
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
from methods import diagnosis_reader, multitask, references
from methods.gradient_combination import CombinedBackward


def main(ds, method, seed, out):
    seed = int(seed)
    os.makedirs(out, exist_ok=True)
    pr.seed_everything(seed)
    if method in multitask.LABEL:
        build, label, tasks = multitask.build, multitask.LABEL[method], ("seg", "clf")
    else:
        build, label, tasks = references.build, references.LABEL[method], references.TASKS[method]
    classes = DATASETS[ds]["classes"]
    d = pr.load(ds)
    tr, va, te = (np.asarray(d["IDX"][s]) for s in ("train", "val", "test"))
    Xg, Mg, Yg = pr.training_set(d, seed)
    Xv, Mv, Yv = ev.to_device(d, va)
    print("%s %s seed %d | train %d (x4 = %d), val %d, test %d" % (ds, label, seed, len(tr), len(Xg), len(va), len(te)), flush=True)
    model = build(method, len(classes)).to(pr.DEV)
    if pr.CUDA:
        model = model.to(memory_format=torch.channels_last)

    if getattr(model, "diagnosis", None):
        shuffled = model.diagnosis == "shuffled"
        # training_set shuffles four copies of the training images with this permutation
        source = np.random.RandomState(seed).permutation(len(Xg)) % len(tr) if shuffled else None
        path = os.path.join(ROOT, "results", "readers", ds, "seed%d%s.pt" % (seed, "_shuffled" if shuffled else ""))
        reader = diagnosis_reader.get_reader(path, Xg, Mg, Yg, len(classes), seed, source)
        model.set_reader(reader)
        print("Reader%s: balanced accuracy %.1f on the validation images with their true masks"
              % (" (shuffled classes)" if shuffled else "", diagnosis_reader.reader_accuracy(reader, Xv, Mv, Yv)), flush=True)
    rule = multitask.COMBINE.get(method)

    def step(x, m, y):
        with pr.amp():
            o = model(x)
        if rule:
            return model.task_losses(o, m, y)
        return model.loss(o, m, y) if hasattr(model, "loss") else pr.task_loss(o, m, y, tasks)

    conflict = GradientConflict(model, Xg, Mg, Yg) if hasattr(model, "shared_parameters") and len(tasks) == 2 else None

    def val(mdl):
        return {**ev.val_metrics(mdl, Xv, Mv, Yv, tasks), **(conflict() if conflict else {})}

    step_c = pr.Compiled(step)
    t0 = time.time()
    hist, info = pr.fit(model, step_c, Xg, Mg, Yg, val, seed, compiled=(step_c,),
                        **({"backward": CombinedBackward(model, rule)} if rule else {}))
    del conflict, Xg, Mg, Yg
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    calib = None
    if method == "aiw":
        calib = {k: [float(v) for v in vals] for k, vals in model.calibrate(d["X"][tr], 24).items()}
    ev.evaluate(model, Xv, Mv, Yv, classes, list(d["FILES"][va]), d["GROUP"][va], out, "val")
    Xt, Mt, Yt = ev.to_device(d, te)
    test = ev.evaluate(model, Xt, Mt, Yt, classes, list(d["FILES"][te]), d["GROUP"][te], out)
    res = {"dataset": ds, "method": method, "label": label, "tasks": list(tasks), "seed": seed, **info,
           "n": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
           "validation": ev.val_metrics(model, Xv, Mv, Yv, tasks), "aiw_calibration": calib, "test": test,
           "complexity": ev.complexity(model), "minutes": round((time.time() - t0) / 60, 1)}
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(out, "weights.pt"))
    save_json(res, os.path.join(out, "results.json"))
    print("Test: IoU %.2f | Dice %.2f | HD95 %.1f | Acc %.2f | BAcc %.2f | AUC %.2f"
          % tuple(test[k] for k in ("IoU", "Dice", "HD95", "Acc", "Bal. Acc", "AUC")), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
