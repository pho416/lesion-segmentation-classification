"""Conflict between the segmentation and the classification gradient on the shared layers, measured once per epoch.

Cosine < 0: a step that lowers one loss raises the other, to first order. The task weights of the total loss scale the
two gradients without turning them, so the cosine does not depend on them. The probe leaves training as it was: the
random state, the buffers (batch-norm statistics, alpha) and the mode are restored, and no .grad is written."""
import numpy as np
import torch

from btinet.protocol import BATCH, CUDA, amp
from methods.dynunet import seg_loss

BATCHES = 4


class GradientConflict:
    def __init__(self, model, X, M, Y, batches=BATCHES, batch=BATCH):
        self.model = model
        n = min(batches, max(1, len(X) // batch))  # the training set is already shuffled: the same first batches every epoch
        self.data = [(X[i * batch:(i + 1) * batch], M[i * batch:(i + 1) * batch], Y[i * batch:(i + 1) * batch]) for i in range(n)]

    def gradients(self, x, m, y):
        model = self.model
        with amp():
            o = model(x.permute(0, 3, 1, 2).float())
        params = [p for _, p in model.shared_parameters()]
        out = []
        for loss in (seg_loss(o["seg_logit"], m[:, None].float()), model.clf_loss(o, y)):
            g = torch.autograd.grad(loss, params, retain_graph=not out, allow_unused=True)
            out.append(torch.cat([v.float().flatten() for v in g if v is not None]))
        return out

    def __call__(self):
        model = self.model
        mode = model.training
        buffers = {k: v.clone() for k, v in model.named_buffers()}
        cos, ratio = [], []
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if CUDA else []), torch.enable_grad():
            model.train()
            for x, m, y in self.data:
                gs, gc = self.gradients(x, m, y)
                cos.append(float(torch.dot(gs, gc) / (gs.norm() * gc.norm()).clamp_min(1e-12)))
                ratio.append(float(gc.norm() / gs.norm().clamp_min(1e-12)))
        with torch.no_grad():
            for k, v in model.named_buffers():
                v.copy_(buffers[k])
        model.train(mode)
        return {"grad cos": float(np.mean(cos)), "grad conflict share": float(np.mean(np.array(cos) < 0)),
                "grad norm clf/seg": float(np.median(ratio))}
