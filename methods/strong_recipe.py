"""A strong training recipe for the plain U-Net (v0_effb4_strong): the network is unchanged, only its training differs.
Any new architecture has to beat it, trained with the same recipe. All parts are known techniques.

images      drawn anew at every step instead of three fixed copies: left-right flip, rotation, zoom, shift, gamma,
            gain, haze, gain along the depth (the TGC sliders of the scanner), speckle, slight blur. No
            up-down flip: the probe is at the top, and the shadow of a lesion always lies below it.
mask loss   the Dice term over the batch (as dynunet_dice), and on healthy images the cross-entropy of the TOP_K most
            lesion-like pixels, which the mean over 50,000 pixels hides.
weights     evaluated and saved: an exponential moving average of the trained ones.
selection   0.7 Dice over all images + 0.3 balanced accuracy on the validation images. The usual score has the pooled
            IoU in place of the Dice, which hardly sees a small false mask on a healthy image.
The optimiser, the schedule, the number of steps per epoch and the early stopping are those of btinet/protocol.py.
"""
import numpy as np
import torch
import torch.nn.functional as F

from btinet import evaluation as ev
from btinet import protocol as pr
from methods.dynunet import seg_loss
from methods.one_output import _filter, shift_brightness

ANGLE, ZOOM, SHIFT = 15.0, 1.25, 0.1  # degrees; factor up or down; share of the side
KEPT = 0.6  # a lesion image is not moved if less than this share of the lesion would stay inside
TOP_K, TOP_W = 100, 0.5  # pixels (the smallest lesion of BUSI has about 140)
DECAY = 0.995  # about two epochs of BUSI


def _u(n, x, lo=0.0, hi=1.0):
    return torch.rand(n, device=x.device) * (hi - lo) + lo


def move(x, m):
    """Flip, rotation, zoom and shift of images and masks, by one interpolation; the borders are mirrored."""
    n = len(x)
    flip = 1 - 2 * (_u(n, x) < 0.5).float()
    on = (_u(n, x) < 0.8).float()
    a = _u(n, x, -ANGLE, ANGLE) * np.pi / 180 * on
    s = torch.exp(_u(n, x, -1, 1) * float(np.log(ZOOM)) * on)
    tx, ty = (_u(n, x, -2 * SHIFT, 2 * SHIFT) * on for _ in range(2))

    def warp(a, s, tx, ty):
        t = torch.stack([flip * a.cos() / s, a.sin() / s, tx, -flip * a.sin() / s, a.cos() / s, ty], 1).view(n, 2, 3)
        g = F.affine_grid(t, x.shape, align_corners=False)
        return (F.grid_sample(x, g, mode="bilinear", padding_mode="reflection", align_corners=False),
                F.grid_sample(m, g, mode="nearest", padding_mode="reflection", align_corners=False))

    x1, m1 = warp(a, s, tx, ty)
    x0, m0 = warp(a * 0, s * 0 + 1, tx * 0, ty * 0)
    lost = (m1.sum((1, 2, 3)) < KEPT * s ** 2 * m.sum((1, 2, 3)))[:, None, None, None]
    return torch.where(lost, x0, x1), torch.where(lost, m0, m1)


def degrade(x):
    """Brightness, depth gain, speckle and blur; x in [0, 255]."""
    n, pick = len(x), lambda p: (_u(n, x) < p).float()[:, None, None, None]
    x = shift_brightness(x, invert=False)
    depth = torch.linspace(-1, 1, x.shape[2], device=x.device).view(1, 1, -1, 1)
    a, b = (_u(n, x, -k, k)[:, None, None, None] for k in (0.4, 0.3))
    x = x * torch.exp(pick(0.5) * (a * depth + b * (depth ** 2 - 1 / 3)))
    grain = _filter(torch.randn_like(x[:, :1]), 0.7)
    grain = grain / grain.std((2, 3), keepdim=True)
    x = x * (1 + pick(0.3) * _u(n, x, 0.02, 0.15)[:, None, None, None] * grain)
    soft = _filter(x.flatten(0, 1)[:, None], float(np.random.uniform(0.5, 1.2))).view_as(x)
    return torch.lerp(x, soft, pick(0.2)).clamp(0, 255)


@torch.no_grad()
def augment(x, m):
    x, m = move(x, m)
    return degrade(x), m


def training_set(d, seed):
    """protocol.training_set without its fixed augmented copies: every image four times, for epochs of the same length."""
    tr = np.asarray(d["IDX"]["train"])
    i = tr[np.random.RandomState(seed).permutation(4 * len(tr)) % len(tr)]
    return (torch.from_numpy(d["X"][i]).to(pr.DEV), torch.from_numpy((d["M"][i] > 0).astype(np.uint8)).to(pr.DEV),
            torch.from_numpy(np.asarray(d["Y"])[i].astype(np.int64)).to(pr.DEV))


def mask_loss(logit, m, healthy):
    """healthy: True for the images without a lesion."""
    top = F.softplus(logit.flatten(1).topk(TOP_K, 1).values).mean(1)
    return seg_loss(logit, m, batch_dice=True) + TOP_W * (top * healthy).mean()


class Average:
    """The moving average of the weights. To be passed to protocol.fit as its backward and, through val, as its
    validation; load_best() then replaces what fit restored by the average of the best epoch."""

    def __init__(self, model):
        self.model, self.steps, self.best, self.best_w = model, 0, -np.inf, None
        self.w = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def __call__(self, loss):
        """Runs before the optimiser step, so the average is one step behind."""
        out = pr.plain_backward(loss)  # outside no_grad: it may scale the loss first
        self.steps += 1
        d = min(DECAY, self.steps / (self.steps + 10))
        with torch.no_grad():
            for k, v in self.model.state_dict().items():
                if v.is_floating_point():
                    self.w[k].lerp_(v, 1 - d)
                else:
                    self.w[k].copy_(v)
        return out

    def val(self, metrics):
        """metrics(model) on the averaged weights; the trained ones are put back."""
        own = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(self.w)
        r = metrics(self.model)
        self.model.load_state_dict(own)
        if r["score"] > self.best:
            self.best, self.best_w = r["score"], {k: v.clone() for k, v in self.w.items()}
        return r

    def load_best(self):
        self.model.load_state_dict(self.best_w)


def val_metrics(model, Xv, Mv, Yv):
    r = ev.val_metrics(model, Xv, Mv, Yv)
    p, t = torch.from_numpy(ev.predict(model, Xv)[0]) > ev.THR, Mv[:, 0].cpu() > 0
    size = p.sum((1, 2)) + t.sum((1, 2))
    dice = torch.where(size > 0, 2 * (p & t).sum((1, 2)) / size.clamp_min(1), 1.0)  # healthy: 1 if empty, else 0
    r["Dice all"] = 100 * float(dice.mean())
    r["score"] = 0.7 * r["Dice all"] / 100 + 0.3 * r["Bal. Acc"] / 100
    return r
