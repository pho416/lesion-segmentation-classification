"""DynU-Net (Tran et al., JCDE 13(8):109-132, 2026, doi:10.1093/jcde/qwag069): SMP U-Net with an EfficientNet-B4
encoder, CBAM on the three deepest skips and the bottleneck, a classification head on the refined bottleneck, and
its own objective (BCE + Dice, CE + adapted MCC, homoscedastic uncertainty weighting).

The authors released no code. The network is the SMP U-Net named in Sec. 4.4 and the official CBAM; the equation
numbers below are those of the paper. Runs under the shared protocol (btinet/protocol.py), not the paper's own
(256 x 256, batch 16, lr 1e-4, weight decay 1e-5, no schedule, patience 7).

With tasks=("seg",) or ("clf",) the same network is trained on that task alone: the single-task references from which
analysis/measure_transfer.py measures negative transfer.

Additions of ours, off by default:
batch_dice=True the Dice term is computed over the whole batch. Per image with eps = 1e-6 it is constant (about 1) on a
                healthy image whatever is drawn there, so it cannot teach the network to draw nothing (Tilborghs et
                al., "The Dice loss in the context of missing or empty labels", MICCAI 2022, who propose this repair).
gate=c          c: index of the healthy class. The classifier's evidence for a lesion, log p(lesion) / p(healthy), is
                added to the logits of the mask where it is negative: "healthy" pushes the mask down, a doubtful class
                leaves it alone, and pixels the segmentation is very sure of can resist. Trained with the network; the
                segmentation loss is averaged over the mask before and after the gate, so that the decoder still learns
                to draw nothing by itself instead of leaving it to the classifier.
guided=True     the classifier reads the two deepest feature maps through the predicted mask, f * (1 + mask), as in the
                residual mask gating of MT-RWKV (Yang et al., Diagnostics 16(23):4000, 2026), re-implemented from the
                paper; the classification gradient into the mask is scaled by 0.1 as there.
diagnosis=...   "true" or "shuffled": the diagnosis-preserving loss of methods/diagnosis_reader.py is added to the
                segmentation loss. The reader has to be set with set_reader() before training."""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cbam import CBAM
from .diagnosis_reader import reading_loss

REFINED = (2, 3, 4, 5)  # encoder blocks 3-6: strides 4, 8, 16 and the bottleneck (32)
ALPHA_0, BETA, ALPHA_MIN, ALPHA_MAX = 0.5, 0.9, 0.05, 0.95
EPS = 1e-6
GUIDED = (4, 5)  # strides 16 and 32
MASK_GRAD = 0.1
DIAGNOSIS_W = 0.5


def seg_loss(logit, m, batch_dice=False):
    """Eqs. 9-11, Dice averaged over the images, or one Dice over the batch."""
    q, dims = torch.sigmoid(logit), (0, 1, 2, 3) if batch_dice else (1, 2, 3)
    dice = 1 - (2 * (q * m).sum(dims) + EPS) / (q.sum(dims) + m.sum(dims) + EPS)
    return 0.5 * F.binary_cross_entropy_with_logits(logit, m) + 0.5 * dice.mean()


def adapted_mcc(logit):
    """Eqs. 14-18. The entropy weights carry no gradient, as in the official MCC code."""
    log_p = F.log_softmax(logit, 1)
    p = log_p.exp()
    w = 1 + torch.exp((p * log_p).sum(1).detach())
    w = w / w.sum() * p.shape[0]
    r = p.t() @ (w[:, None] * p)
    r = r / (r.sum(1, keepdim=True) + EPS)
    return (r.sum() - r.trace()) / p.shape[1]


class DynUNet(nn.Module):
    def __init__(self, n_cls, pretrained=True, tasks=("seg", "clf"), guided=False, diagnosis=None,
                 batch_dice=False, gate=None):
        super().__init__()
        self.tasks, self.guided, self.diagnosis, self._reader = tuple(tasks), guided, diagnosis, []
        self.batch_dice, self.gate = batch_dice, gate
        self.net = smp.Unet("efficientnet-b4", encoder_weights="imagenet" if pretrained else None, in_channels=1, classes=1)
        ch = self.net.encoder.out_channels
        self.cbam = nn.ModuleList([CBAM(ch[i]) for i in REFINED])
        self.clf_head = nn.Sequential(nn.Linear(sum(ch[i] for i in GUIDED) if guided else ch[-1], 256), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(256, n_cls))
        self.theta = nn.Parameter(torch.zeros(2))  # log-variances (segmentation, classification)
        self.register_buffer("alpha", torch.tensor(ALPHA_0))

    def set_reader(self, reader):
        self._reader = [reader]  # in a list: neither trained, counted nor saved with the network

    def pooled(self, f, s):
        """The features the classifier sees."""
        if not self.guided:
            return f[-1].mean((2, 3))
        p = torch.sigmoid(s)
        p = MASK_GRAD * p + (1 - MASK_GRAD) * p.detach()
        return torch.cat([(f[i] * (1 + F.adaptive_avg_pool2d(p, f[i].shape[-2:]))).mean((2, 3)) for i in GUIDED], 1)

    def forward(self, x):
        rgb = x
        x = x.mean(1, keepdim=True) / 127.5 - 1  # RGB in [0, 255] -> one channel in [-1, 1]
        f = list(self.net.encoder(x))
        for i, c in zip(REFINED, self.cbam):
            f[i] = c(f[i])
        s = self.net.segmentation_head(self.net.decoder(f)).float()
        c = self.clf_head(self.pooled(f, s)).float()
        raw = s
        if self.gate is not None:
            others = [k for k in range(c.shape[1]) if k != self.gate]
            evidence = torch.logsumexp(c[:, others], 1) - c[:, self.gate]
            s = s + evidence.clamp(max=0)[:, None, None, None]
        # an untrained head gives an empty mask or uniform probabilities, as in STLClf and STLSeg
        seg = torch.sigmoid(s) if "seg" in self.tasks else torch.zeros_like(s)
        clf = torch.softmax(c if "clf" in self.tasks else torch.zeros_like(c), 1)
        out = {"seg": seg, "clf": clf, "seg_logit": s, "clf_logit": c}
        if self.gate is not None:
            out["seg_logit_raw"] = raw
        return {**out, "image": rgb} if self.diagnosis else out

    def clf_loss(self, o, y):
        """Eq. 19. Advances the EMA mixing coefficient alpha: call once per training step."""
        ce, mcc = F.cross_entropy(o["clf_logit"], y), adapted_mcc(o["clf_logit"])
        with torch.no_grad():  # Eqs. 20-21
            self.alpha.copy_((BETA * self.alpha + (1 - BETA) * ce / (ce + mcc + EPS)).clamp(ALPHA_MIN, ALPHA_MAX))
        return self.alpha * ce + (1 - self.alpha) * mcc

    @torch.no_grad()
    def monitor(self):
        """The automatic weights, for the training history."""
        w = torch.exp(-self.theta)
        return {"weight seg": float(w[0]), "weight clf": float(w[1]), "alpha": float(self.alpha)}

    def shared_parameters(self):
        """(name, parameter) of the layers both tasks run through: the encoder and the CBAM of the maps the
        classifier reads."""
        return [("encoder." + n, p) for n, p in self.net.encoder.named_parameters()] + \
               [("cbam." + n, p) for c in self.cbam[-2 if self.guided else -1:] for n, p in c.named_parameters()]

    def loss(self, o, m, y):
        """Eq. 23, or the loss of the one task."""
        if self.tasks == ("seg",):
            return seg_loss(o["seg_logit"], m, self.batch_dice)
        if self.tasks == ("clf",):
            return self.clf_loss(o, y)
        return sum(self.task_losses(o, m, y))

    def task_losses(self, o, m, y):
        """The two terms of Eq. 23, each with its uncertainty weight. Their sum is the loss of DynU-Net."""
        ls = seg_loss(o["seg_logit"], m, self.batch_dice)
        if self.gate is not None:
            ls = 0.5 * (ls + seg_loss(o["seg_logit_raw"], m, self.batch_dice))
        if self.diagnosis:
            ls = ls + DIAGNOSIS_W * reading_loss(self._reader[0], o["image"], torch.sigmoid(o["seg_logit"]), m)
        losses = ls, self.clf_loss(o, y)
        return tuple(torch.exp(-t) * l + 0.5 * t for t, l in zip(self.theta.unbind(), losses))
