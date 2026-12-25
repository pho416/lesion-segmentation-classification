"""One answer instead of two: a plain U-Net proposes the most lesion-like region, a verifier decides what that region is,
and both the mask and the diagnosis of the image are read from that single decision. Built in three steps, so that the
effect of each can be measured:

v0  the frame: U-Net with a pretrained encoder, two separate outputs, cross-entropy plus BCE + Dice with fixed weights.
    Against DynU-Net it has no CBAM, no MCC and no learned loss weights, and gives the encoder the RGB image normalised
    as in its pretraining.
v1  one output. p = (healthy, class 1, class 2, ...) are the verifier's probabilities, q = 1 - p(healthy), and m is the
    proposal scaled so that its highest pixel is exactly 1. The mask is q * m > 0.5; the image is healthy when
    q <= 0.5, otherwise it has the most probable lesion class. As max(q * m) = q, a healthy image always has an empty
    mask and any other image a non-empty one, by construction. Loss: -log p(true class), plus the mask loss on images
    with a lesion only, as for the "no object" queries of MaskFormer (Cheng et al., NeurIPS 2021): a healthy image is
    never compared with an empty mask, on which the Dice loss has no gradient.
v2  as v1, and the verifier reads the proposed region (the part of m above 0.5) and the ring around it instead of the whole map.

The three verifiers have the same inputs and the same size. In v0 and v1 the region and the ring are replaced by the
plain average of the same maps, so v2 differs from v1 only in where the verifier looks.

Encoders: EfficientNet-B4, ResNet-50 and ConvNeXt-Tiny, all pretrained on ImageNet-1k, and ConvNeXt-Tiny as pretrained by
DINOv3 (analysis/compare_encoders.py). v0 runs on every data set, v1 and v2 need a healthy class. mscf=True puts the residual block
with multi-scale context fusion of BTI-Net (btinet/model.py) where DynU-Net has CBAM: the three deepest skips and the
bottleneck.

Two options for the quick tests of "DynU-Net looks for dark regions" (analysis/quick_tests.py):
view="structure"   the network is not given the brightness, only structure(x): how strong the edges are, at two scales,
                   relative to those around them, and how much they share one direction. An image and its negative give
                   the same three maps.
shift="bright"     each training image gets a random gamma, gain and haze. shift="invert": also turned into
                   its negative one time in four. Test images are never changed."""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from btinet.model import BN_MOMENTUM, ResidualBlock

ENCODER = {"effb4": "efficientnet-b4", "resnet50": "resnet50", "convnext": "tu-convnext_tiny.fb_in1k",
           "convnext_dino": "tu-convnext_tiny.dinov3_lvd1689m"}  # the same network, other pretraining
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
REFINED = (2, 3, 4, 5)  # strides 4, 8, 16 and the bottleneck (32), as the CBAM of DynU-Net
FINE, DEEP = 2, 4  # the verifier reads decoder block 2 (counted from 0; stride 4) and encoder map 4 (stride 16)
RING = 9  # window of the ring in pixels of the stride-4 map: 4 of them, 16 pixels of the image, on each side
MASK_GRAD = 0.1  # share of the verifier's gradient that reaches the proposal, as in MT-RWKV
MASK_W = 1.0
EPS = 1e-6
SCALES, LOCAL = (1.0, 2.0), 10.0  # sigma in pixels: of the gradients, and of the neighbourhood they are compared with


def _gaussian(sigma, order, like):
    t = torch.arange(-int(3 * sigma + 0.5), int(3 * sigma + 0.5) + 1, dtype=like.dtype, device=like.device)
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return g if order == 0 else -t / sigma ** 2 * g


def _filter(x, sigma, dy=0, dx=0):
    """Gaussian smoothing, or its derivative, with reflected borders."""
    ky, kx = _gaussian(sigma, dy, x), _gaussian(sigma, dx, x)
    p = len(kx) // 2
    x = F.conv2d(F.pad(x, (p, p, 0, 0), mode="reflect"), kx.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, p, p), mode="reflect"), ky.view(1, 1, -1, 1))


def structure(x):
    """RGB in [0, 255] -> three maps with mean 0 and deviation 1. The gradients are those of MTL-OCA (Gaussian
    derivatives), here divided by their local strength: speckle is weaker where the image is dark, so without the
    division the brightness could be read from them."""
    g, maps = x.mean(1, keepdim=True) / 255, []
    for sigma in SCALES:
        gx, gy = _filter(g, sigma, dx=1), _filter(g, sigma, dy=1)
        e = gx ** 2 + gy ** 2
        around = _filter(e, LOCAL)
        maps.append(torch.sqrt(e / (around + 0.01 * e.mean((2, 3), keepdim=True) + 1e-12) + 1e-6))
    xx, yy, xy = (_filter(v, 2 * SCALES[1]) for v in (gx * gx, gy * gy, gx * gy))
    maps.append(torch.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 0.01 * e.mean((2, 3), keepdim=True) + 1e-12))
    m = torch.cat(maps, 1)
    return (m - m.mean((2, 3), keepdim=True)) / (m.std((2, 3), keepdim=True) + 1e-6)


def shift_brightness(x, invert):
    """x in [0, 255]; one random draw per image. Gamma 0.5 to 2, gain 0.7 to 1.4 and haze up to 0.15: nothing is cut off at
    black, so the inside of dark lesions keeps its texture. A random contrast around the mean would erase it."""
    u = torch.rand(5, x.shape[0], 1, 1, 1, device=x.device)
    haze = 0.15 * u[2]
    v = (x / 255).clamp(1e-4, 1) ** torch.exp((2 * u[0] - 1) * 0.7) * torch.exp((2 * u[1] - 1) * 0.35)
    v = torch.where(u[3] < 0.8, haze + (1 - haze) * v, x / 255).clamp(0, 1)  # one image in five stays as it is
    if invert:
        v = torch.where(u[4] < 0.25, 1 - v, v)
    return v * 255


def mask_loss(logit, m):
    """Per-image BCE + Dice; its mean is the segmentation loss of DynU-Net."""
    q, dims = torch.sigmoid(logit), (1, 2, 3)
    dice = 1 - (2 * (q * m).sum(dims) + EPS) / (q.sum(dims) + m.sum(dims) + EPS)
    return 0.5 * F.binary_cross_entropy_with_logits(logit, m, reduction="none").mean(dims) + 0.5 * dice


def proposal(logit):
    """sigmoid(logit) divided by its highest value in the image, which becomes exactly 1."""
    z = F.logsigmoid(logit)
    return torch.exp(z - z.amax((2, 3), keepdim=True))


def pool(f, w):
    """Average of f with the weights w >= 0."""
    return (f * w).sum((2, 3)) / (w.sum((2, 3)) + EPS)


class OneOutput(nn.Module):
    def __init__(self, n_cls, pretrained=True, version=2, encoder="effb4", mscf=False, healthy=0, view="image",
                 shift=None):
        super().__init__()
        self.version, self.healthy, self.view, self.shift = version, healthy, view, shift
        self.net = smp.Unet(ENCODER[encoder], encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=1)
        ch = self.net.encoder.out_channels
        self.context = nn.ModuleList([ResidualBlock(ch[i], ch[i], attention=False, mscf=True) for i in REFINED]) if mscf else None
        if mscf:
            for b in self.context.modules():  # as BTINet does with these blocks
                if isinstance(b, nn.BatchNorm2d):
                    b.momentum = BN_MOMENTUM
        fine = self.net.decoder.blocks[FINE].conv2[0].out_channels
        self.verifier = nn.Sequential(nn.Linear(2 * (fine + ch[DEEP]) + ch[-1], 256), nn.ReLU(inplace=True),
                                      nn.Dropout(0.5), nn.Linear(256, n_cls))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255)

    def decode(self, f):
        """UnetDecoder.forward, which also returns the map of stride 4."""
        dec, fine = self.net.decoder, None
        x = dec.center(f[-1])
        for i, block in enumerate(dec.blocks):
            height, width = f[-2 - i].shape[-2:]
            x = block(x, height, width, skip_connection=f[-2 - i] if i < len(f) - 2 else None)
            if i == FINE:
                fine = x
        return x, fine

    def evidence(self, s, fine, deep, last):
        """What the verifier reads: region and ring on the two maps, and the whole bottleneck."""
        if self.version < 2:
            whole = torch.cat([fine.mean((2, 3)), deep.mean((2, 3))], 1)
            return torch.cat([whole, whole, last.mean((2, 3))], 1)
        # only what would be drawn, m > 0.5: a faint background covers so many pixels that it would swamp a small lesion
        m = 2 * F.relu(proposal(s) - 0.5)
        m = MASK_GRAD * m + (1 - MASK_GRAD) * m.detach()
        m = F.adaptive_avg_pool2d(m, fine.shape[-2:])
        ring = F.max_pool2d(m, RING, 1, RING // 2) - m
        look = [torch.cat([pool(fine, w), pool(deep, F.adaptive_avg_pool2d(w, deep.shape[-2:]))], 1) for w in (m, ring)]
        return torch.cat([*look, last.mean((2, 3))], 1)

    def forward(self, x):
        if self.shift and self.training:
            x = shift_brightness(x, self.shift == "invert")
        if self.view == "structure":
            with torch.autocast(x.device.type, enabled=False):
                x = structure(x.float())
        else:
            x = (x - self.mean) / self.std
        f = list(self.net.encoder(x))
        if self.context is not None:
            for i, block in zip(REFINED, self.context):
                f[i] = block(f[i])
        y, fine = self.decode(f)
        s = self.net.segmentation_head(y)
        with torch.autocast(x.device.type, enabled=False):
            s = s.float()
            c = self.verifier(self.evidence(s, fine.float(), f[DEEP].float(), f[-1].float()))
            p = torch.softmax(c, 1)
            out = {"clf": p, "seg_logit": s, "clf_logit": c}
            if self.version == 0:
                return {**out, "seg": torch.sigmoid(s)}
            q = 1 - p[:, self.healthy]
            lesion = p.clone()
            lesion[:, self.healthy] = -1
            label = torch.where(q > 0.5, lesion.argmax(1), torch.full_like(q, self.healthy, dtype=torch.long))
            return {**out, "seg": q[:, None, None, None] * proposal(s), "label": label}

    def loss(self, o, m, y):
        lm = mask_loss(o["seg_logit"], m)
        if self.version > 0:
            lm = lm * (y != self.healthy)
        return (F.cross_entropy(o["clf_logit"], y, reduction="none") + MASK_W * lm).mean()
