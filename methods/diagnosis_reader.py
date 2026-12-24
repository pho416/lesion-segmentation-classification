"""Diagnosis-preserving loss for the segmentation: the predicted mask must tell a reader the same as the true mask.

The reader is a small classifier that sees a lesion only through a mask: the mask, the image inside it and a ring
around it. It is trained once per seed on the TRUE masks of the training set, then frozen. While the network trains,
the reader reads the image with the true and with the predicted mask; the loss is the squared distance between the two
readings (its last features), scaled so that the readings of two random training images are at distance 1. Losing the part of the outline that carries the diagnosis, or drawing a lesion on a
healthy image, changes the reading even where Dice hardly moves. The reader is not part of the network: no cost at
test time.

shuffled=True is the control: the classes are permuted among the lesion images before the reader is trained, so it
still depends on masks but knows no diagnosis. If it helps as much, the gain does not come from the diagnosis."""
import os

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from btinet.protocol import BATCH, CUDA, DEV, amp

BACKBONE, EPOCHS, LR = "resnet18", 12, 3e-4
RING = 15  # width in pixels of the surroundings the reader sees


class Reader(nn.Module):
    def __init__(self, n_cls, pretrained=True):
        super().__init__()
        self.net = timm.create_model(BACKBONE, pretrained=pretrained, in_chans=7, num_classes=n_cls)
        self.register_buffer("spread", torch.ones(()))  # mean squared distance between the readings of two images

    def features(self, x, m):
        """x: RGB in [0, 255]; m: mask in [0, 1], hard or soft, B x 1 x H x W."""
        x = x / 255
        k = 2 * RING + 1  # a square maximum, taken along the rows and then along the columns
        ring = F.max_pool2d(F.max_pool2d(m, (1, k), 1, (0, RING)), (k, 1), 1, (RING, 0)) - m
        return self.net.forward_head(self.net.forward_features(torch.cat([m, x * m, x * ring], 1)), pre_logits=True)

    def forward(self, x, m):
        return self.net.get_classifier()(self.features(x, m))


def reading_loss(reader, x, m_pred, m_true):
    with amp():
        with torch.no_grad():
            a = reader.features(x, m_true)
        b = reader.features(x, m_pred)
    # not the cosine: the reading of an empty mask can be close to zero, where the cosine has no useful gradient
    return (b.float() - a.float()).square().sum(1).mean() / reader.spread


def shuffled_labels(Y, M, source, seed):
    """Permutes the classes among the lesion images; the copies of one image (same source) keep one common label."""
    y, src, lesion = Y.cpu().numpy(), np.asarray(source), M.flatten(1).any(1).cpu().numpy()
    ids = np.unique(src[lesion])
    first = {s: y[np.flatnonzero(src == s)[0]] for s in ids}
    new = dict(zip(ids, np.random.RandomState(seed).permutation([first[s] for s in ids])))
    return torch.as_tensor([new.get(s, c) for s, c in zip(src, y)], device=Y.device)


def train_reader(X, M, Y, n_cls, seed, pretrained=True, epochs=EPOCHS):
    """X, M, Y: the training set of protocol.training_set. The global random state is left as it was."""
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if CUDA else []):
        torch.manual_seed(seed)
        r = Reader(n_cls, pretrained).to(DEV)
        opt = torch.optim.AdamW(r.parameters(), lr=LR, weight_decay=1e-2)
        n = max(1, len(X) // BATCH)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=n * epochs)
        weight = 1 / torch.bincount(Y, minlength=n_cls).clamp_min(1).float()
        weight = weight / weight[Y].mean()
        for _ in range(epochs):
            r.train()
            order = torch.randperm(len(X), device=DEV)
            for b in range(n):
                i = order[b * BATCH:(b + 1) * BATCH]
                x, m = X[i].permute(0, 3, 1, 2).float(), M[i][:, None].float()
                if b % 2:  # soft edges, like those of a predicted mask; 3 x 3 pixels, far too little to smooth an outline
                    m = F.avg_pool2d(m, 3, 1, 1, count_include_pad=False)
                with amp():
                    out = r(x, m)
                loss = F.cross_entropy(out.float(), Y[i], weight=weight, label_smoothing=0.1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
    r.eval().requires_grad_(False)
    with torch.no_grad(), amp():
        a = torch.cat([r.features(X[i:i + BATCH].permute(0, 3, 1, 2).float(), M[i:i + BATCH][:, None].float())
                       for i in range(0, len(X), BATCH)]).float()
    r.spread.fill_(2 * a.var(0, unbiased=False).sum().clamp_min(1e-6))
    return r


def get_reader(path, X, M, Y, n_cls, seed, source=None):
    """Loads the reader of this data set and seed, or trains it and saves it, so that every variant uses the same one.
    source: the image each training sample was made from; given for the shuffled control only."""
    if os.path.isfile(path):
        r = Reader(n_cls, pretrained=False).to(DEV)
        r.load_state_dict(torch.load(path, map_location=DEV))
        return r.eval().requires_grad_(False)
    r = train_reader(X, M, Y if source is None else shuffled_labels(Y, M, source, seed), n_cls, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({k: v.cpu() for k, v in r.state_dict().items()}, path + ".tmp")
    os.replace(path + ".tmp", path)
    return r


@torch.no_grad()
def reader_accuracy(r, X, M, Y, batch=32):
    """Balanced accuracy (%) on X (N x 3 x H x W) read through the masks M (N x 1 x H x W)."""
    p = torch.cat([r(X[i:i + batch].float(), M[i:i + batch].float()).argmax(1) for i in range(0, len(X), batch)])
    return 100 * float(np.mean([(p[Y == c] == c).float().mean().item() for c in Y.unique()]))
