"""PCGrad (Yu et al., NeurIPS 2020) and CAGrad (Liu et al., NeurIPS 2021): instead of adding the gradients of the tasks
on the shared layers, combine them so that one task does less harm to the other.

The combination weights come from TorchJD (MIT licence, https://github.com/SimplexLab/TorchJD). They act on the shared
layers only; a layer used by one task keeps its ordinary gradient. The gradients are those of the weighted task losses,
so that with weights of 1 the update is exactly the one of the summed loss."""
import torch

CAGRAD_C = 0.4  # value of the official NYUv2 and Cityscapes scripts (https://github.com/Cranial-XIX/CAGrad)


def pcgrad():
    from torchjd.aggregation import PCGradWeighting
    return PCGradWeighting()


def cagrad(c=CAGRAD_C):
    from torchjd.aggregation import CAGradWeighting
    weighting = CAGradWeighting(c=c)
    # TorchJD returns the scale of the mean gradient; the official code divides by 1 + c^2 and goes back to the sum
    return lambda gramian: weighting(gramian) * len(gramian) / (1 + c ** 2)


RULES = {"pcgrad": pcgrad, "cagrad": cagrad}


class CombinedBackward:
    """Replaces loss.backward(): takes the losses of the tasks, writes .grad and returns the total loss."""

    def __init__(self, model, rule):
        self.weighting = RULES[rule]() if isinstance(rule, str) else rule
        self.shared = [p for _, p in model.shared_parameters() if p.requires_grad]
        ids = {id(p) for p in self.shared}
        self.own = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
        # one backward pass per task through the same graph: compiled code must not reuse the saved buffers
        config = getattr(getattr(torch, "_functorch", None), "config", None)
        if hasattr(config, "donated_buffer"):
            config.donated_buffer = False

    def __call__(self, losses):
        params, k = self.shared + self.own, len(self.shared)
        grads = [torch.autograd.grad(l, params, retain_graph=i < len(losses) - 1, allow_unused=True)
                 for i, l in enumerate(losses)]
        with torch.no_grad():
            n = len(losses)
            gram = torch.zeros(n, n, dtype=torch.float64, device=losses[0].device)
            for i in range(n):
                for j in range(i, n):
                    dots = [(a * b).sum(dtype=torch.float64) for a, b in zip(grads[i][:k], grads[j][:k])
                            if a is not None and b is not None]
                    gram[i, j] = gram[j, i] = torch.stack(dots).sum()
            # the weights do not depend on the scale; TorchJD takes very small gradients for zero
            w = self.weighting(gram / gram.trace().clamp_min(1e-30)).tolist()
            for i, p in enumerate(params):
                parts = [(w[t] if i < k else 1.0, g[i]) for t, g in enumerate(grads) if g[i] is not None]
                p.grad = sum(c * g for c, g in parts) if parts else None
        return torch.stack([l.detach() for l in losses]).sum()
