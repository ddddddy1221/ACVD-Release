from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class Comparison:
    x: torch.Tensor
    base: torch.Tensor
    sign: torch.Tensor
    weight: torch.Tensor

    @classmethod
    def from_pair(cls, features, logits, pair, n_left):
        n_right = len(features) - n_left
        if min(n_left, n_right) <= 0:
            raise ValueError("A comparison needs examples of both classes")
        i, j = pair
        base = logits[:, i].double() - logits[:, j].double()
        sign = torch.ones_like(base)
        sign[n_left:] = -1
        weight = torch.full_like(base, 0.5 / n_left)
        weight[n_left:] = 0.5 / n_right
        return cls(features.double(), base, sign, weight)

    def loss(self, w):
        return self.weight @ F.softplus(-self.sign * (self.base + self.x @ w))

    def fit_source(self, dictionary, penalty=0.1):
        m = dictionary.shape[1]
        q = penalty * torch.eye(m, dtype=torch.float64, device=dictionary.device)
        return _fit(self, self.x @ dictionary, q, dictionary.new_zeros(m))

    def fit_target(self, dictionary, prior, shared=0.1, private=1.0):
        eye = torch.eye(len(dictionary), dtype=torch.float64, device=dictionary.device)
        q = private * eye + (shared - private) * (dictionary @ dictionary.T)
        return _fit(self, self.x, q, dictionary @ prior.double())


def _fit(data, x, q, center):
    signed = -data.sign[:, None] * x
    offset = -data.sign * data.base

    def objective(w):
        diff = w - center
        return data.weight @ F.softplus(offset + signed @ w) + 0.5 * (diff @ q @ diff)

    def gradient(w):
        prob = torch.sigmoid(offset + signed @ w)
        grad = signed.T @ (data.weight * prob) + q @ (w - center)
        return grad, prob

    with torch.no_grad():
        w = center.detach().clone()
        for step in range(51):
            grad, prob = gradient(w)
            residual = grad.abs().max().item()
            if not torch.isfinite(grad).all():
                raise FloatingPointError("Nonfinite ACVD fit gradient")
            curvature = data.weight * prob * (1 - prob)
            hessian = q + signed.T @ (curvature[:, None] * signed)
            chol = torch.linalg.cholesky(hessian)
            if residual <= 1e-8:
                break
            if step == 50:
                raise RuntimeError(f"Newton fit failed: gradient infinity norm {residual:g}")
            direction = -torch.cholesky_solve(grad[:, None], chol).flatten()
            value = objective(w)
            rounding = 4 * torch.finfo(w.dtype).eps * max(1., abs(value.item()))
            slope = 1e-4 * (grad @ direction)
            for trial in range(50):
                scale = 0.5 ** trial
                candidate = w + scale * direction
                if objective(candidate) <= value + scale * slope + rounding:
                    w = candidate
                    break
            else:
                raise RuntimeError(f"Armijo search failed: gradient infinity norm {residual:g}")

    if not torch.is_grad_enabled():
        return w
    g, _ = gradient(w)
    return w - torch.cholesky_solve((g - g.detach())[:, None], chol).flatten()
