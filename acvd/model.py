import math

import torch
from torch import nn
from torch.nn import functional as F


def normalize(x):
    return F.normalize(x, dim=-1, eps=1e-12)


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


def compose(prior, coefficients, scores, tau=0.02):
    if not len(scores):
        return prior
    positive = scores.relu()
    peak = positive.max(dim=0).values
    amount = peak / (tau + peak)
    total = positive.sum(0)
    shares = positive / torch.where(total > 0, total, torch.ones_like(total))
    return (1 - amount) * prior + amount * (shares * coefficients).sum(0)


class ACVD(nn.Module):
    def __init__(self, channels, experts, dim=128, coordinates=32):
        super().__init__()
        if not 0 < coordinates <= dim:
            raise ValueError("Need 0 < coordinates <= dim")
        self.project = nn.Linear(channels, dim)
        self.expert = nn.Parameter(torch.randn(experts, 1, dim) * 0.02)
        self.position = nn.Parameter(torch.randn(1, 16, dim) * 0.02)
        self.attention = mlp(3 * dim, dim, 1)
        self.descriptor = mlp(3 * dim, dim, dim)
        self.compare = mlp(5 * dim, dim, dim)
        self.prior = mlp(dim, dim, coordinates)
        self.coord = nn.Embedding(coordinates, 16)
        self.utility = mlp(2 * dim + 16 + 4, dim, 1)
        nn.init.zeros_(self.utility[-1].weight)
        nn.init.zeros_(self.utility[-1].bias)
        self.V = nn.Parameter(nn.init.orthogonal_(torch.empty(dim, coordinates)))

    def dictionary(self):
        v = self.V.double()
        with torch.no_grad():
            s = torch.linalg.svdvals(v)
            if s[-1] <= 1e-10 * s[0].clamp_min(1):
                raise ValueError("ACVD dictionary lost column rank")
        q, r = torch.linalg.qr(v, mode="reduced")
        return q * r.diagonal().sign()

    def orthogonal_penalty(self):
        v = self.V.double()
        m = v.size(1)
        return (v.T @ v - torch.eye(m, device=v.device)).square().sum() / m

    def tokens(self, grids):
        return (self.project(grids) + self.expert + self.position).flatten(1, 2)

    def prototype(self, grids):
        features = normalize(self.project(grids.mean(dim=(1, 2))))
        return normalize(features.mean(0))

    def relation(self, pair, prototypes):
        left, right = (prototypes[c] for c in pair)
        family = torch.stack(list(prototypes.values()))
        u, v = (left + right) / 2, (left - right).abs()
        context = torch.cat((u.expand_as(family), v.expand_as(family), family), dim=1)
        gamma = (self.attention(context).softmax(dim=0) * family).sum(0)
        relation = torch.stack([left, right, u, v, gamma])
        return relation, normalize(self.descriptor(relation[2:].flatten()))

    def phi(self, tokens, relation):
        attention = (relation[:2] @ tokens.transpose(-1, -2)).softmax(-1)
        response = attention @ tokens
        context = relation[2:].flatten().expand(len(tokens), 2, -1)
        h = normalize(self.compare(torch.cat(
            (response, relation[:2].expand(len(tokens), -1, -1), context), dim=-1)))
        return h[:, 0] - h[:, 1]

    def utility_scores(self, target, sources, prior, coefficients, counts):
        n, m = coefficients.shape
        evidence = target.new_tensor([math.log1p(c) / math.log(17) for c in sorted(counts)])
        inputs = torch.cat([
            target.expand(n, m, -1), sources[:, None, :].expand(n, m, -1),
            self.coord.weight.expand(n, -1, -1),
            prior.to(target).expand(n, m).unsqueeze(-1), coefficients.to(target).unsqueeze(-1),
            evidence.expand(n, m, -1),
        ], dim=-1)
        return self.utility(inputs).squeeze(-1).double()
