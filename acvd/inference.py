from collections import defaultdict
from itertools import combinations
import math

import torch


@torch.no_grad()
def candidates(logits, basic, mapping, confidence=0.60, entropy=0.25):
    mapping = torch.as_tensor(mapping, device=logits.device)
    p = logits.double().softmax(-1)
    pi = basic.double().softmax(-1)
    conf, family = pi.max(-1)
    mass = torch.zeros_like(pi).scatter_add_(1, mapping.expand_as(p), p)
    agree = (mass.gather(1, family[:, None]).flatten() == mass.max(-1).values)
    eligible = agree & (conf >= confidence) & (mapping[p.argmax(-1)] == family)
    result = [()] * len(p)
    for f in family[eligible].unique():
        rows = (eligible & (family == f)).nonzero().flatten()
        ids = (mapping == f).nonzero().flatten()
        k = min(len(ids), 8)
        if k < 2:
            continue
        ranked = p[rows][:, ids].argsort(dim=1, descending=True, stable=True)[:, :k]
        top = ids[ranked]
        prob = p[rows].gather(1, top)
        total = prob.sum(-1, keepdim=True)
        q = prob / torch.where(total > 0, total, torch.ones_like(total))
        ent = -torch.special.xlogy(q, q).sum(-1) / math.log(k)
        keep = (ent >= entropy) & (total.flatten() > 0)
        for row, chosen in zip(rows[keep].tolist(), top[keep].sort(-1).values.tolist()):
            result[row] = tuple(chosen)
    return result


def project(residuals, k):
    i, j = torch.triu_indices(k, k, 1, device=residuals.device)
    delta = residuals.new_zeros((*residuals.shape[:-1], k))
    return delta.index_add(-1, i, residuals).index_add(-1, j, -residuals) / k


def refine_log_probs(model, tokens, logits, choices, fits):
    logp = logits.double().log_softmax(-1)
    groups = defaultdict(list)
    for row, classes in enumerate(choices):
        if len(classes) >= 2:
            groups[classes].append(row)
    result = logp.clone()
    for classes, rows in groups.items():
        row = torch.tensor(rows, device=logp.device)
        ids = torch.tensor(classes, device=logp.device)
        x = tokens[row]
        edges = []
        for pair in combinations(classes, 2):
            relation, w = fits[pair]
            edges.append(model.phi(x, relation).double() @ w.double())
        delta = project(torch.stack(edges, -1), len(classes))
        old = logp[row[:, None], ids]
        new = old + delta
        shift = new.logsumexp(-1, keepdim=True) - old.logsumexp(-1, keepdim=True)
        result[row[:, None], ids] = new - shift
    return result


@torch.no_grad()
def predict(model, cache, grids, logits, basic):
    choices = candidates(logits, basic, cache["mapping"], cache["confidence"])
    if cache.get("smoke_classes") is not None:
        choices = [cs if cs and cs[0] in cache["smoke_classes"] else () for cs in choices]
    logp = refine_log_probs(model, model.tokens(grids), logits, choices, cache["fits"])
    return logp.exp(), choices
