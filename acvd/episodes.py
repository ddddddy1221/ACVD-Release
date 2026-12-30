from dataclasses import dataclass
from itertools import combinations
import random

import torch

from .model import normalize


@dataclass
class Bank:
    grids: torch.Tensor
    logits: torch.Tensor
    basic: torch.Tensor
    labels: torch.Tensor
    partial: bool = False

    def __post_init__(self):
        for x in (self.grids, self.logits, self.basic):
            if x.requires_grad or len(x) != len(self.labels):
                raise ValueError("Expected finite frozen features and logits, one per training label")


def descriptor(pair, prototypes):
    a, b = (prototypes[c] for c in pair)
    return normalize(torch.cat(((a + b) * 0.5, (a - b).abs())))


class Episodes:
    def __init__(self, bank, mapping, seed):
        self.bank = bank
        self.mapping = list(mapping)
        self.rng = random.Random(seed)
        self.families = {}
        self.rows = {c: [] for c in range(len(mapping))}
        if len(mapping) != bank.logits.size(1) or set(mapping) != set(range(bank.basic.size(1))):
            raise ValueError("Taxonomy does not match the frozen heads")
        for i, y in enumerate(bank.labels.tolist()):
            self.rows[y].append(i)
        if not bank.partial and any(not rows for rows in self.rows.values()):
            raise ValueError("Every class must have at least one training image")
        self.rows = {c: rows for c, rows in self.rows.items() if rows}
        for c in self.rows:
            self.families.setdefault(mapping[c], []).append(c)
        for f, classes in self.families.items():
            if len(classes) != self.mapping.count(f):
                raise ValueError("Partial banks must contain complete families")

        self.eligible = {}
        self.sources = []
        self.pairs = []
        for family, classes in self.families.items():
            aux = [c for c in classes if len(self.rows[c]) >= 2]
            if len(aux) >= 2:
                self.eligible[family] = list(combinations(aux, 2))
            source = [c for c in classes if len(self.rows[c]) >= 16]
            self.sources.extend(combinations(source, 2))
            self.pairs.extend(combinations(classes, 2))
        self.sources.sort()
        self.pairs.sort()

        fixed = {c: self.rng.sample(ids, min(16, len(ids))) for c, ids in self.rows.items()}
        self.source_support = {c: ids[:8] for c, ids in fixed.items()}
        self.source_query = {c: ids[8:] for c, ids in fixed.items()}
        self.deployment = {c: self.rng.sample(ids, min(16, len(ids))) for c, ids in self.rows.items()}
        self.deploy_seed = seed + 1
        self.raw = torch.empty(len(bank.labels), bank.grids.size(-1))
        for i in range(0, len(bank.labels), 256):
            self.raw[i:i+256] = normalize(bank.grids[i:i+256].mean((1, 2))).cpu()
        prototypes = {c: normalize(self.raw[ids].mean(0)) for c, ids in self.source_support.items()}
        self.source_features = (torch.stack([descriptor(s, prototypes) for s in self.sources])
                                if self.sources else None)

    def draw(self):
        if not self.eligible:
            raise ValueError("No family has two classes with disjoint support and query images")
        family = self.rng.choice(list(self.eligible))
        pair = self.rng.choice(self.eligible[family])
        cap = self.rng.choice((1, 2, 4, 8, 16))
        support, query = {}, {}
        for c, rows in self.rows.items():
            n = min(cap, max(1, len(rows) - 1))
            sampled = self.rng.sample(rows, min(n + 8, len(rows)) if c in pair else n)
            support[c] = sampled[:n]
            if c in pair:
                query[c] = sampled[n:]
        return pair, support, query

    def retrieve(self, pair, support, exclude, rng):
        allowed = [k for k, (i, _) in enumerate(self.sources) if self.mapping[i] not in exclude]
        if len(allowed) > 8:
            prototypes = {c: normalize(self.raw[support[c]].mean(0)) for c in pair}
            similarity = (self.source_features @ descriptor(pair, prototypes)).tolist()
            ranked = sorted(allowed, key=lambda k: -similarity[k])
            allowed = sorted(ranked[:4] + rng.sample(ranked[4:], 4))
        return [self.sources[k] for k in allowed]
