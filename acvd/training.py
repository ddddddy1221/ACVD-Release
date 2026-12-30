from itertools import combinations
import random

import torch
from torch.nn import functional as F

from .inference import candidates, refine_log_probs
from .model import compose
from .solver import Comparison


def pair_rows(pair, split):
    i, j = pair
    return split[i] + split[j]


@torch.no_grad()
def replacement_labels(support, query, dictionary, prior, coefficients, proposals):
    baseline = query.loss(support.fit_target(dictionary, prior))
    gains = []
    for source, coordinate in proposals:
        changed = prior.clone()
        changed[coordinate] = coefficients[source, coordinate]
        gains.append(baseline - query.loss(support.fit_target(dictionary, changed)))
    return torch.stack(gains)


class FitSession:

    def __init__(self, model, episodes, support, rng, deployment=False):
        self.model = model
        self.episodes = episodes
        self.bank = episodes.bank
        self.support = support
        self.rng = rng
        self.deployment = deployment
        self.dictionary = model.dictionary()
        self.device = self.dictionary.device
        self.contexts = {}
        self.sources = {}
        self.source_losses = []
        self.fits = {}
        self.utility_loss = self.dictionary.new_zeros(())
        self.proposals = 0
        self.borrowed = 0.

    def relation(self, pair, source=False):
        family = self.episodes.mapping[pair[0]]
        key = (source, family)
        if key not in self.contexts:
            split = self.episodes.source_support if source else self.support
            self.contexts[key] = {
                c: self.model.prototype(self.bank.grids[split[c]].to(self.device))
                for c in self.episodes.families[family]
            }
        return self.model.relation(pair, self.contexts[key])

    def comparison(self, pair, split, relation):
        ids = pair_rows(pair, split)
        phi = self.model.phi(self.model.tokens(self.bank.grids[ids].to(self.device)), relation)
        return Comparison.from_pair(phi, self.bank.logits[ids].to(self.device), pair, len(split[pair[0]]))

    def source(self, pair):
        if pair not in self.sources:
            relation, descriptor = self.relation(pair, source=True)
            support = self.comparison(pair, self.episodes.source_support, relation)
            c = support.fit_source(self.dictionary)
            self.sources[pair] = (descriptor, c)
            if not self.deployment:
                query = self.comparison(pair, self.episodes.source_query, relation)
                self.source_losses.append(query.loss(self.dictionary @ c))
        return self.sources[pair]

    def target(self, pair, excluded, query=None):
        relation, descriptor = self.relation(pair)
        support = self.comparison(pair, self.support, relation)
        original = self.model.prior(descriptor).double()
        prior = original
        if query is not None:
            heldout = self.comparison(pair, query, relation)
        retrieved = self.episodes.retrieve(pair, self.support, excluded, self.rng)
        if retrieved:
            desc, coeff = zip(*(self.source(s) for s in retrieved))
            coeff = torch.stack(coeff)
            counts = [len(self.support[c]) for c in pair]
            scores = self.model.utility_scores(descriptor, torch.stack(desc), original, coeff, counts)
            if query is not None:
                self.proposals = min(8, scores.numel())
                indices = self.rng.sample(range(scores.numel()), self.proposals)
                proposals = [divmod(k, scores.size(1)) for k in indices]
                utility = replacement_labels(support, heldout, self.dictionary, original, coeff, proposals)
                self.utility_loss = F.smooth_l1_loss(scores.flatten()[indices], utility, beta=0.02)
            prior = compose(original, coeff, scores)
            self.borrowed += (scores.detach().max(0).values > 0).double().mean().item()
        w = support.fit_target(self.dictionary, prior)
        self.fits[pair] = (relation, w.float() if self.deployment else w)
        if query is not None:
            return heldout.loss(w), heldout.weight


def episode_loss(model, episodes, confidence):
    pair, support, query = episodes.draw()
    session = FitSession(model, episodes, support, episodes.rng)
    rows = pair_rows(pair, query)
    bank = episodes.bank
    choices = candidates(bank.logits[rows], bank.basic[rows], episodes.mapping, confidence)
    if bank.partial:
        choices = [cs if cs and cs[0] in episodes.rows else () for cs in choices]
    active = {edge for group in choices for edge in combinations(group, 2)}
    excluded = {episodes.mapping[i] for i, _ in active | {pair}}
    meta, weights = session.target(pair, excluded, query)
    for edge in sorted(active - {pair}):
        session.target(edge, excluded)

    logp = refine_log_probs(model, model.tokens(bank.grids[rows].to(session.device)),
                            bank.logits[rows].to(session.device),
                            choices, session.fits)
    cls = -(weights @ logp.gather(1, bank.labels[rows, None].to(session.device)).flatten())
    src = (torch.stack(session.source_losses).mean() if session.source_losses
           else cls.new_zeros(()))
    losses = dict(cls=cls, meta=meta, src=src, utility=session.utility_loss,
                  orth=model.orthogonal_penalty())
    loss = cls + 0.5 * (meta + src + losses["utility"]) + 0.01 * losses["orth"]
    metrics = {k: val.detach().item() for k, val in losses.items()}
    metrics.update(loss=loss.detach().item(), open_fraction=sum(map(bool, choices)) / len(rows),
                   targets=len(session.fits), sources=len(session.sources), proposals=session.proposals,
                   borrowed_fraction=session.borrowed / len(session.fits))
    return loss, metrics


def update(model, optimizer, episodes, confidence, batch=4):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    means = {}
    for _ in range(batch):
        loss, metrics = episode_loss(model, episodes, confidence)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite episode loss")
        (loss / batch).backward()
        for key, value in metrics.items():
            means[key] = means.get(key, 0.) + value / batch
    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise FloatingPointError("Nonfinite ACVD gradient")
    optimizer.step()
    return means


@torch.no_grad()
def fit_cache(model, episodes, confidence):
    model.eval()
    session = FitSession(model, episodes, episodes.deployment, random.Random(episodes.deploy_seed),
                         deployment=True)
    for pair in episodes.pairs:
        session.target(pair, {episodes.mapping[pair[0]]})
    return {"fits": session.fits, "mapping": episodes.mapping, "confidence": confidence,
            "smoke_classes": sorted(episodes.rows) if episodes.bank.partial else None,
            "borrowed_fraction": session.borrowed / max(len(session.fits), 1)}
