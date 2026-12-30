import math
import random
import unittest
from unittest.mock import patch

import torch

from acvd.episodes import Bank, Episodes
from acvd.inference import candidates, predict, project, refine_log_probs
from acvd.model import ACVD, compose
from acvd.solver import Comparison
from acvd.training import episode_loss, fit_cache, replacement_labels, update


def toy_problem(classes=12, examples=16):
    mapping = [i // 3 for i in range(classes)]
    labels = torch.arange(classes).repeat_interleave(examples)
    logits = torch.zeros(len(labels), classes)
    logits[:, :3] = 4
    basic = torch.zeros(len(labels), classes // 3)
    basic[:, 0] = 4
    bank = Bank(torch.randn(len(labels), 2, 16, 6), logits, basic, labels)
    return ACVD(6, 2, dim=8, coordinates=3), Episodes(bank, mapping, seed=5)


class ACVDTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)

    def test_pair_symmetry_and_qr(self):
        model, episodes = toy_problem()
        prototypes = {c: model.prototype(episodes.bank.grids[episodes.deployment[c]]) for c in range(3)}
        ab, r = model.relation((0, 1), prototypes)
        ba, swapped = model.relation((1, 0), prototypes)
        x = model.tokens(episodes.bank.grids[:3])
        torch.testing.assert_close(r, swapped)
        phi = model.phi(x, ab)
        torch.testing.assert_close(phi, -model.phi(x, ba))
        self.assertTrue((phi.norm(dim=-1) <= 2).all())
        d = model.dictionary()
        torch.testing.assert_close(d.T @ d, torch.eye(3, dtype=torch.double))
        self.assertTrue(((d.T @ model.V.double()).diagonal() > 0).all())
        with torch.no_grad():
            model.V[:, 0].zero_()
        with self.assertRaises(ValueError):
            model.dictionary()

    def test_implicit_source_and_target_gradients(self):
        x = torch.randn(5, 4, dtype=torch.double, requires_grad=True)
        v = torch.randn(4, 2, dtype=torch.double, requires_grad=True)
        prior = torch.randn(2, dtype=torch.double, requires_grad=True)
        logits = torch.randn(5, 2, dtype=torch.double)

        def nested(features, basis, p):
            d = torch.linalg.qr(basis).Q
            data = Comparison.from_pair(features, logits, (0, 1), 2)
            c = data.fit_source(d)
            return data.fit_target(d, (c + p) / 2)

        self.assertTrue(torch.autograd.gradcheck(nested, (x, v, prior), eps=1e-5, atol=1e-5))

    def test_balanced_loss_and_detached_replacements(self):
        features = torch.randn(5, 4, dtype=torch.double, requires_grad=True)
        data = Comparison.from_pair(features, torch.zeros(5, 2), (0, 1), 1)
        self.assertAlmostEqual(data.weight[0].item(), .5)
        self.assertAlmostEqual(data.weight[1:].sum().item(), .5)
        d = torch.eye(4, dtype=torch.double)[:, :2]
        c = data.fit_source(d)
        prior = torch.randn(2, dtype=torch.double, requires_grad=True)
        query = Comparison.from_pair(features.flip(0), torch.zeros(5, 2), (0, 1), 3)
        values = replacement_labels(data, query, d, prior, c[None], [(0, 0)])
        self.assertFalse(values.requires_grad)
        other = torch.stack([c[0], prior[1]])
        expected = query.loss(data.fit_target(d, prior)) - query.loss(data.fit_target(d, other))
        torch.testing.assert_close(values[0], expected)

    def test_mixture(self):
        p = torch.tensor([1., 0., -1.])
        c = torch.tensor([[3., 4., 6.], [-2., 8., 4.]])
        scores = torch.tensor([[.02, .01, 0.], [-.05, .02, -.2]])
        torch.testing.assert_close(compose(p, c, scores), torch.tensor([2., 10. / 3., -1.]))
        torch.testing.assert_close(compose(p, c, torch.zeros_like(c)), p)
        torch.testing.assert_close(compose(p, c[:0], scores[:0]), p)

    def test_gate_and_projection(self):
        logits = torch.tensor([[2., 2., 1., 0.], [2., 1., 3., 0.], [9., 1., 0., 0.],
                               [2., 2., 1., 0.], [2., 0., 1.9, 1.9], [2., 2., 1., 0.]])
        basic = torch.tensor([[3., 0.], [3., 0.], [3., 0.], [0., 0.], [3., 0.], [.5, 0.]])
        self.assertEqual(candidates(logits, basic, [0, 0, 1, 1]),
                         [(0, 1), (), (), (), (), (0, 1)])
        self.assertFalse(candidates(logits, basic, [0, 0, 1, 1], .7)[-1])
        self.assertFalse(candidates(logits[:1], basic[:1], [0, 1, 1, 1])[0])
        self.assertEqual(candidates(torch.zeros(1, 10), torch.ones(1, 1), [0] * 10)[0],
                         tuple(range(8)))
        torch.testing.assert_close(project(torch.tensor([[3., 6., 3.]]), 3),
                                   torch.tensor([[3., 0., -3.]]))

    def test_projection_does_not_hard_route(self):
        logits = torch.tensor([[.47, .15, .38]], dtype=torch.double).log()
        model, _ = toy_problem()
        with patch.object(model, "phi", return_value=torch.ones(1, 1)):
            fits = {(0, 1): (None, torch.tensor([math.log(.15 / .47)], dtype=torch.double))}
            p = refine_log_probs(model, torch.zeros(1, 1), logits, [(0, 1)], fits).exp()
        torch.testing.assert_close(p, torch.tensor([[.31, .31, .38]], dtype=torch.double))
        self.assertEqual(p.argmax().item(), 2)

    def test_sampling_and_exclusions(self):
        model, e = toy_problem(classes=21)
        pair, support, query = e.draw()
        q = set(sum(query.values(), []))
        self.assertTrue(q.isdisjoint(sum(support.values(), [])))
        for c in e.rows:
            self.assertEqual(len(e.source_support[c]), 8)
            self.assertEqual(len(e.source_query[c]), 8)
            self.assertTrue(set(e.source_support[c]).isdisjoint(e.source_query[c]))
        exclude = {0, e.mapping[pair[0]]}
        found = e.retrieve(pair, support, exclude, random.Random(0))
        self.assertEqual(len(set(found)), 8)
        self.assertTrue(all(e.mapping[a] not in exclude for a, _ in found))
        with patch.object(e, "draw", return_value=(pair, support, query)), \
                patch.object(e, "retrieve", wraps=e.retrieve) as calls:
            loss, metrics = episode_loss(model, e, .6)
            loss.backward()
            self.assertEqual(metrics["proposals"], 8)
            self.assertEqual(metrics["open_fraction"], 1)
            self.assertTrue(all(call.args[2] == exclude for call in calls.call_args_list))

    def test_no_sources_and_cache_only_inference(self):
        model, e = toy_problem(classes=6, examples=4)
        metrics = update(model, torch.optim.Adam(model.parameters()), e, .6)
        self.assertEqual(metrics["src"], 0.)
        self.assertEqual(metrics["utility"], 0.)
        cache = fit_cache(model, e, .6)
        self.assertEqual(len(cache["fits"]), 6)
        logits = e.bank.logits[:3]
        basic = e.bank.basic[:3].clone()
        basic[1].zero_()
        with patch.object(Comparison, "fit_target", side_effect=AssertionError("No refits")):
            p, groups = predict(model, cache, e.bank.grids[:3], logits, basic)
        self.assertEqual(groups, [(0, 1, 2), (), (0, 1, 2)])
        p0 = logits.double().softmax(1)
        torch.testing.assert_close(p[:, 3:], p0[:, 3:])
        torch.testing.assert_close(p[1], p0[1])
        torch.testing.assert_close(p.sum(-1), p0.sum(-1))

    def test_learning_all_components(self):
        model, e = toy_problem()
        optimizer = torch.optim.Adam(model.parameters())
        first = update(model, optimizer, e, .6)
        self.assertEqual(first["borrowed_fraction"], 0.)
        self.assertGreater(first["utility"], 0.)
        for p in (model.utility[-1].weight, model.project.weight, model.prior[-1].weight, model.V):
            self.assertGreater(p.grad.abs().max().item(), 0.)
        with torch.no_grad():
            model.utility[-1].bias.fill_(.01)
        second = update(model, optimizer, e, .6)
        self.assertGreater(second["borrowed_fraction"], 0.)
        self.assertGreater(model.coord.weight.grad.abs().max().item(), 0.)


if __name__ == "__main__":
    unittest.main()
