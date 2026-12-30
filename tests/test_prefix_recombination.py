"""Constraints and selection rules for contrasts from observed attributes."""
import unittest
from unittest.mock import patch

import torch

from src.generation.prefix_conditional import Graph, graph_hash
from src.generation.prefix_conditional.model import PrefixGIN, PrefixGate, fit_stage
from src.generation.prefix_conditional.recombination import (
    RecombinationConfig, propose_attributes, rank_gap, sample_recombined,
)


def path_graph(n=9, shift=0.):
    index = torch.arange(n - 1)
    a = torch.zeros(n, n)
    a[index, index + 1] = a[index + 1, index] = 1
    t = torch.arange(n).float() / n
    return Graph(torch.stack([t, t.square(), t.cos()], 1) + shift, a)


class RecombinationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(54)
        self.model = PrefixGIN(input_dim=3, hidden_dim=8, layers=3, score_dtype='float64')
        self.anchor = path_graph()

    def test_depth_zero_keeps_column_marginals_without_reading_a_head(self):
        gate = PrefixGate.for_next_stage(self.model, [], mode='composite', quantile=.95)
        with patch.object(self.model, 'scores', side_effect=AssertionError('No heads yet')):
            result = sample_recombined(gate, [self.anchor], [313], RecombinationConfig(draws=8), 41)
        x = self.anchor.x
        for g in result.samples:
            self.assertTrue(torch.equal(g.a, self.anchor.a))
            self.assertTrue(torch.equal(g.x.sort(0).values, x.sort(0).values))
            self.assertFalse(torch.allclose(g.x.T @ g.x, x.T @ x))

    def test_degree_classes_preserve_whole_rows_and_change_edge_associations(self):
        x, a = self.anchor.x.double(), self.anchor.a.double()
        degree = a.sum(1)
        for depth in (1, 2, 5):
            pool = propose_attributes(self.anchor, depth, 32, torch.Generator().manual_seed(18))
            self.assertTrue(pool)
            for g in pool:
                self.assertTrue(torch.equal(g.a, a))
                for value in degree.unique():
                    mask = degree == value
                    self.assertCountEqual(g.x[mask].tolist(), x[mask].tolist())
                z = g.x.double()
                self.assertFalse(torch.allclose(z.T @ a @ z, x.T @ a @ x, rtol=1e-9, atol=1e-10))

    def test_first_structural_stage_cannot_select_on_head_zero_roundoff(self):
        self.model._trained_depth.fill_(0)
        gate = PrefixGate(self.model, 1, threshold=1.)
        with patch('src.generation.prefix_conditional.recombination.rank_gap',
                   side_effect=AssertionError('Row permutation preserves the h0 multiset')):
            results = [sample_recombined(gate, [self.anchor], [4],
                                         RecombinationConfig(draws=6, selection=method), 7)
                       for method in ('match', 'random')]
        self.assertEqual([graph_hash(g) for g in results[0].samples],
                         [graph_hash(g) for g in results[1].samples])
        original = self.model.scores([self.anchor])
        torch.testing.assert_close(self.model.scores(results[0].samples), original.expand(6, 1),
                                   rtol=1e-6, atol=1e-7)

    def test_pure_relabelings_and_constant_features_exhaust_a_finite_budget(self):
        # Every vertex permutation of a complete graph is an automorphism.
        complete = Graph(torch.arange(18).view(9, 2).float(), torch.ones(9, 9) - torch.eye(9))
        self.assertEqual(propose_attributes(complete, 1, 64, torch.Generator().manual_seed(5)), [])
        constant = Graph(torch.ones_like(self.anchor.x), self.anchor.a)
        self.model._trained_depth.fill_(0)
        gate = PrefixGate(self.model, 1, threshold=1.)
        cfg = RecombinationConfig(draws=3, candidates=4, attempts_per_draw=2)
        with self.assertRaisesRegex(RuntimeError, 'exhausted 6 visits.*0/3.*0/24 passed'):
            sample_recombined(gate, [constant], [77], cfg, 5)

    def test_rank_gap_uses_midranks_and_weights_heads_and_composite_equally(self):
        reference = torch.tensor([[0., 1., 1., 3.], [0., 1., 2., 3.], [1., 2., 3., 4.]])
        target = torch.tensor([1., 0., 3.])
        pool = torch.tensor([[2., 0., 1.], [1., 3., 3.], [1., 0., 3.]])
        expected = torch.tensor([.3125, .1875, 0.], dtype=torch.float64)
        torch.testing.assert_close(rank_gap(reference, target, pool), expected, rtol=0, atol=0)

    def test_matching_and_random_use_the_same_valid_pool_and_inclusive_gate(self):
        self.model._trained_depth.fill_(1)
        gate = PrefixGate(self.model, 2, threshold=.75)
        # Invalid, over threshold, unchanged anchor, first eligible, best match.
        pool = [path_graph(shift=shift) for shift in (1., 2., 0., 3., 4.)]

        def scores(graphs, upto):
            self.assertEqual(upto, 1)
            values = [.1, float('nan'), .7, .5, .1]
            return torch.tensor([[values[int(g.x[0, 0])]] * 2 for g in graphs])

        with patch.object(self.model, 'scores', side_effect=scores), patch(
                'src.generation.prefix_conditional.recombination.propose_attributes', return_value=pool):
            for selection, expected in [('match', 4), ('random', 3)]:
                cfg = RecombinationConfig(draws=1, candidates=len(pool), selection=selection)
                result = sample_recombined(gate, [self.anchor], [601], cfg, 19)
                self.assertEqual(graph_hash(result.samples[0]), graph_hash(pool[expected]))
                trace = result.trace[0]
                self.assertEqual(trace['eligible'], 2)
                self.assertGreater(trace['first_valid_rank_gap'], 0)
                self.assertEqual(trace['rank_gap'], 0 if selection == 'match' else trace['first_valid_rank_gap'])

    def test_repeated_pool_cannot_return_a_duplicate_or_another_source(self):
        gate = PrefixGate(self.model, 0, threshold=1.)
        other = path_graph(shift=1.)
        unique = path_graph(shift=2.)
        cfg = RecombinationConfig(draws=2, attempts_per_draw=2)
        with patch('src.generation.prefix_conditional.recombination.propose_attributes',
                   side_effect=[[other], [unique], [unique], [self.anchor]]):
            with self.assertRaisesRegex(RuntimeError, 'exhausted 4 visits.*1/2'):
                sample_recombined(gate, [self.anchor, other], [8, 11], cfg, 81)

    def test_reproducible_with_real_fitted_prefix_and_dataset_anchor_ids(self):
        fit = [path_graph(8 + i % 3, .02 * i) for i in range(8)]
        background = [path_graph(8 + i % 3, 2. + .1 * i) for i in range(8)]
        calibration = [path_graph(8 + i % 3, .08 * i) for i in range(8)]
        for depth in (0, 1):
            fit_stage(self.model, depth, fit, background, calibration, epochs=3, lr=.01, batch_size=4)
        gate = PrefixGate.for_next_stage(self.model, calibration, mode='composite', quantile=.95)
        by_id = {811 + 13 * i: g for i, g in enumerate(fit) if gate([g]).item()}
        self.assertGreater(len(by_id), 1)
        before = {i: graph_hash(g) for i, g in by_id.items()}
        cfg = RecombinationConfig(draws=12, candidates=16)
        args = (gate, list(by_id.values()), list(by_id), cfg)
        with patch.object(self.model.heads[2], 'forward', side_effect=AssertionError('Current head')), \
                patch.object(self.model.heads[3], 'forward', side_effect=AssertionError('Future head')):
            first = sample_recombined(*args, seed=82)
            torch.manual_seed(35)
            repeated = sample_recombined(*args, seed=82)
        self.assertEqual(first.trace, repeated.trace)
        self.assertEqual(first.diagnostics, repeated.diagnostics)
        hashes = [graph_hash(g) for g in first.samples]
        self.assertEqual(hashes, [graph_hash(g) for g in repeated.samples])
        self.assertEqual(len(set(hashes)), cfg.draws)
        self.assertTrue(set(hashes).isdisjoint(before.values()))
        self.assertEqual(before, {i: graph_hash(g) for i, g in by_id.items()})
        self.assertTrue(gate(first.samples).all())
        for g, trace in zip(first.samples, first.trace):
            anchor = by_id[trace['anchor_id']]
            self.assertCountEqual(g.x.tolist(), anchor.x.tolist())
            self.assertEqual(trace['changed_nodes'], int((g.x != anchor.x).any(1).sum()))
            self.assertLessEqual(trace['rank_gap'], trace['first_valid_rank_gap'])

    def test_invalid_budgets_anchor_ids_and_infeasible_sources(self):
        for settings in [dict(draws=True), dict(candidates=0), dict(attempts_per_draw=-1),
                         dict(draws=1.5), dict(selection='unknown')]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                RecombinationConfig(**settings).validate()
        cfg = RecombinationConfig(draws=1)
        self.model._trained_depth.fill_(0)
        for ids in ([], [1], [1, 1]):
            with self.assertRaisesRegex(ValueError, 'indices'):
                sample_recombined(PrefixGate(self.model, 1), [self.anchor, path_graph(8)], ids, cfg, 1)
        with self.assertRaisesRegex(ValueError, 'must pass'):
            sample_recombined(PrefixGate(self.model, 1, threshold=0.), [self.anchor], [7], cfg, 1)


if __name__ == '__main__':
    unittest.main()
