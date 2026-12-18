"""Structural checks for the single GIN used by conditional graph generation."""
import io
import unittest
from unittest.mock import patch

import torch

from src.generation.prefix_conditional.model import PrefixGIN, PrefixGate, fit_stage
from src.generation.prefix_conditional import (Graph, pack_graphs, BaseGraphDistribution,
                                              SamplerConfig, sample_conditional)


def example_graph(n=6, shift=0.0, chord=False):
    position = torch.arange(n, dtype=torch.float32)
    x = torch.stack((position / n + shift, torch.cos(position) + shift), dim=1)
    a = torch.zeros(n, n)
    nodes = torch.arange(n)
    a[nodes, (nodes + 1) % n] = 1
    a[(nodes + 1) % n, nodes] = 1
    if chord:
        a[0, 3] = a[3, 0] = 1
    return Graph(x, a)


class PrefixConditionalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(139)
        self.model = PrefixGIN(input_dim=2, hidden_dim=8, layers=5)
        self.normals = [example_graph(5 + i % 4, shift=i / 100) for i in range(12)]
        self.background = [example_graph(5 + i % 4, shift=2 + i / 10, chord=True)
                           for i in range(12)]
        self.calibration = [example_graph(5 + i % 4, shift=i / 80) for i in range(8)]

    def logits(self, graphs, upto):
        self.model.eval()
        with torch.no_grad():
            return self.model.forward_packed(*pack_graphs(graphs, "cpu"), upto=upto).clone()

    def fit(self, depth):
        return fit_stage(self.model, depth, self.normals, self.background, self.calibration,
                         epochs=3, lr=0.02, batch_size=4, seed=171 + depth)

    def test_zero_depth_has_no_adjacency_access(self):
        original = example_graph(7)
        changed = Graph(original.x.clone(), torch.ones_like(original.a) - torch.eye(7))
        scores = self.logits([original, changed], upto=1)
        torch.testing.assert_close(scores[0, 0], scores[1, 0], rtol=0, atol=0)
        self.assertGreater(float((scores[0, 1] - scores[1, 1]).abs()), 1e-7)

    def test_permutation_and_padding_do_not_change_graph_scores(self):
        original = example_graph(7)
        permutation = torch.randperm(7)
        permuted = Graph(original.x[permutation], original.a[permutation][:, permutation])
        first = self.logits([original], upto=5)[0]
        second = self.logits([permuted, example_graph(13)], upto=5)[0]
        torch.testing.assert_close(first, second, rtol=2e-5, atol=2e-5)

    def test_later_training_and_calibration_preserve_frozen_prefix(self):
        self.fit(0)
        probes = self.normals[:3] + self.background[:3]
        prefix_before = self.logits(probes, upto=0)
        scores_before = self.model.scores(probes, upto=0).clone()
        next_before = self.logits(probes, upto=1)[:, 1].clone()
        self.fit(1)
        torch.testing.assert_close(prefix_before, self.logits(probes, upto=0), rtol=0, atol=0)
        torch.testing.assert_close(scores_before, self.model.scores(probes, upto=0), rtol=0, atol=0)
        self.assertFalse(torch.equal(next_before, self.logits(probes, upto=1)[:, 1]))
        self.assertEqual(self.model.trained_depth, 1)
        prefix_before = self.logits(probes, upto=1)
        scores_before = self.model.scores(probes, upto=1).clone()
        self.fit(2)
        torch.testing.assert_close(prefix_before, self.logits(probes, upto=1), rtol=0, atol=0)
        torch.testing.assert_close(scores_before, self.model.scores(probes, upto=1), rtol=0, atol=0)

    def test_only_the_current_stage_parameters_can_train(self):
        stage_zero = {id(p) for p in self.model.stage_parameters(0)}
        self.assertTrue(stage_zero)
        self.assertEqual(stage_zero, {id(p) for p in self.model.parameters() if p.requires_grad})
        stage_one = {id(p) for p in self.model.stage_parameters(1)}
        self.assertTrue(stage_one)
        self.assertTrue(stage_zero.isdisjoint(stage_one))
        self.assertEqual(stage_one, {id(p) for p in self.model.parameters() if p.requires_grad})
        stage_two = {id(p) for p in self.model.stage_parameters(2)}
        self.assertTrue(stage_two)
        self.assertTrue(stage_two.isdisjoint(stage_zero | stage_one))
        self.assertEqual(stage_two, {id(p) for p in self.model.parameters() if p.requires_grad})

    def test_untrained_prefix_and_out_of_order_training_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "untrained"):
            PrefixGate(self.model, depth=1)
        with self.assertRaisesRegex(ValueError, "sequentially"):
            self.fit(1)
        self.fit(0)
        with self.assertRaisesRegex(ValueError, "sequentially"):
            self.fit(0)
        with self.assertRaisesRegex(ValueError, "untrained"):
            PrefixGate(self.model, depth=2)

    def test_prefix_gate_ignores_current_and_future_heads(self):
        self.fit(0)
        probes = self.normals[:3] + self.background[:3]
        expected = (self.model.scores(probes, upto=0) <= 0.5).all(dim=1)
        gate = PrefixGate(self.model, depth=1)
        before = gate(probes).clone()
        torch.testing.assert_close(before, expected, rtol=0, atol=0)
        with torch.no_grad():
            for depth in range(1, 6):
                for parameter in self.model.stage_parameters(depth):
                    parameter.add_(3.0 * torch.randn_like(parameter))
        torch.testing.assert_close(before, gate(probes), rtol=0, atol=0)
        self.assertTrue(bool(PrefixGate(self.model, depth=0)(probes).all()))

    def test_composite_gate_rejects_scores_that_pass_individual_heads(self):
        self.model._trained_depth.fill_(1)
        values = torch.tensor([[.4, .4], [.2, .3]], dtype=torch.float64)
        with patch.object(self.model, 'scores', return_value=values) as scores:
            composite = PrefixGate(self.model, depth=2)
            self.assertEqual(composite(self.normals[:2]).tolist(), [False, True])
            self.assertEqual(PrefixGate(self.model, depth=2, mode='all_heads')(self.normals[:2]).tolist(),
                             [True, True])
        scores.assert_called_with(self.normals[:2], 1)
        self.assertEqual(composite.threshold, .5)

    def test_gate_uses_quantile_of_per_graph_composites_and_only_latest_cutoff(self):
        self.model._trained_depth.fill_(1)
        # The two highest scores for individual heads occur on different graphs.
        values = torch.tensor([[.1, .1], [.2, .2], [.8, .1], [.1, 1.]])
        with patch.object(self.model, 'scores', return_value=values) as scores:
            gate = PrefixGate.for_next_stage(self.model, self.calibration[:4],
                                             mode='composite', quantile=.95)
            scores.assert_called_once_with(self.calibration[:4], 1)
        self.assertEqual(gate.depth, 2)
        self.assertAlmostEqual(gate.threshold, .15 * .82 + .85 * 1., places=6)
        # A high first head is allowed if the latest composite passes.
        with patch.object(self.model, 'scores', return_value=torch.tensor([[.95, .1], [.9, .9]])):
            self.assertEqual(gate(self.background[:2]).tolist(), [True, False])

    def test_precision_is_restored_before_sigmoid_for_near_one_thresholds(self):
        precise = PrefixGIN(input_dim=2, layers=0, score_dtype='float64')
        restored = PrefixGIN(**precise.get_config())
        restored._trained_depth.fill_(0)
        logits = torch.tensor([[24.], [32.]])
        self.assertTrue((logits.sigmoid() == 1).all())
        with patch.object(restored, 'forward_packed', return_value=logits):
            gate = PrefixGate.for_next_stage(restored, self.calibration[:2],
                                             mode='composite', quantile=.95)
            self.assertLess(gate.threshold, 1.)
            self.assertEqual(gate(self.calibration[:2]).tolist(), [True, False])
        self.assertEqual(self.model.score_dtype, torch.float32)

    def test_calibrated_gate_is_frozen_and_restored_without_recalibration(self):
        gates = []
        for depth in range(3):
            gate = PrefixGate.for_next_stage(self.model, self.calibration,
                                             mode='composite', quantile=.95)
            gates.append(gate.to_dict())
            self.assertEqual(gate.depth, depth)
            if depth == 0:
                self.assertTrue(gate(self.background).all())
            else:
                expected = torch.quantile(self.model.anomaly_score(self.calibration), .95)
                self.assertEqual(gate.threshold, float(expected))
            before = gate(self.normals)
            self.fit(depth)
            restored = PrefixGate.from_checkpoint(self.model, {'version': 2, 'prefix_gates': gates}, depth)
            self.assertEqual(restored.to_dict(), gates[depth])
            self.assertTrue(torch.equal(restored(self.normals), before))

    def test_invalid_quantile_or_calibration_is_rejected(self):
        self.model._trained_depth.fill_(0)
        for q in (0, -1, 1.1, True, '0.95', float('nan')):
            with self.subTest(q=q), self.assertRaises(ValueError):
                PrefixGate.for_next_stage(self.model, self.calibration, mode='composite', quantile=q)
        for options in [dict(mode='all_heads'), dict(mode='composite', threshold=.5)]:
            with self.assertRaises(ValueError):
                PrefixGate.for_next_stage(self.model, self.calibration, quantile=.95, **options)
        with self.assertRaises(ValueError):
            PrefixGate.for_next_stage(self.model, [], mode='composite', quantile=.95)
        with patch.object(self.model, 'anomaly_score', return_value=torch.tensor([float('nan')])):
            with self.assertRaises(FloatingPointError):
                PrefixGate.for_next_stage(self.model, self.calibration, mode='composite', quantile=.95)

    def test_composite_boundary_is_inclusive_and_nonfinite_values_fail(self):
        self.model._trained_depth.fill_(1)
        values = torch.tensor([[.2, .375 - 1e-8], [.2, .375], [.2, .375 + 1e-8],
                               [float('nan'), .1], [float('inf'), .1]], dtype=torch.float64)
        with patch.object(self.model, 'scores', return_value=values):
            self.assertEqual(PrefixGate(self.model, depth=2)(self.normals[:5]).tolist(),
                             [True, True, False, False, False])

    def test_gate_definition_is_fixed_and_zero_depth_is_unconditional(self):
        gate = PrefixGate(self.model, depth=0)
        self.assertEqual(gate.to_dict(), {'depth': 0, 'mode': 'composite', 'threshold': .5})
        self.assertIs(type(gate.threshold), float)
        with self.assertRaises(AttributeError):
            gate.threshold = .9
        with patch.object(self.model, 'scores', side_effect=AssertionError('No prefix exists at depth zero')):
            self.assertEqual(gate(self.normals[:3]).tolist(), [True, True, True])
            self.assertEqual(gate([]).shape, (0,))

    def test_fixed_composite_gate_survives_training_the_next_head(self):
        self.fit(0)
        self.fit(1)
        gate = PrefixGate(self.model, depth=2)
        probes = self.normals[:4] + self.background[:4]
        before = gate(probes).clone()
        combined_before = self.model.anomaly_score(probes, upto=1).clone()
        definition = gate.to_dict()
        self.fit(2)
        self.assertEqual(gate.to_dict(), definition)
        self.assertEqual(gate.threshold, .5)
        torch.testing.assert_close(before, gate(probes), rtol=0, atol=0)
        torch.testing.assert_close(combined_before, self.model.anomaly_score(probes, upto=1), rtol=0, atol=0)

    def test_checkpoint_gate_restoration_preserves_legacy_and_explicit_modes(self):
        self.model._trained_depth.fill_(1)
        state_keys = set(self.model.state_dict())
        legacy = PrefixGate.from_checkpoint(self.model, {'version': 1}, depth=2)
        metadata = {'version': 2, 'prefix_gates': [PrefixGate(self.model, 0).to_dict(),
                                                  PrefixGate(self.model, 2).to_dict()]}
        composite = PrefixGate.from_checkpoint(self.model, metadata, depth=2)
        self.assertEqual(legacy.to_dict(), {'depth': 2, 'mode': 'all_heads', 'threshold': .5})
        self.assertEqual(composite.to_dict(), {'depth': 2, 'mode': 'composite', 'threshold': .5})
        with patch.object(self.model, 'scores', return_value=torch.tensor([[.4, .4]])):
            self.assertTrue(bool(legacy(self.normals[:1])[0]))
            self.assertFalse(bool(composite(self.normals[:1])[0]))
        self.assertEqual(set(self.model.state_dict()), state_keys)
        explicit_legacy = {'version': 2, 'prefix_gates': [legacy.to_dict()]}
        self.assertEqual(PrefixGate.from_checkpoint(self.model, explicit_legacy, 2).to_dict(), legacy.to_dict())

    def test_new_checkpoint_gate_metadata_is_strictly_validated(self):
        self.model._trained_depth.fill_(1)
        valid = {'depth': 2, 'mode': 'composite', 'threshold': .5}
        malformed = [
            {'version': 2},
            {'version': 3, 'prefix_gates': [valid]},
            {'version': 2, 'prefix_gates': None},
            {'version': 2, 'prefix_gates': valid},
            {'version': 2, 'prefix_gates': []},
            {'version': 2, 'prefix_gates': [valid, valid]},
            {'version': 2, 'prefix_gates': [{'depth': 2, 'mode': 'composite'}]},
            {'version': 2, 'prefix_gates': [{**valid, 'extra': 1}]},
            {'version': 2, 'prefix_gates': [{**valid, 'depth': 2.0}]},
            {'version': 2, 'prefix_gates': [{**valid, 'depth': 3}]},
            {'version': 2, 'prefix_gates': [{**valid, 'mode': 'unknown'}]},
            {'version': 1, 'prefix_gates': None},
        ]
        malformed.extend({'version': 2, 'prefix_gates': [{**valid, 'threshold': value}]}
                         for value in (float('nan'), float('inf'), -.1, 1.1, True, '0.5'))
        for state in malformed:
            with self.subTest(state=state), self.assertRaises(ValueError):
                PrefixGate.from_checkpoint(self.model, state, depth=2)

    def test_combined_score_is_the_user_telescoping_formula(self):
        scores = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                               [0., 0., 0., 0., 0., 0.],
                               [0., 1., 0.3, 0.9, 0.1, 0.2]])
        remainder = torch.ones(scores.shape[0])
        expected = torch.zeros_like(remainder)
        for depth in range(scores.shape[1]):
            expected += remainder * scores[:, depth]
            remainder *= 1 - scores[:, depth]
        torch.testing.assert_close(self.model.combine_scores(scores), expected)
        self.fit(0)
        torch.testing.assert_close(self.model.anomaly_score(self.normals[:3]),
                                   self.model.scores(self.normals[:3], upto=0)[:, 0])

    def test_safe_checkpoint_roundtrip_preserves_gate_and_trained_depth(self):
        self.fit(0)
        self.fit(1)
        buffer = io.BytesIO()
        gate = PrefixGate(self.model, depth=2)
        torch.save({"version": 2, "config": self.model.get_config(), "state": self.model.state_dict(),
                    "prefix_gates": [gate.to_dict()]}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, map_location="cpu", weights_only=True)
        restored = PrefixGIN(**saved["config"])
        restored.load_state_dict(saved["state"])
        self.assertEqual(restored.trained_depth, 1)
        probes = self.normals[:3] + self.background[:3]
        torch.testing.assert_close(self.model.scores(probes), restored.scores(probes), rtol=0, atol=0)
        torch.testing.assert_close(gate(probes), PrefixGate.from_checkpoint(restored, saved, depth=2)(probes),
                                   rtol=0, atol=0)

    def test_sampler_keeps_the_actual_trained_prefix_valid_and_unchanged(self):
        self.fit(0)
        gate = PrefixGate(self.model, depth=1)
        seeds = [graph for graph, valid in zip(self.normals, gate(self.normals)) if bool(valid)]
        self.assertTrue(seeds)
        before = self.model.scores(self.normals, upto=0).clone()
        base = BaseGraphDistribution.fit(self.normals, max_nodes=32)
        settings = SamplerConfig(chains=4, burn_in=4, thin=2, draws=8)
        result = sample_conditional(base, gate, seeds, settings, seed=77)
        self.assertEqual(len(result.samples), 8)
        self.assertTrue(bool(gate(result.samples).all()))
        torch.testing.assert_close(before, self.model.scores(self.normals, upto=0), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
