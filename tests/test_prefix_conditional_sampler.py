"""Distributional and invariant checks for the frozen-prefix graph sampler."""
from unittest.mock import patch

import unittest
import torch

from src.generation.prefix_conditional import (
    AttributeNormalizer, BaseGraphDistribution, Graph, SamplerConfig,
    pack_graphs, sample_conditional, sample_rejection, validate_graph,
)
from src.generation.prefix_conditional.sampler import (
    propose_edge_heatbath, propose_edge_swap, propose_pcn,
)


def make_graph(bits, nodes=3):
    a = torch.zeros(nodes, nodes)
    pairs = torch.triu_indices(nodes, nodes, 1)
    for i in range(pairs.shape[1]):
        if bits & (1 << i):
            u, v = pairs[:, i]
            a[u, v] = a[v, u] = 1
    return Graph(torch.zeros(nodes, 2), a)


def graph_index(graph):
    pairs = torch.triu_indices(graph.num_nodes, graph.num_nodes, 1)
    values = graph.a[pairs[0], pairs[1]]
    return sum((1 << i) * int(value) for i, value in enumerate(values))


def all_true(graphs):
    return torch.ones(len(graphs), dtype=torch.bool)


class PrefixConditionalSamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_edge_kernels_and_prefix_restriction_preserve_the_target(self):
        """Enumerate every random outcome through the actual proposal functions."""
        base = BaseGraphDistribution(3, 3, torch.eye(2), .3)
        generator = torch.Generator().manual_seed(19)
        heatbath = torch.zeros(8, 8, dtype=torch.float64)
        swap = torch.zeros_like(heatbath)
        for state in range(8):
            graph = make_graph(state)
            for dyad in range(3):
                ordering = torch.tensor([dyad] + [j for j in range(3) if j != dyad])
                for value, probability in [(0, .7), (1, .3)]:
                    with patch("torch.randperm", return_value=ordering), patch("torch.rand", return_value=torch.tensor([.9 if value == 0 else .1])):
                        candidate = propose_edge_heatbath(graph, base, generator, 1)
                    heatbath[state, graph_index(candidate)] += probability / 3
            edges = state.bit_count()
            if edges in (0, 3):
                swap[state, state] = 1
            else:
                for present in range(edges):
                    for absent in range(3 - edges):
                        with patch("torch.randint", side_effect=[torch.tensor(present), torch.tensor(absent)]):
                            candidate = propose_edge_swap(graph, base, generator)
                        swap[state, graph_index(candidate)] += 1 / (edges * (3 - edges))
        q = torch.tensor([.3 ** state.bit_count() * .7 ** (3 - state.bit_count()) for state in range(8)], dtype=torch.float64)
        for kernel in (heatbath, swap):
            flow = q[:, None] * kernel
            torch.testing.assert_close(flow, flow.T, rtol=0, atol=1e-12)
            torch.testing.assert_close(q @ kernel, q, rtol=0, atol=1e-12)
        # The allowed set has an isolated complete graph under local proposals.
        # A global Q refresh joins it to the sparse component without changing Q.
        proposal = .4 * heatbath + .4 * swap + .2 * q.expand(8, 8)
        allowed = torch.tensor([state.bit_count() <= 1 or state == 7 for state in range(8)])
        ids = allowed.nonzero().flatten()
        restricted = proposal[ids][:, ids].clone()
        restricted.diagonal().add_(1 - restricted.sum(1))
        conditional = q[ids] / q[ids].sum()
        torch.testing.assert_close(conditional @ restricted, conditional, rtol=0, atol=1e-12)
        flow = conditional[:, None] * restricted
        torch.testing.assert_close(flow, flow.T, rtol=0, atol=1e-12)


    def test_pcn_preserves_correlated_gaussian_moments(self):
        covariance = torch.tensor([[1., .6], [.6, 2.]])
        base = BaseGraphDistribution(1, 1, covariance, .2)
        generator = torch.Generator().manual_seed(601)
        source = base.sample(8000, generator)
        proposed = torch.stack([propose_pcn(g, base, generator, .8).x[0] for g in source])
        torch.testing.assert_close(proposed.mean(0), torch.zeros(2), rtol=0, atol=.05)
        torch.testing.assert_close(torch.cov(proposed.T), covariance, rtol=.06, atol=.04)


    def test_rejections_remain_as_repeated_saved_states(self):
        base = BaseGraphDistribution(3, 3, torch.eye(2), .3)
        seed_graph = make_graph(1)
        def exact_seed_only(graphs):
            return torch.tensor([torch.equal(g.x, seed_graph.x) and torch.equal(g.a, seed_graph.a) for g in graphs])
        config = SamplerConfig(chains=2, burn_in=0, thin=1, draws=8,
                               pcn_weight=1., edge_weight=0., swap_weight=0., refresh_weight=0.)
        result = sample_conditional(base, exact_seed_only, [seed_graph], config, seed=9)
        assert len(result.samples) == 8
        assert result.diagnostics["unique_retained"] == 1
        assert result.diagnostics["retained_duplicates"] == 7
        assert result.diagnostics["moves"]["pcn"]["gate_rejected"] == 8
        assert result.diagnostics["changed_rate"] == 0
        assert len(result.trace) == 8
        assert len(result.final_states) == 2
        assert exact_seed_only(result.samples).all()


    def test_prefix_membership_invariants_and_local_seed_reproducibility(self):
        base = BaseGraphDistribution(2, 5, torch.tensor([[1., .2], [.2, 1.]]), .3)
        def gate(graphs):
            return torch.tensor([abs(float(g.x.mean())) < .7 and g.a.sum() <= 6 for g in graphs])
        config = SamplerConfig(chains=3, burn_in=12, thin=3, draws=30, pcn_weight=.4,
                               edge_weight=.2, swap_weight=.2, refresh_weight=.05, node_weight=.15)
        source = [make_graph(1, 3), make_graph(0, 2)]
        rng_before = torch.random.get_rng_state().clone()
        first = sample_conditional(base, gate, source, config, seed=54)
        second = sample_conditional(base, gate, source, config, seed=54)
        assert torch.equal(torch.random.get_rng_state(), rng_before)
        assert gate(first.samples).all()
        assert first.diagnostics == second.diagnostics
        for left, right in zip(first.samples, second.samples):
            validate_graph(left)
            assert torch.equal(left.x, right.x) and torch.equal(left.a, right.a)
        assert first.diagnostics["retained"] == 30
        assert first.diagnostics["unique_retained"] > 1


    def test_base_normalization_support_and_safe_round_trip(self):
        graphs = [make_graph(1, 2), make_graph(5, 4)]
        graphs[0].x = torch.tensor([[1., 3.], [2., 1.]])
        graphs[1].x = torch.arange(8).float().reshape(4, 2)
        normalizer = AttributeNormalizer.fit(graphs)
        normalized = [normalizer.transform(g) for g in graphs]
        base = BaseGraphDistribution.fit(normalized, max_nodes=8)
        assert (base.n_min, base.n_max) == (1, 6)
        restored = BaseGraphDistribution.from_state_dict(base.state_dict())
        restored_norm = AttributeNormalizer.from_state_dict(normalizer.state_dict())
        for before, normalized_graph in zip(graphs, normalized):
            torch.testing.assert_close(restored_norm.inverse_transform(normalized_graph).x, before.x)
        left = base.sample(12, torch.Generator().manual_seed(3))
        right = restored.sample(12, torch.Generator().manual_seed(3))
        for a, b in zip(left, right):
            validate_graph(a)
            assert torch.equal(a.x, b.x) and torch.equal(a.a, b.a)
        x, a, mask = pack_graphs(left)
        assert mask.sum().item() == sum(g.num_nodes for g in left)
        assert (x[~mask] == 0).all()
        assert not a.diagonal(dim1=-2, dim2=-1).any()
        with self.assertRaisesRegex(ValueError, "excludes"):
            BaseGraphDistribution.fit(normalized, max_nodes=3)


    def test_independent_rejection_returns_all_passes_with_a_fixed_budget(self):
        base = BaseGraphDistribution(2, 4, torch.eye(2), .3)
        def gate(graphs):
            return torch.tensor([g.num_nodes == 2 for g in graphs])
        result = sample_rejection(base, gate, proposal_budget=43, batch_size=7, seed=17)
        assert len(result.trace) == 43
        assert 0 < len(result.samples) < 43
        assert gate(result.samples).all()
        assert result.diagnostics["proposals"] == 43
        assert len(result.samples) == sum(row["accepted"] for row in result.trace)
        empty = sample_rejection(base, lambda gs: torch.zeros(len(gs), dtype=torch.bool), proposal_budget=9)
        assert empty.samples == []


    def test_invalid_or_non_boolean_seed_gate_fails_clearly(self):
        base = BaseGraphDistribution(3, 3, torch.eye(2), .3)
        seed_graph = make_graph(1)
        with self.assertRaisesRegex(ValueError, "every seed"):
            sample_conditional(base, lambda gs: torch.zeros(len(gs), dtype=torch.bool), [seed_graph])
        with self.assertRaisesRegex(ValueError, "bool tensor"):
            sample_conditional(base, lambda gs: torch.zeros(len(gs)), [seed_graph])


if __name__ == "__main__":
    unittest.main()
