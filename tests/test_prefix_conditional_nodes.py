"""Exact balance and graph-invariant checks for local node-count movement."""
import itertools
import unittest
from unittest.mock import patch

import torch

from src.generation.prefix_conditional import BaseGraphDistribution, Graph, validate_graph
from src.generation.prefix_conditional.node_moves import propose_node_birth_death


def discrete_graph(attributes, edge_bits):
    """A finite surrogate replaces each Gaussian row by an iid Rademacher row."""
    n = len(attributes)
    a = torch.zeros(n, n)
    pairs = torch.triu_indices(n, n, 1)
    for position, (u, v) in enumerate(pairs.T.tolist()):
        a[u, v] = a[v, u] = (edge_bits >> position) & 1
    return Graph(torch.tensor(attributes, dtype=torch.float32).reshape(n, 1), a)


def state_key(graph):
    pairs = torch.triu_indices(graph.num_nodes, graph.num_nodes, 1)
    return (tuple(graph.x.flatten().tolist()), tuple(graph.a[pairs[0], pairs[1]].tolist()))


class PrefixConditionalNodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_detailed_balance_including_duplicate_rows_and_boundaries(self):
        """Enumerate every random branch through the actual implementation."""
        base = BaseGraphDistribution(1, 3, torch.eye(1), .3)
        generator = torch.Generator().manual_seed(19)
        graphs = [discrete_graph(attributes, bits)
                  for n in range(1, 4)
                  for attributes in itertools.product((-1., 1.), repeat=n)
                  for bits in range(2 ** (n * (n - 1) // 2))]
        index = {state_key(graph): i for i, graph in enumerate(graphs)}
        kernel = torch.zeros(len(graphs), len(graphs), dtype=torch.float64)
        masses = []
        p = base.edge_probability
        for source, graph in enumerate(graphs):
            n = graph.num_nodes
            edge_count = int(graph.a.sum() / 2)
            dyads = n * (n - 1) // 2
            masses.append((1 / 3) * (.5 ** n) * p ** edge_count * (1 - p) ** (dyads - edge_count))
            for direction in (0, 1):
                invalid = (direction == 0 and n == 3) or (direction == 1 and n == 1)
                if invalid:
                    with patch("torch.randint", return_value=torch.tensor(direction)):
                        candidate = propose_node_birth_death(graph, base, generator)
                    kernel[source, index[state_key(candidate)]] += .5
                elif direction == 1:
                    for deletion in range(n):
                        with patch("torch.randint", side_effect=[torch.tensor(1), torch.tensor(deletion)]):
                            candidate = propose_node_birth_death(graph, base, generator)
                        kernel[source, index[state_key(candidate)]] += .5 / n
                else:
                    for insertion in range(n + 1):
                        for attribute in (-1., 1.):
                            for incident in itertools.product((0, 1), repeat=n):
                                uniforms = torch.tensor([.1 if value else .9 for value in incident])
                                with patch("torch.randint", side_effect=[torch.tensor(0), torch.tensor(insertion)]), \
                                     patch("torch.randn", return_value=torch.tensor([attribute])), \
                                     patch("torch.rand", return_value=uniforms):
                                    candidate = propose_node_birth_death(graph, base, generator)
                                probability = (.5 / (n + 1)) * .5 * p ** sum(incident) * (1 - p) ** (n - sum(incident))
                                kernel[source, index[state_key(candidate)]] += probability
        q = torch.tensor(masses, dtype=torch.float64)
        torch.testing.assert_close(q.sum(), torch.tensor(1., dtype=q.dtype), rtol=0, atol=1e-12)
        torch.testing.assert_close(kernel.sum(1), torch.ones(len(graphs), dtype=q.dtype), rtol=0, atol=1e-12)
        flow = q[:, None] * kernel
        torch.testing.assert_close(flow, flow.T, rtol=0, atol=1e-12)
        torch.testing.assert_close(q @ kernel, q, rtol=0, atol=1e-12)
        # A fixed allowed region must only turn forbidden transitions into holds.
        allowed = torch.tensor([float(g.x.sum()) <= 0 and int(g.a.sum() / 2) <= 1 for g in graphs])
        ids = allowed.nonzero().flatten()
        conditional_kernel = kernel[ids][:, ids].clone()
        conditional_kernel.diagonal().add_(1 - conditional_kernel.sum(1))
        conditional_q = q[ids] / q[ids].sum()
        flow = conditional_q[:, None] * conditional_kernel
        torch.testing.assert_close(flow, flow.T, rtol=0, atol=1e-12)
        torch.testing.assert_close(conditional_q @ conditional_kernel, conditional_q, rtol=0, atol=1e-12)

    def test_boundary_directions_are_holds_without_extra_random_draws(self):
        base = BaseGraphDistribution(1, 3, torch.eye(1), .4)
        generator = torch.Generator().manual_seed(21)
        for graph, direction in ((discrete_graph([1.], 0), 1),
                                 (discrete_graph([-1., 1., -1.], 3), 0)):
            with patch("torch.randint", return_value=torch.tensor(direction)) as randint, \
                 patch("torch.randn", side_effect=AssertionError("Unexpected attribute draw")), \
                 patch("torch.rand", side_effect=AssertionError("Unexpected edge draw")):
                candidate = propose_node_birth_death(graph, base, generator)
            self.assertEqual(randint.call_count, 1)
            self.assertEqual(state_key(graph), state_key(candidate))
            self.assertNotEqual(graph.x.data_ptr(), candidate.x.data_ptr())
        fixed = BaseGraphDistribution(2, 2, torch.eye(1), .4)
        graph = discrete_graph([-1., 1.], 1)
        for direction in (0, 1):
            with patch("torch.randint", return_value=torch.tensor(direction)):
                self.assertEqual(state_key(graph), state_key(propose_node_birth_death(graph, fixed, generator)))

    def test_birth_and_reverse_death_preserve_existing_attributes_and_edges(self):
        covariance = torch.tensor([[1., .5], [.5, 2.]])
        base = BaseGraphDistribution(1, 5, covariance, .4)
        generator = torch.Generator().manual_seed(29)
        graph = Graph(torch.tensor([[1., 2.], [-3., 4.], [5., -6.]], dtype=torch.float64),
                      torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]], dtype=torch.float64))
        original = graph.clone()
        with patch("torch.randint", side_effect=[torch.tensor(0), torch.tensor(1)]), \
             patch("torch.randn", return_value=torch.tensor([.2, -.8])), \
             patch("torch.rand", return_value=torch.tensor([.1, .9, .2])):
            born = propose_node_birth_death(graph, base, generator)
        validate_graph(born)
        self.assertEqual(born.num_nodes, 4)
        self.assertEqual(born.x.dtype, graph.x.dtype)
        self.assertEqual(born.a.dtype, graph.a.dtype)
        torch.testing.assert_close(born.x[[0, 2, 3]], graph.x, rtol=0, atol=0)
        torch.testing.assert_close(born.a[[0, 2, 3]][:, [0, 2, 3]], graph.a, rtol=0, atol=0)
        torch.testing.assert_close(born.a[1, [0, 2, 3]], torch.tensor([1., 0., 1.], dtype=graph.a.dtype), rtol=0, atol=0)
        expected_row = (torch.tensor([.2, -.8]) @ base.cholesky.T).to(graph.x)
        torch.testing.assert_close(born.x[1], expected_row, rtol=0, atol=0)
        with patch("torch.randint", side_effect=[torch.tensor(1), torch.tensor(1)]):
            restored = propose_node_birth_death(born, base, generator)
        torch.testing.assert_close(restored.x, graph.x, rtol=0, atol=0)
        torch.testing.assert_close(restored.a, graph.a, rtol=0, atol=0)
        torch.testing.assert_close(graph.x, original.x, rtol=0, atol=0)
        torch.testing.assert_close(graph.a, original.a, rtol=0, atol=0)

    def test_random_walk_changes_node_count_reproducibly_with_valid_graphs(self):
        base = BaseGraphDistribution(1, 5, torch.tensor([[1., .3], [.3, 2.]]), .3)
        initial = base.sample(1, torch.Generator().manual_seed(31))[0]
        states, repeat = initial.clone(), initial.clone()
        first_rng, second_rng = torch.Generator().manual_seed(11), torch.Generator().manual_seed(11)
        sizes = {initial.num_nodes}
        for _ in range(128):
            states = propose_node_birth_death(states, base, first_rng)
            repeat = propose_node_birth_death(repeat, base, second_rng)
            validate_graph(states)
            self.assertTrue(1 <= states.num_nodes <= 5)
            torch.testing.assert_close(states.x, repeat.x, rtol=0, atol=0)
            torch.testing.assert_close(states.a, repeat.a, rtol=0, atol=0)
            sizes.add(states.num_nodes)
        self.assertEqual(sizes, set(range(1, 6)))


if __name__ == "__main__":
    unittest.main()
