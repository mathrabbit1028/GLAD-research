"""Explicit exchangeable base law Q on labeled attributed graphs."""
import math

import torch

from .graphs import Graph, validate_graph


class BaseGraphDistribution:
    """Uniform N; iid Gaussian node rows; iid Bernoulli upper-triangle edges.

    Inputs to fit are already normalized using normal-training data only.
    Gaussian mean is exactly zero. Covariance is graph-balanced, regularized,
    and multiplied by attribute_scale**2. There is no learned generator.
    Random numbers are drawn with a caller-owned CPU torch.Generator.
    """

    def __init__(self, n_min, n_max, covariance, edge_probability, metadata=None):
        if not 1 <= n_min <= n_max:
            raise ValueError("invalid node-count support")
        if not 0 < edge_probability < 1:
            raise ValueError("edge probability must be strictly between zero and one")
        self.n_min, self.n_max = int(n_min), int(n_max)
        self.covariance = covariance.detach().cpu().float()
        self.cholesky = torch.linalg.cholesky(self.covariance)
        self.feature_dim = int(self.covariance.shape[0])
        self.edge_probability = float(edge_probability)
        self.metadata = {} if metadata is None else metadata

    @classmethod
    def fit(cls, graphs, max_nodes=256, attribute_scale=1.5, covariance_shrinkage=.05,
            covariance_floor=1e-4, **kwargs):
        if kwargs:
            raise TypeError(f"unknown base-distribution settings: {sorted(kwargs)}")
        if not graphs or attribute_scale <= 0 or not 0 < covariance_shrinkage <= 1:
            raise ValueError("need graphs, positive spread, and shrinkage in (0,1]")
        for graph in graphs:
            validate_graph(graph)
        sizes = [g.num_nodes for g in graphs]
        if max(sizes) > max_nodes:
            raise ValueError("max_nodes excludes a normal training graph; increase it instead of truncating")
        xs = [g.x.detach().cpu().double() for g in graphs]
        covariance = torch.stack([x.T @ x / len(x) for x in xs]).mean(0)
        diagonal = torch.diag(covariance.diag().clamp_min(covariance_floor))
        covariance = ((1 - covariance_shrinkage) * covariance + covariance_shrinkage * diagonal)
        covariance = covariance + covariance_floor * torch.eye(covariance.shape[0], dtype=covariance.dtype)
        covariance = covariance * attribute_scale ** 2
        densities = [float(g.a.sum()) / (g.num_nodes * (g.num_nodes - 1))
                     if g.num_nodes > 1 else 0. for g in graphs]
        probability = min(.999, max(.001, sum(densities) / len(densities)))
        return cls(max(1, math.floor(.5 * min(sizes))), min(max_nodes, math.ceil(1.5 * max(sizes))),
                   covariance, probability,
                   {"attribute_scale": attribute_scale, "covariance_shrinkage": covariance_shrinkage,
                    "covariance_floor": covariance_floor, "training_graphs": len(graphs),
                    "training_node_min": min(sizes), "training_node_max": max(sizes),
                    "node_law": "discrete_uniform", "attribute_law": "iid_zero_mean_correlated_gaussian",
                    "edge_law": "iid_bernoulli_upper_triangle", "labeled_graphs": True})

    @torch.no_grad()
    def sample(self, count, generator, device="cpu"):
        if count < 0:
            raise ValueError("count must be nonnegative")
        graphs = []
        for _ in range(count):
            n = int(torch.randint(self.n_min, self.n_max + 1, (), generator=generator))
            x = torch.randn(n, self.feature_dim, generator=generator) @ self.cholesky.T
            upper = torch.triu(torch.rand(n, n, generator=generator) < self.edge_probability, diagonal=1)
            a = (upper | upper.T).to(x.dtype)
            graphs.append(Graph(x, a).to(device))
        return graphs

    def state_dict(self):
        return {"n_min": self.n_min, "n_max": self.n_max, "covariance": self.covariance,
                "edge_probability": self.edge_probability, "metadata": self.metadata}

    @classmethod
    def from_state_dict(cls, state):
        return cls(**state)
