"""Small attributed graphs used by the prefix-conditional sampler."""
from dataclasses import dataclass
import hashlib

import torch


@dataclass
class Graph:
    x: torch.Tensor
    a: torch.Tensor

    @property
    def num_nodes(self):
        return int(self.x.shape[0])

    def to(self, device):
        return Graph(self.x.to(device), self.a.to(device))

    def clone(self):
        return Graph(self.x.detach().clone(), self.a.detach().clone())

    def state_dict(self):
        return {"x": self.x.detach().cpu(), "a": self.a.detach().cpu()}

    @classmethod
    def from_state_dict(cls, state):
        return cls(state["x"], state["a"])


def validate_graph(graph):
    if graph.x.ndim != 2 or graph.num_nodes < 1 or graph.x.shape[1] < 1:
        raise ValueError("x must have shape [positive nodes, positive features]")
    if not graph.x.is_floating_point() or not torch.isfinite(graph.x).all():
        raise ValueError("node attributes must be finite floating-point values")
    if graph.a.shape != (graph.num_nodes, graph.num_nodes):
        raise ValueError("adjacency shape does not match node count")
    if not torch.isfinite(graph.a).all() or not ((graph.a == 0) | (graph.a == 1)).all():
        raise ValueError("adjacency must be binary and finite")
    if not torch.equal(graph.a, graph.a.T) or graph.a.diag().any():
        raise ValueError("only simple undirected graphs without self-loops are supported")
    return graph


def pack_graphs(graphs, device=None):
    if not graphs:
        raise ValueError("cannot pack an empty graph list")
    device = graphs[0].x.device if device is None else device
    nodes = max(g.num_nodes for g in graphs)
    width = graphs[0].x.shape[1]
    x = torch.zeros(len(graphs), nodes, width, device=device, dtype=graphs[0].x.dtype)
    a = x.new_zeros(len(graphs), nodes, nodes)
    mask = torch.zeros(len(graphs), nodes, device=device, dtype=torch.bool)
    for i, graph in enumerate(graphs):
        if graph.x.shape[1] != width:
            raise ValueError("all graphs must have the same attribute width")
        n = graph.num_nodes
        x[i, :n] = graph.x.to(device)
        a[i, :n, :n] = graph.a.to(device=device, dtype=x.dtype)
        mask[i, :n] = True
    return x, a, mask


def graph_hash(graph):
    digest = hashlib.sha256()
    digest.update(str(tuple(graph.x.shape)).encode())
    digest.update(graph.x.detach().cpu().contiguous().numpy().tobytes())
    digest.update(graph.a.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@dataclass
class AttributeNormalizer:
    mean: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def fit(cls, graphs, scale_floor=1e-6):
        if not graphs:
            raise ValueError("normalization requires normal training graphs")
        xs = [validate_graph(g).x.detach().cpu().double() for g in graphs]
        mean = torch.stack([x.mean(0) for x in xs]).mean(0)
        variance = torch.stack([(x - mean).square().mean(0) for x in xs]).mean(0)
        return cls(mean.float(), variance.sqrt().clamp_min(scale_floor).float())

    def transform(self, graph):
        return Graph((graph.x - self.mean.to(graph.x)) / self.scale.to(graph.x), graph.a.clone())

    def inverse_transform(self, graph):
        return Graph(graph.x * self.scale.to(graph.x) + self.mean.to(graph.x), graph.a.clone())

    def state_dict(self):
        return {"mean": self.mean.cpu(), "scale": self.scale.cpu()}

    @classmethod
    def from_state_dict(cls, state):
        return cls(state["mean"], state["scale"])
