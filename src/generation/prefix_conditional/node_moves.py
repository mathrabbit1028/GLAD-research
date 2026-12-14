"""A birth/death proposal reversible under the explicit graph base law Q."""
import torch

from .graphs import Graph


@torch.no_grad()
def propose_node_birth_death(graph, base, generator):
    """Insert or remove one labeled node, choosing each direction with prob. 1/2.

    The direction probability remains 1/2 at both support boundaries: an
    impossible direction returns the original state as a self-loop. A birth
    inserts at one of N+1 uniformly chosen positions and draws the new row of
    X and its N incident edges from their Gaussian and Bernoulli factors in Q.
    Its reverse deletes that same position with probability 1/(N+1).

    Thus Q(G) * P(G,G') == Q(G') * P(G',G) when Q's node-count law is uniform.
    This remains true when several insertion/deletion positions lead to the
    same labeled graph: their matched contributions add. A prefix constraint
    can be imposed by rejecting proposed states outside its fixed region.
    """
    n = graph.num_nodes
    if not base.n_min <= n <= base.n_max or graph.x.shape[1] != base.feature_dim:
        raise ValueError("graph is outside the base distribution's support")
    birth = int(torch.randint(2, (), generator=generator)) == 0
    if (birth and n == base.n_max) or (not birth and n == base.n_min):
        return graph.clone()

    if birth:
        insertion = int(torch.randint(n + 1, (), generator=generator))
        keep = [i for i in range(n + 1) if i != insertion]
        row = torch.randn(base.feature_dim, generator=generator) @ base.cholesky.T
        incident = torch.rand(n, generator=generator) < base.edge_probability
        x = graph.x.new_empty(n + 1, base.feature_dim)
        a = graph.a.new_zeros(n + 1, n + 1)
        x[keep] = graph.x
        x[insertion] = row.to(graph.x)
        ids = torch.tensor(keep, device=graph.a.device)
        a[ids[:, None], ids[None, :]] = graph.a
        a[insertion, ids] = incident.to(graph.a)
        a[ids, insertion] = incident.to(graph.a)
        return Graph(x, a)

    deletion = int(torch.randint(n, (), generator=generator))
    keep = [i for i in range(n) if i != deletion]
    return Graph(graph.x[keep].clone(), graph.a[keep][:, keep].clone())
