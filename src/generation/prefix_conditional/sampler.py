"""Reversible local exploration of Q conditioned on a frozen prefix gate.

All proposal kernels preserve Q. A proposal is accepted iff the frozen prefix
passes. Rejected transitions are retained as repeated states; filtering them
would bias the sample law. Invariance is exact, finite-budget mixing is not.
"""
from dataclasses import asdict, dataclass
import math

import torch

from .graphs import Graph, graph_hash, validate_graph
from .node_moves import propose_node_birth_death


@dataclass
class SamplerConfig:
    chains: int = 16
    burn_in: int = 128
    thin: int = 8
    draws: int = 128
    rho: float = .2
    edge_block: int = 4
    pcn_weight: float = .5
    edge_weight: float = .25
    swap_weight: float = .2
    refresh_weight: float = .05
    node_weight: float = 0.

    def validate(self):
        if self.chains < 1 or self.draws < 1 or self.burn_in < 0 or self.thin < 1:
            raise ValueError("invalid chain count, draw count, burn-in or thinning")
        if not 0 < self.rho <= 1 or self.edge_block < 1:
            raise ValueError("rho must be in (0,1], and edge_block must be positive")
        weights = self.weights
        if min(weights) < 0 or not math.isclose(sum(weights), 1., abs_tol=1e-8):
            raise ValueError("move weights must be nonnegative and sum to one")
        return self

    @property
    def weights(self):
        return [self.pcn_weight, self.edge_weight, self.swap_weight, self.refresh_weight, self.node_weight]


@dataclass
class SamplingResult:
    samples: list
    diagnostics: dict
    trace: list
    final_states: list


def _check_gate(gate, graphs):
    values = torch.as_tensor(gate(graphs)).detach().cpu()
    if values.shape != (len(graphs),) or values.dtype != torch.bool:
        raise ValueError("prefix gate must return a bool tensor of shape [number of graphs]")
    return values


def _same(left, right):
    return torch.equal(left.x, right.x) and torch.equal(left.a, right.a)


@torch.no_grad()
def propose_pcn(graph, base, generator, rho):
    """A random single-node Gaussian-reference-preserving proposal."""
    candidate = graph.clone()
    node = int(torch.randint(graph.num_nodes, (), generator=generator))
    noise = torch.randn(base.feature_dim, generator=generator) @ base.cholesky.T
    candidate.x[node] = math.sqrt(1 - rho * rho) * graph.x[node] + rho * noise.to(graph.x)
    return candidate


@torch.no_grad()
def propose_edge_heatbath(graph, base, generator, block):
    """Uniform dyad block resampling; selection is independent of adjacency."""
    candidate = graph.clone()
    pairs = torch.triu_indices(graph.num_nodes, graph.num_nodes, offset=1)
    count = pairs.shape[1]
    if count:
        ids = torch.randperm(count, generator=generator)[:min(block, count)]
        i, j = pairs[:, ids]
        values = (torch.rand(len(ids), generator=generator) < base.edge_probability).to(graph.a)
        candidate.a[i, j] = candidate.a[j, i] = values
    return candidate


@torch.no_grad()
def propose_edge_swap(graph, base, generator):
    """Uniform present/absent edge exchange, symmetric at fixed edge count."""
    candidate = graph.clone()
    pairs = torch.triu_indices(graph.num_nodes, graph.num_nodes, offset=1)
    values = graph.a.detach().cpu()[pairs[0], pairs[1]]
    present, absent = (values == 1).nonzero().flatten(), (values == 0).nonzero().flatten()
    if len(present) and len(absent):
        remove = present[int(torch.randint(len(present), (), generator=generator))]
        add = absent[int(torch.randint(len(absent), (), generator=generator))]
        i, j = pairs[:, remove]
        candidate.a[i, j] = candidate.a[j, i] = 0
        i, j = pairs[:, add]
        candidate.a[i, j] = candidate.a[j, i] = 1
    return candidate


def _observables(graph):
    n = graph.num_nodes
    edges = int(graph.a.sum().item() / 2)
    return {"nodes": n, "edges": edges, "density": 2 * edges / (n * (n - 1)) if n > 1 else 0.,
            "feature_mean": float(graph.x.mean()), "feature_rms": float(graph.x.square().mean().sqrt())}


def _ess(values):
    """Univariate initial-positive-sequence diagnostic, not a convergence proof."""
    x = torch.tensor(values, dtype=torch.float64)
    if len(x) < 4:
        return None
    x = x - x.mean()
    variance = x.square().mean()
    if variance <= 1e-14:
        return None
    correlation = []
    for lag in range(1, min(len(x) // 2, 100) + 1):
        correlation.append(float((x[:-lag] * x[lag:]).mean() / variance))
    total = 0.
    for i in range(0, len(correlation) - 1, 2):
        pair = correlation[i] + correlation[i + 1]
        if pair <= 0:
            break
        total += pair
    return min(float(len(x)), len(x) / max(1., 1 + 2 * total))


def _diagnostics(samples, trace, moves, config, n_transitions, seed_hashes):
    count = sum(m["proposals"] for m in moves.values())
    for stats in moves.values():
        proposals = stats["proposals"]
        for key in ("accepted", "changed", "no_change", "gate_rejected"):
            stats[key + "_rate"] = stats[key] / proposals if proposals else None
    post = [row for row in trace if row["step"] > config.burn_in]
    ess = {}
    for variable in ("nodes", "edges", "feature_mean", "feature_rms"):
        per_chain = [_ess([r[variable] for r in post if r["chain"] == chain]) for chain in range(config.chains)]
        ess[variable] = {"per_chain": per_chain,
                         "sum": sum(v for v in per_chain if v is not None) if any(v is not None for v in per_chain) else None}
    hashes = [graph_hash(g) for g in samples]
    return {"method": "prefix_conditional_mcmc", "config": asdict(config), "proposals": count,
            "retained": len(samples), "unique_retained": len(set(hashes)), "retained_duplicates": len(hashes) - len(set(hashes)),
            "retained_matching_seed": sum(h in seed_hashes for h in hashes), "moves": moves,
            "changed_rate": sum(m["changed"] for m in moves.values()) / count if count else 0.,
            "accepted_rate": sum(m["accepted"] for m in moves.values()) / count if count else 0.,
            "node_count_transitions": n_transitions, "post_burn_in_ess": ess,
            "all_samples_pass_prefix": True, "self_loops_retained": True,
            "limitations": ["Finite-budget MCMC samples are correlated; invariance does not establish mixing.",
                            "Unchanged chains can produce valid repeated samples; validity is not diversity.",
                            "No global exploration claim without effective refresh and node-count movement.",
                            "ESS refers to recorded scalar observables, not every property of the graph."]}


@torch.no_grad()
def sample_conditional(base, gate, seeds, config=None, device="cpu", seed=0):
    """Return exactly config.draws fixed-time states, including rejected repeats.

    Each chain starts from a uniformly chosen supplied feasible seed. This
    initialization is not stationary: diagnostics must be read before treating
    finite-budget output as an approximation to the full conditional law.
    """
    config = (SamplerConfig() if config is None else config).validate()
    if not seeds:
        raise ValueError("conditional sampling requires feasible starting graphs")
    for graph in seeds:
        validate_graph(graph)
        if not base.n_min <= graph.num_nodes <= base.n_max or graph.x.shape[1] != base.feature_dim:
            raise ValueError("seed is outside the base distribution's support")
    if not _check_gate(gate, seeds).all():
        raise ValueError("every seed must pass the frozen prefix gate")
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(len(seeds), (config.chains,), generator=generator).tolist()
    states = [seeds[i].to(device).clone() for i in ids]
    names = ["pcn", "edge_heatbath", "edge_swap", "refresh", "node_birth_death"]
    weights = torch.tensor(config.weights)
    stats = {name: {key: 0 for key in ("proposals", "accepted", "changed", "no_change", "gate_rejected")} for name in names}
    total_steps = config.burn_in + config.thin * math.ceil(config.draws / config.chains)
    trace, samples = [], []
    n_transitions = 0
    for step in range(1, total_steps + 1):
        choices = torch.multinomial(weights, config.chains, replacement=True, generator=generator).tolist()
        candidates = []
        for graph, choice in zip(states, choices):
            if choice == 0:
                candidate = propose_pcn(graph, base, generator, config.rho)
            elif choice == 1:
                candidate = propose_edge_heatbath(graph, base, generator, config.edge_block)
            elif choice == 2:
                candidate = propose_edge_swap(graph, base, generator)
            elif choice == 3:
                candidate = base.sample(1, generator, device)[0]
            else:
                candidate = propose_node_birth_death(graph, base, generator)
            candidates.append(candidate)
        accepted = _check_gate(gate, candidates).tolist()
        for chain, (candidate, choice, passed) in enumerate(zip(candidates, choices, accepted)):
            previous = states[chain]
            changed = passed and not _same(previous, candidate)
            move = names[choice]
            stats[move]["proposals"] += 1
            stats[move]["accepted"] += int(passed)
            stats[move]["changed"] += int(changed)
            stats[move]["no_change"] += int(passed and not changed)
            stats[move]["gate_rejected"] += int(not passed)
            if passed:
                n_transitions += int(previous.num_nodes != candidate.num_nodes)
                states[chain] = candidate
            trace.append({"step": step, "chain": chain, "move": move, "accepted": bool(passed),
                          "changed": bool(changed), **_observables(states[chain])})
        if step > config.burn_in and (step - config.burn_in) % config.thin == 0:
            for graph in states:
                if len(samples) < config.draws:
                    samples.append(graph.to("cpu").clone())
    if not _check_gate(gate, samples).all():
        raise RuntimeError("frozen prefix changed during sampling or a saved sample is invalid")
    seed_hashes = {graph_hash(g) for g in seeds}
    diagnostics = _diagnostics(samples, trace, stats, config, n_transitions, seed_hashes)
    diagnostics["seed"] = int(seed)
    diagnostics["base"] = {"n_min": base.n_min, "n_max": base.n_max, "edge_probability": base.edge_probability, **base.metadata}
    return SamplingResult(samples, diagnostics, trace, [g.to("cpu").clone() for g in states])


@torch.no_grad()
def sample_rejection(base, gate, proposal_budget=1024, batch_size=64, device="cpu", seed=0):
    """Independent Q draws filtered by the same prefix, with a fixed budget."""
    if proposal_budget < 0 or batch_size < 1:
        raise ValueError("invalid rejection-sampling budget or batch size")
    generator = torch.Generator().manual_seed(seed)
    samples, trace = [], []
    for offset in range(0, proposal_budget, batch_size):
        candidates = base.sample(min(batch_size, proposal_budget - offset), generator, device)
        accepted = _check_gate(gate, candidates).tolist()
        for i, (graph, passed) in enumerate(zip(candidates, accepted)):
            trace.append({"step": offset + i + 1, "chain": 0, "move": "independent_Q",
                          "accepted": bool(passed), **_observables(graph)})
            if passed:
                samples.append(graph.to("cpu").clone())
    diagnostics = {"method": "independent_rejection", "seed": int(seed), "proposals": proposal_budget,
                   "retained": len(samples), "unique_retained": len({graph_hash(g) for g in samples}),
                   "accepted_rate": len(samples) / proposal_budget if proposal_budget else None,
                   "all_samples_pass_prefix": True, "limitations": ["A fixed proposal budget may return zero samples."]}
    return SamplingResult(samples, diagnostics, trace, [])
