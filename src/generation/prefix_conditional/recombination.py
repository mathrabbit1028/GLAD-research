"""Generate contrasts by reassigning observed attributes on a fixed graph."""
from dataclasses import asdict, dataclass

import torch

from .graphs import Graph, graph_hash, validate_graph
from .sampler import SamplingResult


@dataclass(frozen=True)
class RecombinationConfig:
    method: str = 'recombination'
    draws: int = 256
    candidates: int = 16
    attempts_per_draw: int = 8
    selection: str = 'match'

    def validate(self):
        if self.method != 'recombination' or self.selection not in ('match', 'random'):
            raise ValueError('Expected recombination with match or random selection')
        for value in (self.draws, self.candidates, self.attempts_per_draw):
            if type(value) is not int or value < 1:
                raise ValueError('Recombination budgets must be positive integers')
        return self


def propose_attributes(anchor, depth, count, rng):
    """Each candidate starts from the anchor. A change in the moment below
    certifies a change beyond relabeling, conservatively skipping some edits.
    """
    n, width = anchor.x.shape
    if depth == 0:
        # Preserve each feature marginal while breaking within-row associations.
        order = torch.rand(count, n, width, generator=rng).argsort(1)
        x = anchor.x.expand(count, -1, -1).gather(1, order)
    else:
        # Random partial permutations restricted to exact degree classes.
        degree = anchor.a.sum(1)
        positions = torch.arange(n).expand(count, -1)
        take = torch.rand(count, n, generator=rng) < torch.rand(count, 1, generator=rng)
        # Unselected positions get their own unique classes.
        groups = torch.where(take, degree.long(), positions + n)
        dest = groups.argsort(1)
        src = (groups.double() + torch.rand(count, n, generator=rng)).argsort(1)
        order = torch.empty_like(dest).scatter_(1, dest, src)
        x = anchor.x[order]
    rows = torch.cat((anchor.x[None], x)).double()
    messages = rows if depth == 0 else anchor.a.double() @ rows
    moment = rows.transpose(1, 2) @ messages
    changed = ~torch.isclose(moment[1:], moment[0], rtol=1e-9, atol=1e-10).all((1, 2))
    return [Graph(row.clone(), anchor.a.clone()) for row in x[changed]]


def _scores(gate, graphs):
    if not gate.depth:
        return torch.zeros(len(graphs), 1, dtype=torch.float64)
    heads = gate.model.scores(graphs, upto=gate.depth - 1).cpu()
    return torch.cat((heads, gate.model.combine_scores(heads)[:, None]), 1)


def rank_gap(reference, target, candidates):
    """Average absolute empirical CDF shift for heads and composite, weighted equally by group."""
    values = torch.cat((target[None], candidates)).T.contiguous()
    left = torch.searchsorted(reference, values)
    right = torch.searchsorted(reference, values, right=True)
    ranks = (left + right).double() / (2 * reference.shape[1])
    gaps = (ranks[:, 1:] - ranks[:, :1]).abs()
    return .5 * (gaps[-1] + gaps[:-1].mean(0))


@torch.no_grad()
def sample_recombined(gate, anchors, anchor_ids, config, seed):
    """Visit feasible anchors in shuffled rounds. Keep one valid edit per visit."""
    config.validate()
    if gate.mode != 'composite':
        raise ValueError('Recombination requires a composite prefix gate')
    if not anchors or len(anchors) != len(anchor_ids) or len(set(anchor_ids)) != len(anchors):
        raise ValueError('Provide nonempty anchors with distinct dataset indices')
    for graph in anchors:
        validate_graph(graph)
    if not bool(gate(anchors).all()):
        raise ValueError('Every anchor must pass the frozen gate')
    rng = torch.Generator().manual_seed(seed)
    source = _scores(gate, anchors)
    reference = source.T.sort(1).values.contiguous()
    forbidden = {graph_hash(g) for g in anchors}
    samples, trace = [], []
    proposed = changed = passed = visits = 0
    while len(samples) < config.draws and visits < config.attempts_per_draw * config.draws:
        for i in torch.randperm(len(anchors), generator=rng).tolist():
            if visits >= config.attempts_per_draw * config.draws or len(samples) == config.draws:
                break
            visits += 1
            anchor = anchors[i]
            # At depth zero no prefix ranking is possible.
            count = config.candidates if gate.depth else 1
            pool = propose_attributes(anchor, gate.depth, count, rng)
            proposed += count
            changed += len(pool)
            if not pool:
                continue
            scores = _scores(gate, pool)
            valid = torch.isfinite(scores).all(1) & (scores[:, -1] <= gate.threshold)
            passed += int(valid.sum())
            eligible = [j for j in valid.nonzero().flatten().tolist() if graph_hash(pool[j]) not in forbidden]
            if not eligible:
                continue
            # At depth 1 the complete multiset of h^0 is unchanged. Ignore roundoff.
            gaps = (rank_gap(reference, source[i], scores[eligible]) if gate.depth >= 2
                    else torch.zeros(len(eligible)))
            chosen = int(gaps.argmin()) if config.selection == 'match' else 0
            j = eligible[chosen]
            graph = pool[j]
            forbidden.add(graph_hash(graph))
            samples.append(graph)
            trace.append(dict(anchor_id=int(anchor_ids[i]), visit=visits, eligible=len(eligible),
                              changed_nodes=int((graph.x != anchor.x).any(1).sum()),
                              anchor_score=float(source[i, -1]), candidate_score=float(scores[j, -1]),
                              rank_gap=float(gaps[chosen]), first_valid_rank_gap=float(gaps[0])))
    if len(samples) != config.draws:
        raise RuntimeError(f'Recombination exhausted {visits} visits at depth {gate.depth}: '
                           f'{len(samples)}/{config.draws} distinct valid contrasts; {passed}/{proposed} passed')
    if not bool(gate(samples).all()):
        raise RuntimeError('Saved contrasts failed batched prefix verification')
    diagnostics = dict(method=config.method, config=asdict(config), seed=seed, proposals=proposed,
                       changed=changed, changed_rate=changed / proposed, passing_candidates=passed,
                       anchor_visits=visits, available_anchors=len(anchors),
                       used_anchors=len({t['anchor_id'] for t in trace}),
                       retained=len(samples), unique_retained=len(samples), all_samples_pass_prefix=True)
    return SamplingResult(samples, diagnostics, trace, [])
