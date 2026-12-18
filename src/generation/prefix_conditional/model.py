"""One sequential GIN supplies immutable prefix gates for generation experiments."""
from dataclasses import dataclass
import math
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F

from .graphs import pack_graphs


def mlp(source, hidden, target):
    return nn.Sequential(nn.Linear(source, hidden), nn.SiLU(), nn.Linear(hidden, target))


class GINBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.epsilon = nn.Parameter(torch.zeros(()))
        self.mlp = mlp(width, width * 2, width)

    def forward(self, h, a, mask):
        return self.mlp((1 + self.epsilon) * h + a @ h) * mask[..., None]


class PrefixGIN(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, layers=5, score_dtype='float32'):
        super().__init__()
        if min(input_dim, hidden_dim) < 1 or layers < 0:
            raise ValueError('Invalid GIN dimensions')
        self.input_dim, self.hidden_dim, self.layers = input_dim, hidden_dim, layers
        if score_dtype not in ('float32', 'float64'):
            raise ValueError('score_dtype must be float32 or float64')
        self.score_dtype = getattr(torch, score_dtype)
        self.input = mlp(input_dim, hidden_dim, hidden_dim)
        self.blocks = nn.ModuleList([GINBlock(hidden_dim) for _ in range(layers)])
        self.heads = nn.ModuleList([mlp(4 * hidden_dim + 1, hidden_dim, 1)
                                    for _ in range(layers + 1)])
        self.register_buffer('offsets', torch.zeros(layers + 1))
        self.register_buffer('_trained_depth', torch.tensor(-1, dtype=torch.long))

    @property
    def trained_depth(self):
        return int(self._trained_depth)

    @property
    def device(self):
        return next(self.parameters()).device

    def get_config(self):
        return dict(input_dim=self.input_dim, hidden_dim=self.hidden_dim, layers=self.layers,
                    score_dtype=str(self.score_dtype).split('.')[-1])

    def _depth(self, upto):
        upto = self.layers if upto is None else int(upto)
        if not 0 <= upto <= self.layers:
            raise ValueError('Requested depth outside GIN')
        return upto

    def representations(self, x, a, mask, upto=None):
        upto = self._depth(upto)
        h = self.input(x) * mask[..., None]
        n = mask.sum(1, keepdim=True).to(x.dtype)
        if (n == 0).any():
            raise ValueError('Empty graph')
        readouts = []
        for depth in range(upto + 1):
            total = h.sum(1)
            mean = total / n
            variance = ((h - mean[:, None]).square() * mask[..., None]).sum(1) / n
            maximum = h.masked_fill(~mask[..., None], -torch.inf).amax(1)
            readouts.append(torch.cat([mean, (variance + 1e-8).sqrt(), maximum,
                                       total / n.sqrt(), n.log1p()], -1))
            if depth < upto:
                h = self.blocks[depth](h, a, mask)
        return torch.stack(readouts, 1)

    def forward_packed(self, x, a, mask, upto=None):
        features = self.representations(x, a, mask, upto)
        return torch.cat([self.heads[k](features[:, k]) for k in range(features.shape[1])], 1) - self.offsets[:features.shape[1]]

    @torch.no_grad()
    def scores(self, graphs, upto=None, batch_size=32):
        self.eval()
        upto = self.trained_depth if upto is None else self._depth(upto)
        if upto < 0:
            raise ValueError('No trained heads')
        if not graphs:
            return torch.empty(0, upto + 1, device=self.device, dtype=self.score_dtype)
        # Cast before sigmoid: float32 can already round a head to 1 before composition.
        return torch.cat([self.forward_packed(*pack_graphs(graphs[i:i + batch_size], self.device), upto)
                          .to(self.score_dtype).sigmoid()
                          for i in range(0, len(graphs), batch_size)])

    @torch.no_grad()
    def features(self, graphs, upto=None, batch_size=32):
        self.eval()
        upto = self.trained_depth if upto is None else self._depth(upto)
        return torch.cat([self.representations(*pack_graphs(graphs[i:i + batch_size], self.device), upto)
                          for i in range(0, len(graphs), batch_size)])

    @staticmethod
    def combine_scores(scores):
        return 1 - (1 - scores).prod(-1)

    def anomaly_score(self, graphs, upto=None):
        return self.combine_scores(self.scores(graphs, upto))

    def stage_parameters(self, depth):
        depth = self._depth(depth)
        self.requires_grad_(False)
        module = self.input if depth == 0 else self.blocks[depth - 1]
        module.requires_grad_(True)
        self.heads[depth].requires_grad_(True)
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def calibrate(self, depth, normalgraphs, quantile=.95):
        if not normalgraphs or not 0 < quantile < 1:
            raise ValueError('Calibration requires normals and a quantile in (0,1)')
        self.eval()
        raw = torch.cat([self.forward_packed(*pack_graphs(normalgraphs[i:i + 32], self.device), depth)[:, depth]
                         for i in range(0, len(normalgraphs), 32)]) + self.offsets[depth]
        if not torch.isfinite(raw).all():
            raise FloatingPointError('Nonfinite calibration logits')
        self.offsets[depth] = torch.quantile(raw, quantile)
        self._trained_depth.fill_(max(self.trained_depth, depth))
        return float(self.offsets[depth])


@dataclass(frozen=True)
class PrefixGate:
    """A fixed boundary on heads 0,...,depth-1, excluding the candidate head.

    Composite mode compares 1-prod(1-s_j) with this depth's frozen threshold. The explicit
    all_heads mode preserves the former per-head intersection for old runs.
    Gate metadata lives in the experiment checkpoint, not the GIN state_dict.
    """
    model: PrefixGIN
    depth: int
    mode: str = 'composite'
    threshold: float = .5

    def __post_init__(self):
        if type(self.depth) is not int:
            raise ValueError('Prefix depth must be an integer')
        if not 0 <= self.depth <= self.model.layers + 1 or self.depth - 1 > self.model.trained_depth:
            raise ValueError('Prefix contains untrained heads')
        if self.mode not in ('composite', 'all_heads'):
            raise ValueError(f'Unknown prefix gate mode: {self.mode}')
        if (isinstance(self.threshold, bool) or not isinstance(self.threshold, Real)
                or not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1):
            raise ValueError('Prefix threshold must be a finite number in [0,1]')
        object.__setattr__(self, 'threshold', float(self.threshold))

    def to_dict(self):
        return dict(depth=self.depth, mode=self.mode, threshold=self.threshold)

    @classmethod
    @torch.no_grad()
    def for_next_stage(cls, model, calibration, *, mode, threshold=None, quantile=None):
        """Resolve a gate once, after fitting and centering the latest head."""
        depth = model.trained_depth + 1
        if quantile is None:
            return cls(model, depth, mode, threshold)
        if mode != 'composite' or threshold is not None:
            raise ValueError('A gate quantile requires composite mode without a fixed threshold')
        if isinstance(quantile, bool) or not isinstance(quantile, Real) or not 0 < quantile <= 1:
            raise ValueError('Gate quantile must be in (0,1]')
        if depth == 0:
            return cls(model, depth, mode, 1.)  # Unconditional, no trained heads yet.
        if not calibration:
            raise ValueError('Gate calibration requires normal graphs')
        scores = model.anomaly_score(calibration, upto=depth - 1)
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Nonfinite composite calibration scores')
        cutoff = torch.quantile(scores, float(quantile), interpolation='linear')
        return cls(model, depth, mode, float(cutoff))

    @classmethod
    def from_checkpoint(cls, model, state, depth):
        """Restore an explicit gate, preserving metadata-free version-1 runs."""
        version = state.get('version')
        if type(version) is not int or version not in (1, 2):
            raise ValueError('Unsupported prefix checkpoint version')
        if 'prefix_gates' not in state:
            if version == 1:
                return cls(model, depth, mode='all_heads', threshold=.5)
            raise ValueError('Version 2 checkpoint requires prefix_gates metadata')
        definitions = state['prefix_gates']
        if not isinstance(definitions, list):
            raise ValueError('prefix_gates must be a list of gate definitions')
        gates = {}
        for definition in definitions:
            if not isinstance(definition, dict) or set(definition) != {'depth', 'mode', 'threshold'}:
                raise ValueError('Each prefix gate requires exactly depth, mode, and threshold')
            gate = cls(model, **definition)
            if gate.depth in gates:
                raise ValueError(f'Duplicate prefix gate depth: {gate.depth}')
            gates[gate.depth] = gate
        if type(depth) is not int or depth not in gates:
            raise ValueError(f'Checkpoint has no prefix gate metadata for depth {depth}')
        return gates[depth]

    @torch.no_grad()
    def __call__(self, graphs):
        if self.depth == 0:
            return torch.ones(len(graphs), dtype=torch.bool, device=self.model.device)
        values = self.model.scores(graphs, self.depth - 1)
        finite = torch.isfinite(values).all(1)
        if self.mode == 'all_heads':
            return finite & (values <= self.threshold).all(1)
        combined = self.model.combine_scores(values)
        return finite & torch.isfinite(combined) & (combined <= self.threshold)


def fit_stage(model, depth, normals, background, calibration, epochs=40, lr=.001,
              batch_size=16, seed=0, quantile=.95):
    """Equal class-weight BCE; old representations/heads/calibration never updated."""
    if depth != model.trained_depth + 1:
        raise ValueError('Stages must be fitted sequentially exactly once')
    if not normals or not background or epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError('Training requires nonempty classes and positive settings')
    rng = torch.Generator().manual_seed(seed)
    parameters = model.stage_parameters(depth)
    optimizer = torch.optim.Adam(parameters, lr=lr)
    # Audit on variable graph sizes and samples as well as parameters.
    audit = list(normals[:8]) + list(background[:8])
    before = model.scores(audit, depth - 1).clone() if depth else None
    previous = {k: v.detach().clone() for k, v in model.named_parameters() if not v.requires_grad}
    history = []
    updates = math.ceil(max(len(normals), len(background)) / batch_size)
    for epoch in range(epochs):
        model.train()
        losses = []
        for _ in range(updates):
            ni = torch.randint(len(normals), (batch_size,), generator=rng).tolist()
            bi = torch.randint(len(background), (batch_size,), generator=rng).tolist()
            batch = [normals[i] for i in ni] + [background[i] for i in bi]
            values = model.forward_packed(*pack_graphs(batch, model.device), depth)[:, depth]
            loss = (F.softplus(values[:batch_size]).mean() + F.softplus(-values[batch_size:]).mean()) / 2
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite stage {depth} loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(dict(epoch=epoch + 1, loss=sum(losses) / len(losses)))
    offset = model.calibrate(depth, calibration, quantile)
    model.eval().requires_grad_(False)
    unchanged = all(torch.equal(dict(model.named_parameters())[k], v) for k, v in previous.items())
    change = float((model.scores(audit, depth - 1) - before).abs().max()) if depth else 0.
    if not unchanged or change != 0:
        raise AssertionError(f'Frozen prefix changed: parameter_equal={unchanged}, max_score_change={change}')
    return dict(history=history, calibrated_logit_offset=offset,
                frozen_parameters_equal=unchanged, prefix_score_max_change=change)
