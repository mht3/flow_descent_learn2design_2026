"""FlowGD: warm starts from a flow-matching model, then batched gradient descent (Adam, cosine lr with warm restarts) on the simulator, then a final exploit phase of the best designs we have seen.

Learn2Design-2026 submission (Matt Taylor).

"""

import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from dfbench import OptimizationAlgorithm, j2t, t2j
import jax
import jax.numpy as jnp

FLOW = Path(__file__).with_name("flow.pt")
GROUPS = ("hard", "soft", "detector")  # the three optical-power constraint groups
PERIOD_BS = 180.0 / math.cos(math.radians(45.0))  # 254.558 deg
Z_CLIP = 16.0                          # the Objective's logit space is clipped at logit(1 - 1e-7) = 16.12


# tokens for the diffusion transformer
PROPS = ["reflectivity", "tuning", "mass", "db", "angle", "length", "power"]
TYPES = "ABCDEFGH" + "LSDH"
FACES = {"ml": 1, "mr": 2, "mt": 3, "mb": 4, "m": 5}  # 0 = none; 5 = boundary mirror facing the grid
N_FEATS = 8  # prop, pattern, row, col, owner, face, across, coupled


def label_of(pair):
    component, prop = pair if isinstance(pair[0], str) else pair[0]
    return f"{prop}:{re.sub(r'[0-9]+', '#', component)}"


def parse_topology(topology, size):
    interior = [f"{r}{c}" for r in range(1, size + 1) for c in range(1, size + 1)]
    ring = ([f"0{c}" for c in range(1, size + 1)]
            + [x for r in range(1, size + 1) for x in (f"{r}0", f"{r}{size + 1}")]
            + [f"{size + 1}{c}" for c in range(1, size + 1)])
    centers, boundary = topology.split("-")
    return dict(zip(interior, centers)) | dict(zip(ring, boundary))


def _cell(name):
    m = re.search(r"(\d)(\d)", name)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def _neighbor(cell, face, size):
    r, c = cell
    if face == 1: return (r, c - 1)
    if face == 2: return (r, c + 1)
    if face == 3: return (r - 1, c)
    if face == 4: return (r + 1, c)
    if face == 5: 
        return (max(1, min(size, r)), max(1, min(size, c)))
    return cell


def tokenize(pairs, topology, size, patterns):
    """Maps a topology to a vector of tokens for input to the Flow matching model."""
    types = parse_topology(topology, size)
    code = lambda cell: TYPES.index(types[f"{cell[0]}{cell[1]}"]) + 1 if f"{cell[0]}{cell[1]}" in types else 0
    out = torch.zeros(len(pairs), N_FEATS, dtype=torch.long)
    for i, pair in enumerate(pairs):
        coupled = not isinstance(pair[0], str)
        component, prop = pair[0] if coupled else pair
        pattern = re.sub(r"[0-9]+", "#", component)
        first = component.split("_")[0]
        stem = re.sub(r"[0-9]+.*", "", first)
        face = FACES.get(stem, 0) if prop != "mass" else 0
        cell = _cell(first)
        across = _cell(component.split("_")[1]) if "_" in component else _neighbor(cell, face, size)
        out[i] = torch.tensor([PROPS.index(prop) + 1, patterns.get(pattern, 0), cell[0], cell[1],
                               code(cell), face, code(across), int(coupled)])
    return out


class TokenEmbedding(nn.Module):
    def __init__(self, dim, n_patterns):
        super().__init__()
        sizes = [len(PROPS) + 1, n_patterns + 1, 8, 8, len(TYPES) + 1, 6, len(TYPES) + 1, 2]
        self.tables = nn.ModuleList(nn.Embedding(n, dim) for n in sizes)
        self.value = nn.Linear(1, dim)

    def forward(self, x, feats):
        h = self.value(x.unsqueeze(-1))
        for k, table in enumerate(self.tables):
            h = h + table(feats[..., k])
        return h


class FourierEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(dim // 2))

    def forward(self, t):
        f = 2 * math.pi * t[:, None] * self.weights[None]
        return torch.cat([f.sin(), f.cos()], -1)


class Conditioning(nn.Module):
    """Classifier free guidance
    """

    def __init__(self, dim, cond_loss=True):
        super().__init__()
        self.time, self.loss = FourierEncoder(dim), FourierEncoder(dim)
        self.null = nn.Parameter(torch.zeros(dim))
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t, y=None):
        h = self.time(t) + (self.loss(y) if y is not None else self.null.expand(len(t), -1))
        return self.mlp(F.silu(h))


class DiTLayer(nn.Module):
    """Diffusion-transformer layer"""

    def __init__(self, dim, heads, dropout=0.0):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, elementwise_affine=False), nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=dropout)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.ada = nn.Linear(dim, 6 * dim)

    def forward(self, h, c, mask):
        g1, b1, a1, g2, b2, a2 = self.ada(F.silu(c))[:, None].chunk(6, -1)
        u = self.norm1(h) * (1 + g1) + b1
        h = h + a1 * self.attn(u, u, u, key_padding_mask=~mask, need_weights=False)[0]
        return h + a2 * self.ff(self.norm2(h) * (1 + g2) + b2)


class TokenDiT(nn.Module):
    def __init__(self, dim=256, depth=6, heads=8, n_patterns=64, cond_loss=True, dropout=0.0):
        super().__init__()
        self.embed = TokenEmbedding(dim, n_patterns)
        self.cond = Conditioning(dim, cond_loss)
        self.layers = nn.ModuleList(DiTLayer(dim, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def forward(self, x, t, feats, mask, y=None):
        h = self.embed(x, feats)
        c = self.cond(t, y)
        for layer in self.layers:
            h = layer(h, c, mask)
        return self.head(self.norm(h)).squeeze(-1)


class Adam:
    """Adam with cosine annealing and warm restarts (SGDR)
    SGDR helps us hop out of local minimum for highly nonconvex optimization landscapes like this problem.

    Cosine annealing with warm starts docs if interested:  https://docs.pytorch.org/docs/2.14/generated/torch.optim.lr_scheduler.CosineAnnealingWarmRestarts.html
    (I'm a pytorch fan and not as familiar with jax so I mostly use j2t for my code ;))
    """

    def __init__(self, x, lr, lr_min, period):
        self.m, self.v = torch.zeros_like(x), torch.zeros_like(x)
        self.t = torch.zeros(x.shape[0], 1, dtype=x.dtype)
        self.lr, self.lr_min, self.period = lr, lr_min, period

    def rate(self):
        # cycle i lasts period * 2**i steps. The lr falls from lr to lr_min over a cycle, then snaps back to lr.
        cycle = torch.floor(torch.log2(self.t / self.period + 1 + 1e-9))
        length = self.period * 2 ** cycle
        done = (self.t - (length - self.period)) / length
        return self.lr_min + (self.lr - self.lr_min) * 0.5 * (1 + torch.cos(math.pi * done))

    def step(self, x, grad, lr=None):
        grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        grad = grad / grad.norm(dim=-1, keepdim=True).clamp_min(1.0)
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad * grad
        m, v = self.m / (1 - 0.9 ** self.t), self.v / (1 - 0.999 ** self.t)
        lr = self.rate() if lr is None else lr
        return (x - lr * m / (v.sqrt() + 1e-8)).clamp(-Z_CLIP, Z_CLIP)

    def reset(self, rows):
        self.m[rows], self.v[rows], self.t[rows] = 0.0, 0.0, 0.0

    def moments(self, row):
        return self.m[row].clone(), self.v[row].clone(), self.t[row].clone()

    def restore(self, row, moments):
        self.m[row], self.v[row], self.t[row] = moments


def periods_of(pairs):
    """Some parameters are periodic, so we can pair the symmetry, i.e. +/- 360 degrees
    """
    out = []
    for pair in pairs:
        component, prop = pair if isinstance(pair[0], str) else pair[0]
        beamsplitter = component.startswith("center") or component.endswith("bhbs")
        out.append((PERIOD_BS if beamsplitter else 180.0) if prop == "tuning" else 180.0 if prop == "angle" else 0.0)
    return torch.tensor(out, dtype=torch.float64)


def distance(a, b, period):
    """How different two designs are. RMS over the parameters of the difference as a fraction of the range.
    """
    d = torch.sigmoid(a) - torch.sigmoid(b)
    turn = period > 0
    d[..., turn] = torch.remainder(720.0 * d[..., turn] / period[turn] + 0.5, 1.0) - 0.5  # tunings and angles are bounded to [-360, 360]
    return d.pow(2).mean(-1).sqrt()


class Archive:
    """Store best designs found so far for checkpointing restarts. Each design is kept with the Adam moments it was reached with.
    With a period it keeps only designs that are more than min_dist apart (the better one of two close designs), so it holds different
    designs. Without one it keeps the lowest losses, which are usually the last few steps of one config.
    """

    def __init__(self, capacity=16, period=None, min_dist=0.3):
        self.items, self.capacity, self.period, self.min_dist = [], capacity, period, min_dist

    def add(self, x, loss, feasible, adam=None):
        keep = feasible & torch.isfinite(loss)
        for i in torch.nonzero(keep).flatten().tolist():
            if len(self.items) == self.capacity and float(loss[i]) >= self.items[-1][0]:
                continue
            if self.period is not None and self.items:
                close = distance(torch.stack([item[1] for item in self.items]), x[i], self.period) <= self.min_dist
                if any(item[0] <= float(loss[i]) for item, near in zip(self.items, close) if near):
                    continue
                self.items = [item for item, near in zip(self.items, close) if not near]
            self.items.append((float(loss[i]), x[i].clone(), adam.moments(i) if adam else None))
        self.items.sort(key=lambda item: item[0])
        del self.items[self.capacity:]

    def draw(self, n, rng, temperature=0.3):
        values = torch.tensor([item[0] for item in self.items], dtype=torch.float64)
        picks = torch.multinomial(torch.softmax(-(values - values.min()) / temperature, 0), n, replacement=True, generator=rng)
        return torch.stack([self.items[i][1] for i in picks.tolist()])



def auto_batch(obj, size, grad):
    """Largest batch <= ``size`` whose (gradient or value-only) warmup fits in GPU memory."""
    while True:
        try:
            (obj.warmup_vmap_value_and_grad_aux if grad else obj.warmup_vmap_value_aux)(batch_size=size)
            return size
        except Exception as error:
            if size <= 1 or "RESOURCE_EXHAUSTED" not in str(error):
                raise
            size //= 2


def make_energy(obj, margin, rho, grad):

    raw = obj.value_function_aux(unbounded=True)
    thresholds = {g: float(v) for g, v in obj.power_thresholds.items()}

    def energy(params):
        loss, aux = raw(params)
        total = aux["sensitivity_loss"]
        for g in GROUPS:
            excess = jnp.sum(jnp.maximum(jnp.reshape(aux["power_values"][g], (-1,)) / (margin * thresholds[g]) - 1.0, 0.0))
            total = total + 0.5 * rho * excess ** 2
        return total, (loss, aux["is_feasible"], aux)

    batched = jax.jit(jax.vmap(jax.value_and_grad(energy, has_aux=True) if grad else energy))

    def run(x):
        out = batched(t2j(x))
        (value, (loss, feasible, aux)), slope = out if grad else (out, None)
        return j2t(value).double(), None if slope is None else j2t(slope).double(), j2t(loss).double(), j2t(feasible).bool(), aux

    return run


# finally the actual algorithm definition. main function the comp cares about
class FlowGD(OptimizationAlgorithm):
    algorithm_str = "flow_gd"

    def __init__(self, checkpoint=FLOW):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = TokenDiT(**ck["kwargs"]).to(self.device).eval()
        self.model.load_state_dict(ck["state_dict"])
        self.patterns, self.stats = ck["patterns"], ck["stats"]
        self.targets = ck["target_losses"]

    @torch.no_grad()
    def sample(self, pairs, topology, size, n, rng, w, steps, y="corpus"):

        feats = tokenize(pairs, topology, size, self.patterns)[None].expand(n, -1, -1).to(self.device)
        mask = torch.ones(n, feats.shape[1], dtype=torch.bool, device=self.device)
        x = torch.randn(n, feats.shape[1], generator=rng).to(self.device)
        if y == "corpus":
            y = self.targets[torch.randint(len(self.targets), (n,), generator=rng)].to(self.device)
        elif isinstance(y, (tuple, list)):
            windows = torch.tensor(y if isinstance(y[0], (tuple, list)) else [y], dtype=torch.float32)  # (k, 2) means and stds
            pick = windows[torch.randint(len(windows), (n,), generator=rng)]
            y = (pick[:, 0] + pick[:, 1] * torch.randn(n, generator=rng)).to(self.device)
        elif y is not None:
            y = torch.full((n,), float(y), device=self.device)
        for k in range(steps):  # Euler integration of the guided velocity field
            t = torch.full((n,), k / steps, device=self.device)
            u = self.model(x, t, feats, mask, y)
            if y is not None and w != 1.0:
                u = (1 - w) * self.model(x, t, feats, mask, None) + w * u
            x = x + u / steps
        labels = [label_of(p) for p in pairs]
        mean = torch.tensor([self.stats.get(k, (0.0, 8.0))[0] for k in labels], dtype=torch.float64)
        std = torch.tensor([self.stats.get(k, (0.0, 8.0))[1] for k in labels], dtype=torch.float64)
        return (x.cpu().double() * std + mean).clamp(-Z_CLIP, Z_CLIP)

    def optimize(self, objective, init_params=None, random_seed=None, population=16, probe=512, learning_rate=0.2,
                 margin=0.98, rho=1.0, generation=100, flow_w=1.5, flow_y=(0.0,0.5), flow_steps=100,
                 lr_min=0.02, lr_period=100, polish_at=0.9, polish_lr=0.05, polish_best=2, donor_best=3, min_dist=0.3):
        obj = objective
        seed, _ = self.prepare(obj, unbounded=True, random_seed=random_seed)
        rng = torch.Generator().manual_seed(seed)
        pairs = obj.optimization_pairs
        spec = obj.problem_spec.get("params", obj.problem_spec)
        topology, size = spec["topology"], int(spec["size"])
        draw = lambda n: self.sample(pairs, topology, size, n, rng, flow_w, flow_steps, flow_y)

        # find the batch sizes the GPU can take with and without gradients. I have a 5090 so the batch size I can take is much smaller.
        batch = auto_batch(obj, population, grad=True)
        value_batch = auto_batch(obj, min(probe, 4 * batch), grad=False)
        obj.start_logging()
        energy, value_energy = make_energy(obj, margin, rho, grad=True), make_energy(obj, margin, rho, grad=False)
        archive, diverse = Archive(), Archive(period=periods_of(pairs), min_dist=min_dist)
        adam = None  # there is no optimizer yet while the flow samples are scored

        def evaluate(x, fn):
            value, grad, loss, feasible, aux = fn(x)
            obj.log_evaluation(params=t2j(x), loss=t2j(loss), aux=aux)
            archive.add(x, loss, feasible, adam)
            diverse.add(x, loss, feasible, adam)
            return torch.nan_to_num(value, nan=float("inf")), grad

        # Sampling from flow model is cheap. Let's take advantage! We will pick a starting point that is the best M out of N samples.
        candidates = draw(probe)
        if init_params is not None:
            candidates[0] = j2t(init_params).double().reshape(-1)
        padded = torch.cat([candidates, candidates[-1:].expand((-len(candidates)) % value_batch, -1)])
        scores = torch.cat([evaluate(chunk, value_energy)[0] for chunk in padded.split(value_batch)])[:len(candidates)]
        x = candidates[scores.argsort()[:batch]]

        # Descent with restarts.
        adam = Adam(x, learning_rate, lr_min, lr_period)
        best = torch.full((batch,), float("inf"), dtype=x.dtype)
        stalled = torch.zeros(batch, dtype=torch.bool)
        since = 0
        polishing = False
        while not obj.budget_exceeded:
            value, grad = evaluate(x, energy)
            if not polishing and obj.time_progress_fraction >= polish_at:
                # Polish for the rest of the time. Default the last 10% of our 4 hr budget. 
                polishing = True
                # The first polish_best configs go onto the best designs, the others onto different designs.
                top = archive.items[:polish_best]
                for item in diverse.items:
                    if len(top) < batch and all(distance(item[1], other[1], diverse.period) > min_dist for other in top):
                        top.append(item)
                for row, (_, design, moments) in enumerate(top):
                    x[row] = design
                    adam.reset(row) if moments is None else adam.restore(row, moments)
                if top:
                    value, grad = evaluate(x, energy)
            if polishing:
                # By polish I mean that we choose the best configs found so far and exploit with no random restarts!
                done = (obj.time_progress_fraction - polish_at) / (1 - polish_at)
                x = adam.step(x, grad, lr=polish_lr * 0.5 * (1 + math.cos(math.pi * done))) 
                continue
            stalled &= ~(value < best - 1e-3)
            best = torch.minimum(best, value)
            x = adam.step(x, grad)
            since += 1
            if since < generation:
                continue
            stalled[best.argmin()] = False
            rows = torch.nonzero(stalled).flatten()
            if len(rows):
                fresh = draw(len(rows))
                if diverse.items:
                    # Most restarts start from different designs. About donor_best in 16 start from the best designs, to exploit those a bit more.
                    donors = diverse.draw(len(rows), rng)
                    near_best = torch.rand(len(rows), generator=rng) < donor_best / 16
                    donors = torch.where(near_best[:, None], archive.draw(len(rows), rng), donors)
                    kick = 0.5 * torch.randn(donors.shape, generator=rng, dtype=x.dtype) * (torch.rand(donors.shape, generator=rng) < 0.1)
                    use_donor = torch.rand(len(rows), generator=rng) < 0.5
                    fresh = torch.where(use_donor[:, None], donors + kick, fresh)
                x[rows] = fresh.clamp(-Z_CLIP, Z_CLIP)
                adam.reset(rows)
                best[rows] = float("inf")
            stalled[:] = True
            since = 0
