"""Train the loss-conditioned flow on symmetry-augmented Differometor-30k designs."""

import argparse
import copy
import math
import time
from pathlib import Path

import torch

from data import prepare_data
from submission import TokenDiT


class TrainingDiT(TokenDiT):
    """The submitted network with adaLN-Zero initialization and per-row label dropout."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for layer in [block.ada for block in self.layers] + [self.head]:
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    def forward(self, x, t, feats, mask, y):
        # A dropped label uses the same learned null vector as unconditional inference.
        labels = self.cond.loss(torch.nan_to_num(y))
        labels = torch.where(y.isnan()[:, None], self.cond.null, labels)
        cond = self.cond.mlp(torch.nn.functional.silu(self.cond.time(t) + labels))
        h = self.embed(x, feats)
        for layer in self.layers:
            h = layer(h, cond, mask)
        return self.head(self.norm(h)).squeeze(-1)


def flow_error(model, z, features, mask, labels, time_points, noise):
    position = time_points[:, None] * z + (1 - time_points[:, None]) * noise
    velocity = model(position, time_points, features, mask, labels)
    return ((velocity - (z - noise)).square() * mask).sum()


def train(data, out, epochs=45, eval_every=250, hours=2.5):
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {
        "dim": 256,
        "depth": 6,
        "heads": 8,
        "n_patterns": len(data["patterns"]),
        "cond_loss": True,
        "dropout": 0.1,
    }
    model = TrainingDiT(**kwargs).to(device)
    ema = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    n_train = data["n_train"]
    batch_size = 128
    steps_per_epoch = math.ceil(n_train / batch_size)
    total_steps = epochs * steps_per_epoch

    def multiplier(step):
        warmup = min(1.0, step / 500)
        return warmup * 0.5 * (1 + math.cos(math.pi * step / total_steps))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    labels = data["loss"]
    targets = labels[:n_train][labels[:n_train] <= 0.25].sort().values
    weights = torch.ones(n_train)
    validation = torch.arange(n_train, len(labels))
    rng = torch.Generator().manual_seed(123)
    times = torch.rand(len(validation), generator=rng)
    noise = torch.randn(len(validation), data["z"].shape[1], generator=rng)

    def batch(rows):
        ids = data["ids"][rows]
        return (
            data["z"][rows].to(device),
            data["feats"][ids].to(device),
            data["mask"][ids].to(device),
            labels[rows].to(device),
        )

    @torch.no_grad()
    def validate():
        error, tokens = 0.0, 0
        for start in range(0, len(validation), 512):
            s = slice(start, start + 512)
            z, features, mask, y = batch(validation[s])
            error += float(flow_error(ema, z, features, mask, y, times[s].to(device), noise[s].to(device)))
            tokens += int(mask.sum())
        return error / tokens

    step, stale = 0, 0
    best = math.inf
    start_time = time.monotonic()
    print(f"{n_train:,} training designs, {len(validation):,} held out", flush=True)
    for epoch in range(epochs):
        for rows in torch.multinomial(weights, n_train, replacement=False).split(batch_size):
            z, features, mask, y = batch(rows)
            t = torch.rand(len(rows), device=device)
            eps = torch.randn_like(z)
            y = y.masked_fill(torch.rand(len(rows), device=device) < 0.1, torch.nan)
            loss = flow_error(model, z, features, mask, y, t, eps) / mask.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            with torch.no_grad():
                for averaged, current in zip(ema.parameters(), model.parameters()):
                    averaged.lerp_(current, 1 - 0.999)
            step += 1
            if step % eval_every and step != total_steps:
                continue
            value = validate()
            print(f"Step {step:,}  validation loss {value:.5f}", flush=True)
            if value < best:
                best, stale = value, 0
                torch.save(
                    {
                        "state_dict": ema.state_dict(),
                        "model": "dit",
                        "kwargs": kwargs,
                        "patterns": data["patterns"],
                        "stats": data["stats"],
                        "target_losses": targets,
                        "val_loss": value,
                        "epoch": epoch,
                        "step": step,
                    },
                    out,
                )
            else:
                stale += 1
            if stale >= 200 or time.monotonic() - start_time >= hours * 3600:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Organizers' dataset.h5")
    parser.add_argument("--out", type=Path, default=Path("flow_retrained.pt"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--hours", type=float, default=2.5, help="Training budget after preprocessing")
    args = parser.parse_args()
    if min(args.epochs, args.eval_every, args.hours) <= 0:
        parser.error("epochs, eval-every and hours must be positive")
    train(prepare_data(args.dataset), args.out, args.epochs, args.eval_every, args.hours)
