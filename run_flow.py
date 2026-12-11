"""Generate a warm start or run the Round 3 solver on one detector topology."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import torch
from dfbench import Objective
from dfbench.problems import UIFOProblem

from submission import FLOW, FlowGD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sample", "optimize"))
    parser.add_argument("--topology-seed", type=int, default=23618854)
    parser.add_argument("--seed", type=int, default=506450585, help="Optimizer or sampler seed")
    parser.add_argument("--checkpoint", type=Path, default=FLOW)
    parser.add_argument("--out", type=Path, default=Path("warm_start.pt"), help="Sample output")
    parser.add_argument("--seconds", type=int, default=14400, help="Optimization time budget")
    args = parser.parse_args()

    problem = UIFOProblem(size=3, topology_seed=args.topology_seed, n_frequencies=50)
    solver = FlowGD(args.checkpoint)
    if args.mode == "sample":
        logits = solver.sample(
            problem.optimization_pairs,
            problem.topology_string,
            3,
            1,
            torch.Generator().manual_seed(args.seed),
            w=1.5,
            steps=100,
            y=(0.0, 0.5),
        )[0]
        lo, hi = torch.from_numpy(np.array(problem.bounds))
        torch.save(
            {
                "topology": problem.topology_string,
                "optimization_pairs": problem.optimization_pairs,
                "logits": logits,
                "bounded_params": lo + (hi - lo) * logits.sigmoid(),
            },
            args.out,
        )
        print(f"Saved {len(logits)} detector parameters to {args.out}")
    else:
        if args.seconds <= 0:
            parser.error("--seconds must be positive")
        objective = Objective(
            problem,
            max_time=args.seconds,
            save=["batched_loss", "batched_is_feasible"],
            save_params_history=False,
        )
        solver.optimize(objective, random_seed=args.seed)
        best = np.inf
        for losses, feasible in zip(objective.loss_history, objective.is_feasible_history):
            losses = np.asarray(losses)
            valid = np.asarray(feasible, dtype=bool) & np.isfinite(losses)
            best = min(best, losses[valid].min(initial=np.inf))
        print(f"Best feasible loss: {best:.6f} ({objective.eval_count} evaluations)")


if __name__ == "__main__":
    main()
