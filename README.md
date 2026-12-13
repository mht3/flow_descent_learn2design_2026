# Flow Descent for Gravitational-Wave Detector Design

![Flow paths from Gaussian noise to detector designs conditioned on topology and target loss](assets/flow_teaser.png)

Our ninth-place Learn2Design 2026 Round 3 solver screens 512 flow-generated designs, refines up to 16 with Adam, and restarts stalled trajectories from fresh samples or perturbed feasible designs. The final 10% of the time budget polishes the best designs found. [Download the submitted checkpoint (28 MiB)](flow.pt?raw=true).

![Guidance-scale ablation across ten Round 4 topologies. At the submitted weight of 1.5, mean best feasible loss falls from 2.06 to 0.81 after 25 Adam steps.](assets/guidance_scale.png)

## Install

Run these commands from the repo root on Linux with a CUDA 13-capable NVIDIA driver.

```bash
conda env create -f environment.yml
conda activate flow-descent
```

In an existing Python 3.12 environment, run `python -m pip install -r requirements.txt`.

## Usage

Generate one warm start with the submitted checkpoint. The file contains the topology, parameter names, unbounded logits, and bounded physical settings.

```bash
python run_flow.py sample --topology-seed 23618854 --out warm_start.pt
```

Run the Round 3 solver on the same topology for ten minutes and print its best feasible loss. The competition used four hours per topology.

```bash
python run_flow.py optimize --topology-seed 23618854 --seconds 600
```

To retrain, save the organizers’ corpus as `dataset.h5`. The command holds out topology orbits, augments training designs with rotations, allowed reflections, and periodic parameter shifts, and saves the best validation checkpoint. [Download Differometor-30k](https://raw.githubusercontent.com/artificial-scientist-lab/Learn2Design-2026/f071e0b2d667c0613e54d99cd78c110c04776d73/dataset/dataset.h5)

```bash
python train_flow.py --dataset dataset.h5 --out flow_retrained.pt
```

Use the notebook to time 512 samples at two target losses and watch the guidance curves update during Adam refinement. The default compares five weights on one topology with 32 proposals per weight and 25 Adam steps. Set `poster_budget = True` to regenerate the ten-topology figure with 512 proposals per weight. [Evaluate the flow](evaluate_flow.ipynb)
