# Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models

**Tal Oved, Lior Wolf** · Tel Aviv University · [arXiv:2612.11606](https://arxiv.org/abs/2612.11606) · [Project page](https://taloved1.github.io/Short_Hops_WM/)

JEPA world models plan well at the short horizon they were trained on and fail when the goal is
further away. This repository plans over a graph of offline data and lets the frozen world model
plan only short hops toward graph waypoints. Nothing is trained.

On PushT, it raises HamJEPA's success at 50 steps from 29% to 70% and at 75 steps from 15% to 63%.

## Install

```bash
pip install -r requirements.txt
export PYTHONPATH=/path/to/Short_Hops_WM:$PYTHONPATH
```

You also need a JEPA world model and its evaluation script, e.g. [HamJEPA](https://github.com/tmz-lab/hjepa)
or [LeWM](https://github.com/lucas-maes/le-wm), and the [LeWM datasets](https://huggingface.co/collections/quentinll/lewm).

## Use

1. Encode the offline dataset once with the world model's encoder:

   ```bash
   python -m short_hops.build_cache model.ckpt latents/pusht.pt --dataset pusht_expert_train
   ```

2. Replace the benchmark's CEM solver with the hop planner. Copy `configs/hop_planner.yaml` into the
   world model's solver configs and run its evaluation with:

   ```bash
   python eval.py -cn pusht policy=model.ckpt solver=hop_planner solver.cache=latents/pusht.pt
   ```

`HopPlanner` (`short_hops/solver.py`) subclasses stable-worldmodel's `CEMSolver`, so it works with
any world model that exposes an encoder. The main settings are `hop` (5), `margin` (2), `phi` (2)
and `veto_blocks` (1; set to `null` when one block spans most of the latent space, e.g. LeWM on TwoRoom).

## Reproduce

```bash
bash scripts/run_pusht.sh hamjepa_pusht.ckpt   # direct planning vs hops, 50 and 75 steps
```

## Citation

```bibtex
@article{oved2026shorthops,
  title   = {Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models},
  author  = {Oved, Tal and Wolf, Lior},
  journal = {arXiv preprint arXiv:2612.11606},
  year    = {2026}
}
```
