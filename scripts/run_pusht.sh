#!/usr/bin/env bash
# Reproduce the HamJEPA PushT result: direct CEM vs hop planning at 50 and 75 steps (200 episodes).
# Run from the HamJEPA repository root (github.com/tmz-lab/hjepa), with this repo on PYTHONPATH:
#   export PYTHONPATH=/path/to/Short_Hops_WM:$PYTHONPATH
#   bash /path/to/Short_Hops_WM/scripts/run_pusht.sh <hamjepa_pusht.ckpt>
set -euo pipefail
CKPT=$1; HERE=$(cd "$(dirname "$0")/.." && pwd)
CACHE=${CACHE:-latents/pusht.pt}
cp "$HERE/configs/hop_planner.yaml" config/eval/solver/hop_planner.yaml
[[ -f $CACHE ]] || python -m short_hops.build_cache "$CKPT" "$CACHE" --dataset pusht_expert_train
for off in 50 75; do
  for b in 0 50 100 150; do
    common="-cn pusht policy=$CKPT eval.num_eval_total=200 eval.batch_offset=$b eval.goal_offset_steps=$off eval.eval_budget=$((2*off))"
    python eval.py $common output.filename=direct_L$off.txt
    python eval.py $common solver=hop_planner solver.cache=$CACHE output.filename=hops_L$off.txt
  done
done
echo "Results: direct_L*.txt and hops_L*.txt next to the checkpoint."
