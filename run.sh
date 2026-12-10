#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export MUJOCO_GL=${MUJOCO_GL:-egl}
mkdir -p logs runs/eval
p=(python -m cup_project.cli)
case "${1:-}" in
  ppo)
    "${p[@]}" train-rl --recipe configs/ppo_base.json --out runs/ppo_base 2>&1 | tee logs/ppo_base.log
    "${p[@]}" train-rl --recipe configs/ppo_low_lr.json --out runs/ppo_low_lr 2>&1 | tee logs/ppo_low_lr.log
    for x in base low_lr; do "${p[@]}" evaluate --kind rl --checkpoint runs/ppo_${x}/last.zip --seed 50000 --episodes 50 --out runs/eval/ppo_${x}.json; done;;
  data)
    expert="${2:?Specify base or low_lr after reviewing validation results}"
    [[ "$expert" == base || "$expert" == low_lr ]]
    ck="runs/ppo_${expert}/last.zip";gate="runs/eval/ppo_${expert}.json"
    "${p[@]}" collect --checkpoint "$ck" --gate "$gate" --out data/train --episodes 100 --seed 1000 --max-attempts 500
    "${p[@]}" collect --checkpoint "$ck" --gate "$gate" --out data/val --episodes 20 --seed 10000 --max-attempts 100
    "${p[@]}" collect --checkpoint "$ck" --gate "$gate" --out data/aug_train --episodes 100 --seed 3000 --max-attempts 500 --scene-bank configs/scenes_train.json;;
  bc)
    "${p[@]}" train-bc --train data/train --val data/val --limit 100 --no-proprio --out runs/baseline
    for n in 25 50 100; do "${p[@]}" train-bc --train data/train --val data/val --limit "$n" --proprio --out runs/proprio_${n}; done
    "${p[@]}" train-bc --train data/aug_train --val data/val --limit 100 --proprio --out runs/augmented;;
  selection|test)
    phase="$1";expert="${2:?Specify chosen expert}"
    [[ "$expert" == base || "$expert" == low_lr ]]
    seed=50000;[[ "$phase" == test ]] && seed=90000
    for x in baseline proprio_25 proprio_50 proprio_100 augmented; do
      "${p[@]}" evaluate --kind bc --checkpoint runs/$x/best.ts --seed "$seed" --episodes 50 --scene-bank configs/scenes_$phase.json --out runs/eval/${phase}_$x.json --video-dir runs/videos/${phase}_$x
    done
    "${p[@]}" evaluate --kind rl --checkpoint runs/ppo_${expert}/last.zip --seed "$seed" --episodes 50 --scene-bank configs/scenes_$phase.json --out runs/eval/${phase}_rl.json --video-dir runs/videos/${phase}_rl;;
  *) echo 'Usage: bash run.sh ppo | data base | bc | selection base | test base (or low_lr)';exit 1;;
esac
