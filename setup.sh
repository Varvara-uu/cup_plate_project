#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
mkdir -p vendor
if [[ ! -d vendor/mujoco_menagerie/.git ]]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git vendor/mujoco_menagerie
  git -C vendor/mujoco_menagerie sparse-checkout set universal_robots_ur5e
fi
mkdir -p logs
git -C vendor/mujoco_menagerie rev-parse HEAD > logs/menagerie_commit.txt
python -m pip freeze > logs/requirements.lock.txt
MUJOCO_GL=${MUJOCO_GL:-egl} python -m cup_project.cli preflight
