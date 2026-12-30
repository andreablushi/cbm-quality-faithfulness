#!/bin/bash
# Submits one job from a login node: submit.sh <setup|train|evaluate|report> [flags] [key=value ...]
set -euo pipefail
cd "$(dirname "$0")/../../.."
set -a
source .env
set +a
mkdir -p logs
if [[ $1 == setup ]]; then
    job=(scripts/slurm/setup.sbatch)
elif [[ " $* " == *" --clip-only "* ]]; then
    job=(--partition=boost_usr_prod --gres=gpu:1 --time=03:00:00 --mem=60G scripts/slurm/stage.sbatch "$@")
else
    job=(scripts/slurm/stage.sbatch "$@")
fi
sbatch --job-name="cbm-$1" "${job[@]}"
