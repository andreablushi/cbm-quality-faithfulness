#!/bin/bash
# Submits JOBS successive jobs (default 1) of a stage: submit.sh <setup|train|infer|explain|evaluate|pipeline|report> [flags] [key=value ...]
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
for ((number = 0; number < ${JOBS:-1}; number++)); do
    sbatch --job-name="cbm-$1" --dependency=singleton "${job[@]}"
done
