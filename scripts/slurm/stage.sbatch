#!/bin/bash
#SBATCH --partition=lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --output=logs/%x-%j.out
# Runs one script, queued by submit.sh: stage.sbatch <train|infer|explain|evaluate|pipeline|report> [flags] [key=value ...]
set -euo pipefail
source scripts/slurm/utils/env.sh
"$UV_PROJECT_ENVIRONMENT/bin/python" "scripts/$1.py" "${@:2}"
