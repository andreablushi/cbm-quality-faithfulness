#!/bin/bash
#SBATCH --job-name=cbm-model
#SBATCH --partition=lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --output=logs/%x-%j.out
# Trains and explains the model of each activation, then writes the report.
set -euo pipefail
source scripts/leonardo/env.sh
for activation in prob logit; do
    "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/train.py "model.activation=$activation"
    "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/explain.py "model.activation=$activation"
done
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/report.py
