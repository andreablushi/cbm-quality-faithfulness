#!/bin/bash
#SBATCH --job-name=cbm-embed
#SBATCH --partition=boost_usr_prod
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=logs/%x-%j.out
# Embeds the images on one GPU.
set -euo pipefail
source scripts/leonardo/env.sh
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/embed.py
