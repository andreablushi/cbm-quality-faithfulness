#!/bin/bash
#SBATCH --job-name=cbm-setup
#SBATCH --partition=lrd_all_serial
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Builds the venv and downloads CUB and the CLIP weights, which the compute nodes cannot reach.
set -euo pipefail
source scripts/leonardo/env.sh
export HF_HUB_OFFLINE=0
uv sync --frozen --no-default-groups --group embed
"$UV_PROJECT_ENVIRONMENT/bin/python" -c 'import open_clip; open_clip.create_model("ViT-L-14-quickgelu", pretrained="openai")'
if [[ ! -d $CBM_DATA_ROOT/CUB_200_2011 ]]; then
    partial=$CBM_DATA_ROOT/CUB_200_2011.partial
    rm -rf "$partial"
    mkdir -p "$partial"
    curl -fsSL https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz | tar -xz -C "$partial"
    mv "$partial" "$CBM_DATA_ROOT/CUB_200_2011"
fi
