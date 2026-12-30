#!/bin/bash
# Submits jobs from a login node, each waiting for the one before it: submit.sh <setup|embed|model> ...
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a
source .env
set +a
mkdir -p logs
previous=
for job in "$@"; do
    previous=$(sbatch --parsable ${previous:+--dependency=afterok:$previous --kill-on-invalid-dep=yes} "scripts/leonardo/$job.sbatch")
    echo "$job $previous"
done
