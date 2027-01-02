#!/bin/bash
# Submits one job per model of an experiment, JOBS successive ones (default 1) each: submit.sh <setup|train|infer|explain|evaluate|pipeline|report> [flags] [key=value ...]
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
runs=("")
if [[ " $* " != *" --clip-only "* && $* =~ experiment=([^ ]+) ]]; then
    while IFS=": " read -r key values; do
        grid=()
        for run in "${runs[@]}"; do
            for value in ${values//,/ }; do grid+=("$run $key=$value"); done
        done
        runs=("${grid[@]}")
    done < <(sed -n '/^    params:/,$p' "configs/experiment/${BASH_REMATCH[1]}.yaml" | grep -E '^ +[a-z]' | tail -n +2)
fi
for run in "${runs[@]}"; do
    for ((number = 0; number < ${JOBS:-1}; number++)); do
        sbatch --job-name="cbm-$1${run// /-}" --dependency=singleton "${job[@]}" $run
    done
done
