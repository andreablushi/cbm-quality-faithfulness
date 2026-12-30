# Concept quality and faithfulness in concept bottleneck models

A concept bottleneck model (CBM) predicts concepts from an image, then the class from those concepts. An explanation is a subset of the concepts. It is faithful when fixing them is enough to fix the prediction. This project asks whether badly learned concepts make faithful explanations larger.

So far it runs the dense CBMs of [When Are Concept Bottleneck Model Explanations Faithful and Compact?](http://arxiv.org/abs/2610.06285) (Teso et al., 2026) on CUB, with probability and logit activations.

## Where the code comes from

The dataset loaders, the CBM training and the explanation algorithms come from [stefanoteso/ccbm](https://github.com/stefanoteso/ccbm), written by the authors of the paper. It is installed as a dependency, and none of its code is copied here. That repository has no license, so the Apache 2.0 license here covers only the code in this one.

## Setup

```bash
uv sync                                 # add --group clip to encode images, which installs torch
git config core.hooksPath .githooks     # ruff runs before a push
```

Extract [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) into `data/CUB_200_2011/`. `configs/dataset/` also has CelebA, Derm7pt and WBCAtt, picked with `dataset=celeba` and so on, which have not been run yet.

`uv.lock` pins the version of ccbm. Move to its latest one with `uv lock --upgrade-package ccbm`.

## Run

```bash
uv run --group clip python scripts/train.py --clip-only # images to CLIP features, once per dataset
uv run python scripts/train.py model.activation=prob    # concept probe and linear layer
uv run python scripts/evaluate.py model.activation=prob # EA+ explanations, concept quality and accuracy
uv run python scripts/report.py                         # table and curves of every finished evaluation
```

`model.activation=logit` runs the other model, `explainer=ea` and the others in `configs/explainer/` evaluate it with another algorithm, and any key in `configs/` can be overridden the same way.

Each run is kept in `outputs/<stage>/<run_name>/`, with one folder per explainer inside an evaluation, with its config. A finished run is never repeated: delete its folder to run it again. The report is in `outputs/report/`.

## Run on Leonardo

```bash
cp .env.example .env    # then fill it in
scripts/slurm/utils/submit.sh setup
scripts/slurm/utils/submit.sh train --clip-only
scripts/slurm/utils/submit.sh train model.activation=prob
scripts/slurm/utils/submit.sh evaluate model.activation=prob
scripts/slurm/utils/submit.sh report
```

Submit each job once the one before it has finished. `setup` builds the environment and downloads the data into `$WORK`, `--clip-only` uses one GPU, and the rest runs on the free serial partition. Logs are in `logs/`.
