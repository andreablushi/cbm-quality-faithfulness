# Concept quality and faithfulness in concept bottleneck models

A concept bottleneck model (CBM) predicts concepts from an image, then the class from those concepts. An explanation is a subset of the concepts. It is faithful when fixing them is enough to fix the prediction. This project asks whether badly learned concepts make faithful explanations larger.

So far it runs the dense CBMs of [When Are Concept Bottleneck Model Explanations Faithful and Compact?](http://arxiv.org/abs/2610.06285) (Teso et al., 2026) on CUB, with probability and logit activations.

## Where the code comes from

The dataset loaders, the CBM training and the explanation algorithms come from [stefanoteso/ccbm](https://github.com/stefanoteso/ccbm), written by the authors of the paper. It is installed as a dependency, and none of its code is copied here. That repository has no license, so the Apache 2.0 license here covers only the code in this one.

## Setup

```bash
uv sync                                 # add --group embed to embed images, which installs torch
git config core.hooksPath .githooks     # ruff runs before a push
```

Extract [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) into `data/CUB_200_2011/`.

`uv.lock` pins the version of ccbm. Move to its latest one with `uv lock --upgrade-package ccbm`.

## Run

```bash
uv run --group embed python scripts/embed.py            # images to CLIP features, once per dataset
uv run python scripts/train.py model.activation=prob    # concept probe and linear layer, with their F1
uv run python scripts/explain.py model.activation=prob  # explanation sizes of TopK, EA+ and EA
uv run python scripts/report.py                         # tables and curves of every finished run
```

`model.activation=logit` runs the other model, and any key in `configs/` can be overridden the same way.

Each run is kept in `outputs/<stage>/<model>/` with its config, its command and the commit it ran on. A finished run is never repeated: delete its folder to run it again. The report is in `outputs/report/`.

## Run on Leonardo

```bash
cp .env.example .env    # then fill it in
scripts/leonardo/submit.sh setup embed model
```

The jobs run one after the other. `setup` builds the environment and downloads the data into `$WORK`, `embed` uses one GPU, and `model` trains, explains and reports on the free serial partition. Logs are in `logs/`.
