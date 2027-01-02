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
uv run python scripts/train.py                          # concept probe and linear layer
uv run python scripts/infer.py                          # its concept activations and classes
uv run python scripts/explain.py                        # EA+ explanations of its classes
uv run python scripts/evaluate.py                       # scores of the model and its explanations
uv run python scripts/report.py                         # tables and figures of each experiment
```

`scripts/pipeline.py` runs train, infer, explain and evaluate in order, each reading what the ones before saved. Every script takes the same settings, and any key in `configs/` can be overridden:

```bash
uv run python scripts/pipeline.py                                          # the clean model
uv run python scripts/pipeline.py corruption.rate=0.2 corruption.seed=1    # one corrupted model
uv run python scripts/pipeline.py experiment=corruption_concept_labels     # the clean model and four corrupted ones
uv run python scripts/pipeline.py experiment=probe_regularization          # the clean model with a less and less regularized concept probe
uv run python scripts/pipeline.py experiment=corruption_confident_concepts # the corruption rates with a less regularized concept probe
```

Each file in `configs/experiment/` states every parameter that affects the results of its runs, so a changed default never alters it.

`model.activation=logit` runs the other model, and `explainer=ea` and the others in `configs/explainer/` explain it with another algorithm.

Corruption gives a wrong value to a share of the concept groups in the training labels, drawn for each image on its own, and flips concepts that have no group. A lower `model.training.probe_l2_strength` makes the concept probe more confident. Quality is always scored against the clean labels.

Leakage, disentanglement and impurity follow the code of [If Concept Bottlenecks are the Question, are Foundation Models the Answer?](https://arxiv.org/abs/2504.19774) (Debole et al., 2026), with its small bugs fixed. Concept confidence is the mean probability of the likeliest value of each concept group.

Each run is kept in `outputs/<experiment>/<stage>/<run_name>/`, or under `outputs/single/` without an experiment, with its config, explanations and their scores with one folder per explainer. A finished run is never repeated: delete its folder to run it again. Only the scores of the explanations, which take no time, are written each time. The report of an experiment is in its `report/` folder. From four runs at different corruption rates, it correlates the quality of the models with the size of their explanations. With several probe penalties, it has a table of the confidence, quality and explanation size of each model.

## Run on Leonardo

```bash
cp .env.example .env    # then fill it in
scripts/slurm/utils/submit.sh setup
scripts/slurm/utils/submit.sh train --clip-only
JOBS=2 scripts/slurm/utils/submit.sh pipeline experiment=corruption_concept_labels
scripts/slurm/utils/submit.sh report
```

Submit each job once the one before it has finished. `setup` builds the environment and downloads the data into `$WORK`, `--clip-only` uses one GPU, and the rest runs on the free serial partition. An experiment is submitted as one job per model. The serial partition gives a user 8 cores in total, so the jobs run one after the other there. It also stops a job after 4 hours, so `JOBS=2` queues two per model, the second skipping the finished stages. `SBATCH_PARTITION=boost_usr_prod SBATCH_TIMELIMIT=08:00:00` before the command runs all models at once on paid hours. Logs are in `logs/`.
