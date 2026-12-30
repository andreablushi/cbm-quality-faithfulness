"""The folder each stage run writes, and the record of what produced it."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from omegaconf import OmegaConf

from cbm_quality_faithfulness.configs.schema import Config

EMBED = "embed"
TRAIN = "train"
EXPLAIN = "explain"
REPORT = "report"

RECORD_FILE = "run.json"


def embed_run_directory(config: Config) -> Path:
    """Return where the features of the config's dataset are kept.

    Args:
        config: The run's config.

    Returns:
        directory: The folder, there only once the run finished.
    """
    return Path(config.output_root) / EMBED / config.dataset.name


def model_run_directory(config: Config, stage: str) -> Path:
    """Return where one stage keeps its run of the config's model.

    Args:
        config: The run's config.
        stage: The stage, `TRAIN` or `EXPLAIN`.

    Returns:
        directory: The folder, there only once the run finished.
    """
    variant = f"{config.dataset.name}-{config.model.activation}-dense"
    return Path(config.output_root) / stage / variant


def read_git_output(*arguments: str) -> str:
    """Return what a git command prints.

    Args:
        arguments: The command, without `git`.

    Returns:
        output: The printed text, stripped.
    """
    return subprocess.run(
        ["git", *arguments], capture_output=True, text=True, check=True
    ).stdout.strip()


@contextmanager
def open_stage_run(directory: Path, config: Config) -> Iterator[Path]:
    """Open a fresh folder that becomes the run's only if the block completes.

    Args:
        directory: Where the finished run is kept.
        config: The run's config, saved with it.

    Yields:
        partial: The folder to write the run's files into.
    """
    partial = directory.with_name(f"{directory.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    OmegaConf.save(config, partial / "config.yaml", resolve=True)
    record = {
        "command": sys.argv,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": read_git_output("rev-parse", "HEAD"),
        "git_dirty": bool(read_git_output("status", "--porcelain")),
    }
    (partial / RECORD_FILE).write_text(json.dumps(record, indent=2) + "\n")
    yield partial
    partial.rename(directory)
