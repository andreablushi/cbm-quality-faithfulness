"""Run the stages from training to scores for one model, or a grid of them."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    for stage in ("train", "infer", "explain", "evaluate"):
        script = Path(__file__).with_name(f"{stage}.py")
        subprocess.run([sys.executable, script, *sys.argv[1:]], check=True)
