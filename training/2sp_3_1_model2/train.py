#!/usr/bin/env python3
"""Train the general rank-four DDCO kernels for the two-species 3:1 case."""

import sys
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TRAINING_ROOT))

from training_common import CaseConfig, run_training

NUM_SEP_AA = 4
NUM_SEP_BB = 4
NUM_SEP_AB = 4


def main() -> None:
    """Purpose: Configure and run model2 training. Inputs: command-line step count and environment controls. Output: checkpoints and loss files."""

    code_root = Path(__file__).resolve().parents[2]
    config = CaseConfig(
        key="2sp_3_1",
        species_names=("A", "B"),
        masses_mp=(1.0, 3.0),
        particle_counts=(3_000_000, 1_000_000),
        densities_m3=(3.0e24, 1.0e24),
        data_directory=code_root / "MD_simulation" / "2sp_3_1",
    )
    assert NUM_SEP_AA == NUM_SEP_BB == NUM_SEP_AB == 4
    run_training(config, "model2", Path(__file__).resolve().parent)


if __name__ == "__main__":
    main()
