#!/usr/bin/env python3
"""Run the model1 DDCO solver for the two-species 1:3 density case."""

import sys
from pathlib import Path

CASE_DIRECTORY = Path(__file__).resolve().parent
SIMULATION_ROOT = CASE_DIRECTORY.parent
CODE_ROOT = SIMULATION_ROOT.parent
sys.path.insert(0, str(SIMULATION_ROOT))

from ddco_common import SimulationConfig, run_simulation


def main() -> None:
    """Purpose: Configure the 1:3 model1 case. Inputs: command-line runtime options. Output: saved DDCO trajectories and moments."""

    config = SimulationConfig(
        case_key="2sp_1_3",
        species_names=("A", "B"),
        masses_mp=(1.0, 3.0),
        densities_m3=(1.0e24, 3.0e24),
        model_kind="model1",
        training_directory=CODE_ROOT / "training" / "2sp_1_3_model1",
        pdf_directory=CODE_ROOT / "MD_to_pdf" / "velocity_pdf_gridmid_npy",
        output_directory=CASE_DIRECTORY / "results",
    )
    run_simulation(config)


if __name__ == "__main__":
    main()
