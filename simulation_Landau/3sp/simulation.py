#!/usr/bin/env python3
"""Run classical Landau dynamics for the equal-density three-species case."""

import sys
from pathlib import Path

CASE_DIRECTORY = Path(__file__).resolve().parent
SIMULATION_ROOT = CASE_DIRECTORY.parent
CODE_ROOT = SIMULATION_ROOT.parent
sys.path.insert(0, str(SIMULATION_ROOT))

from landau_common import LandauConfig, run_simulation


def main() -> None:
    """Purpose: Configure the three-species Landau case. Inputs: command-line prefactor/runtime options. Output: saved Landau trajectories and moments."""

    config = LandauConfig(
        case_key="3sp",
        species_names=("A", "B", "C"),
        masses_mp=(1.0, 2.0, 3.0),
        charges_e=(1.0, 1.0, 1.0),
        densities_m3=(1.0e24, 1.0e24, 1.0e24),
        pdf_directory=CODE_ROOT / "MD_to_pdf" / "velocity_pdf_gridmid_npy",
        output_directory=CASE_DIRECTORY / "results",
    )
    run_simulation(config)


if __name__ == "__main__":
    main()
