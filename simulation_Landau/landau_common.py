#!/usr/bin/env python3
"""Shared classical Landau FFT solver for the public multi-species cases."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIRECTORY.parent
DDCO_ROOT = CODE_ROOT / "simulation_DDCO"
sys.path.insert(0, str(DDCO_ROOT))

from ddco_common import (
    EV_J,
    PROTON_MASS_KG,
    REFERENCE_DENSITY_M3,
    SPATIAL_DIMS,
    VELOCITY_UNIT_M_S,
    VelocityGrid,
    apply_positivity,
    atomic_save_npy,
    atomic_save_npz,
    divergence,
    gradient,
    measure_state,
    pair_keys,
    pair_prefix,
    pdf_integral,
    save_pdf_state,
)


torch.set_default_dtype(torch.float64)

ELEMENTARY_CHARGE_C = 1.602176634e-19
VACUUM_PERMITTIVITY_F_M = 8.8541878128e-12
OLD_REFERENCE_DENSITY_M3 = 1.0e30
OLD_VELOCITY_UNIT_M_S = 1.0e5
FIT_TEMPERATURE_MIN_EV = 10.0
FIT_TEMPERATURE_MAX_EV = 30.0


@dataclass(frozen=True)
class LandauConfig:
    """Purpose: Define one classical Landau case. Inputs: species, masses, charges, densities and paths. Output: immutable settings."""

    case_key: str
    species_names: tuple[str, ...]
    masses_mp: tuple[float, ...]
    charges_e: tuple[float, ...]
    densities_m3: tuple[float, ...]
    pdf_directory: Path
    output_directory: Path


@dataclass(frozen=True)
class LandauOptions:
    """Purpose: Store validated Landau controls. Inputs: numerical, prefactor and I/O arguments. Output: immutable runtime options."""

    prefactor_mode: str
    custom_prefactor: float | None
    pair_prefactors: str | None
    coulomb_log: float | None
    temperature_ev: float
    initial_frame: int
    dt_fs: float
    steps: int
    save_every: int
    trajectory: str | None
    trajectory_index: int | None
    positivity: str
    output_dtype: str
    overwrite: bool
    allow_cpu: bool


def natural_key(path: Path) -> list[object]:
    """Purpose: Sort trajectory paths by embedded integers. Input: path. Output: natural-sort components."""

    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.as_posix())]


def build_parser() -> argparse.ArgumentParser:
    """Purpose: Define classical Landau command-line options. Input: none. Output: configured parser."""

    parser = argparse.ArgumentParser(description="Run a classical multi-species Landau FFT simulation")
    parser.add_argument(
        "--prefactor-mode",
        choices=("suggested", "physical", "custom"),
        default=os.environ.get("PREFACTOR_MODE", "suggested"),
        help="suggested: rescaled published fit; physical: Coulomb-log formula; custom: user value",
    )
    parser.add_argument("--custom-prefactor", type=float, default=None, help="Common custom coefficient per fs at n0=1e24 and V0=1e4")
    parser.add_argument("--pair-prefactors", default=None, help="Pair-specific values, for example AA=1e-4,AB=2e-4,BB=1e-4")
    parser.add_argument("--coulomb-log", type=float, default=None, help="Override physical-mode |log Lambda| for every pair")
    parser.add_argument("--temperature-ev", type=float, default=float(os.environ.get("TEMPERATURE_EV", "0.2")))
    parser.add_argument("--initial-frame", type=int, default=int(os.environ.get("INITIAL_FRAME", "2")))
    parser.add_argument(
        "--dt-fs",
        type=float,
        default=float(os.environ.get("DT_FS", os.environ.get("DT", "10.0"))),
        help="Explicit-Euler time step in femtoseconds (default: 10 fs)",
    )
    parser.add_argument("--steps", type=int, default=int(os.environ.get("T_STEPS", "500")))
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("SAVE_EVERY", "5")))
    parser.add_argument("--trajectory", default=None)
    parser.add_argument("--trajectory-index", type=int, default=None)
    parser.add_argument("--positivity", choices=("none", "clip"), default=os.environ.get("POSITIVITY", "none"))
    parser.add_argument("--output-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true", help="Permit CPU execution for small tests")
    return parser


def validate_options(namespace: argparse.Namespace) -> LandauOptions:
    """Purpose: Validate Landau arguments. Input: argparse namespace. Output: immutable options."""

    if namespace.initial_frame < 0:
        raise ValueError("initial-frame must be non-negative")
    if min(namespace.temperature_ev, namespace.dt_fs, namespace.steps, namespace.save_every) <= 0:
        raise ValueError("temperature, dt, steps and save-every must be positive")
    if namespace.trajectory_index is not None and namespace.trajectory_index <= 0:
        raise ValueError("trajectory-index must be positive")
    if namespace.coulomb_log is not None and namespace.coulomb_log <= 0.0:
        raise ValueError("coulomb-log must be positive")
    return LandauOptions(
        prefactor_mode=namespace.prefactor_mode,
        custom_prefactor=namespace.custom_prefactor,
        pair_prefactors=namespace.pair_prefactors,
        coulomb_log=namespace.coulomb_log,
        temperature_ev=namespace.temperature_ev,
        initial_frame=namespace.initial_frame,
        dt_fs=namespace.dt_fs,
        steps=namespace.steps,
        save_every=namespace.save_every,
        trajectory=namespace.trajectory,
        trajectory_index=namespace.trajectory_index,
        positivity=namespace.positivity,
        output_dtype=namespace.output_dtype,
        overwrite=namespace.overwrite,
        allow_cpu=namespace.allow_cpu,
    )


def discover_initial_pdfs(config: LandauConfig, options: LandauOptions) -> list[tuple[str, Path]]:
    """Purpose: Discover selected MD-to-PDF initial states. Inputs: case and options. Output: trajectory-name/path pairs."""

    case_root = config.pdf_directory / config.case_key
    files = sorted(
        case_root.rglob(f"pdf_3d/frame_{options.initial_frame:04d}_step_*.npy"),
        key=natural_key,
    ) if case_root.is_dir() else []
    entries = [(path.parent.parent.relative_to(case_root).as_posix(), path) for path in files]
    if options.trajectory is not None:
        entries = [entry for entry in entries if entry[0] == options.trajectory]
    if not entries:
        raise FileNotFoundError(f"No selected initial PDFs under {case_root}")
    if options.trajectory_index is not None:
        if options.trajectory_index > len(entries):
            raise IndexError(f"trajectory-index exceeds the {len(entries)} discovered trajectories")
        entries = [entries[options.trajectory_index - 1]]
    return entries


def old_reference_fit(temperature_ev: float) -> float:
    """Purpose: Evaluate the reference cubic Landau fit used by simulation2. Input: equivalent temperature in eV. Output: old-grid coefficient."""

    x = float(temperature_ev)
    return (
        3.99411059e-09 * x**3
        - 1.29734372e-06 * x**2
        + 1.97321631e-04 * x
        - 2.52888080e-04
    ) / 0.04


def suggested_prefactor(config: LandauConfig, temperature_ev: float) -> tuple[float, float, float]:
    """Purpose: Rescale the validated 1e30/1e5 fit to n0=1e24 and V0=1e4. Inputs: case and temperature. Output: coefficient, equivalent temperature and old fit."""

    total_density = float(sum(config.densities_m3))
    equivalent_temperature = temperature_ev * (OLD_REFERENCE_DENSITY_M3 / total_density) ** (1.0 / 3.0)
    if not FIT_TEMPERATURE_MIN_EV < equivalent_temperature < FIT_TEMPERATURE_MAX_EV:
        raise ValueError(
            f"Equivalent fit temperature {equivalent_temperature:g} eV lies outside "
            f"({FIT_TEMPERATURE_MIN_EV}, {FIT_TEMPERATURE_MAX_EV}) eV"
        )
    old_value = old_reference_fit(equivalent_temperature)
    scale_conversion = (
        REFERENCE_DENSITY_M3 / OLD_REFERENCE_DENSITY_M3
        * (OLD_VELOCITY_UNIT_M_S / VELOCITY_UNIT_M_S) ** 3
    )
    return old_value * scale_conversion, equivalent_temperature, old_value


def physical_prefactors(
    config: LandauConfig,
    temperature_ev: float,
    coulomb_log_override: float | None,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float], float]:
    """Purpose: Evaluate the preprint classical prefactor in simulation units. Inputs: case, temperature and optional log override. Output: pair coefficients, logs and Debye length."""

    thermal_energy = temperature_ev * EV_J
    charge_density = sum(
        density * (charge * ELEMENTARY_CHARGE_C) ** 2
        for density, charge in zip(config.densities_m3, config.charges_e)
    )
    debye_length = math.sqrt(VACUUM_PERMITTIVITY_F_M * thermal_energy / charge_density)
    coefficients = {}
    logs = {}
    for pair in pair_keys(len(config.species_names)):
        left, right = pair
        q_left = abs(config.charges_e[left]) * ELEMENTARY_CHARGE_C
        q_right = abs(config.charges_e[right]) * ELEMENTARY_CHARGE_C
        b_minimum = q_left * q_right / (4.0 * math.pi * VACUUM_PERMITTIVITY_F_M * thermal_energy)
        coulomb_log = (
            float(coulomb_log_override)
            if coulomb_log_override is not None
            else abs(math.log(debye_length / b_minimum))
        )
        dimensional = coulomb_log * q_left**2 * q_right**2 / (
            8.0 * math.pi * VACUUM_PERMITTIVITY_F_M**2
        )
        coefficients[pair] = (
            REFERENCE_DENSITY_M3
            * dimensional
            / (PROTON_MASS_KG**2 * VELOCITY_UNIT_M_S**3)
            * 1.0e-15
        )
        logs[pair] = coulomb_log
    return coefficients, logs, debye_length


def parse_pair_prefactors(text: str, n_species: int) -> dict[tuple[int, int], float]:
    """Purpose: Parse AA=value comma syntax. Inputs: text and species count. Output: complete positive pair mapping."""

    label_to_pair = {pair_prefix(pair): pair for pair in pair_keys(n_species)}
    result = {}
    for item in text.split(","):
        label, separator, raw = item.strip().partition("=")
        if not separator or label not in label_to_pair:
            raise ValueError(f"Invalid pair-prefactors item: {item!r}")
        value = float(raw)
        if value <= 0.0 or not math.isfinite(value):
            raise ValueError(f"Pair prefactor must be finite and positive: {item!r}")
        result[label_to_pair[label]] = value
    if set(result) != set(label_to_pair.values()):
        missing = sorted(pair_prefix(pair) for pair in set(label_to_pair.values()) - set(result))
        raise ValueError(f"pair-prefactors is missing {missing}")
    return result


def resolve_prefactors(
    config: LandauConfig, options: LandauOptions
) -> tuple[dict[tuple[int, int], float], dict[str, object]]:
    """Purpose: Select suggested, physical or custom Landau coefficients. Inputs: case and options. Output: pair mapping and diagnostics."""

    suggested, equivalent_temperature, old_fit = suggested_prefactor(config, options.temperature_ev)
    physical, logs, debye_length = physical_prefactors(
        config, options.temperature_ev, options.coulomb_log
    )
    pairs = pair_keys(len(config.species_names))
    if options.prefactor_mode == "suggested":
        selected = {pair: suggested for pair in pairs}
    elif options.prefactor_mode == "physical":
        selected = physical
    else:
        pair_text = options.pair_prefactors or os.environ.get("LANDAU_PAIR_PREFACTORS")
        common = options.custom_prefactor
        if common is None and os.environ.get("LANDAU_PREFACTOR"):
            common = float(os.environ["LANDAU_PREFACTOR"])
        if pair_text:
            selected = parse_pair_prefactors(pair_text, len(config.species_names))
        elif common is not None and common > 0.0 and math.isfinite(common):
            selected = {pair: common for pair in pairs}
        else:
            raise ValueError("custom mode requires --custom-prefactor or --pair-prefactors")
    diagnostics = {
        "selected_mode": options.prefactor_mode,
        "selected_pair_prefactors": {pair_prefix(pair): value for pair, value in selected.items()},
        "suggested_common_prefactor": suggested,
        "suggested_equivalent_1e30_temperature_ev": equivalent_temperature,
        "suggested_old_grid_fit": old_fit,
        "physical_pair_prefactors": {pair_prefix(pair): value for pair, value in physical.items()},
        "physical_coulomb_logs": {pair_prefix(pair): value for pair, value in logs.items()},
        "physical_debye_length_m": debye_length,
    }
    return selected, diagnostics


def build_fft_kernel(grid: VelocityGrid) -> torch.Tensor:
    """Purpose: Build FFT of P(u)/|u| with value zero at u=0. Input: velocity grid. Output: complex matrix kernel."""

    points = grid.relative_points
    safe_squared = torch.clamp(grid.relative_squared, min=1.0e-12)
    identity = torch.eye(3, device=points.device, dtype=points.dtype)
    projector = identity - points[..., :, None] * points[..., None, :] / safe_squared[..., None, None]
    inverse_radius = torch.where(
        grid.valid_relative,
        torch.rsqrt(safe_squared),
        torch.zeros_like(safe_squared),
    )
    kernel = torch.where(
        grid.valid_relative[..., None, None],
        projector * inverse_radius[..., None, None],
        torch.zeros_like(projector),
    )
    return torch.fft.fftn(kernel, dim=SPATIAL_DIMS)


def convolve_landau_source(
    fft_kernel: torch.Tensor,
    pdf: torch.Tensor,
    grad_pdf: torch.Tensor,
    grid: VelocityGrid,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Purpose: Compute K*pdf and K*grad(pdf). Inputs: kernel FFT, source PDF/gradient and grid. Output: matrix and vector convolutions."""

    fft_pdf = torch.fft.fftn(pdf, dim=SPATIAL_DIMS)
    matrix = torch.fft.ifftn(fft_kernel * fft_pdf[..., None, None], dim=SPATIAL_DIMS)
    matrix = grid.reorder_convolution(matrix).real * grid.dv3
    fft_gradient = torch.fft.fftn(grad_pdf, dim=SPATIAL_DIMS)
    vector_frequency = torch.einsum("...ij,...j->...i", fft_kernel, fft_gradient)
    vector = torch.fft.ifftn(vector_frequency, dim=SPATIAL_DIMS)
    vector = grid.reorder_convolution(vector).real * grid.dv3
    return matrix, vector


@torch.no_grad()
def collision_fluxes(
    pdfs: Sequence[torch.Tensor],
    config: LandauConfig,
    prefactors: dict[tuple[int, int], float],
    fft_kernel: torch.Tensor,
    grid: VelocityGrid,
) -> list[torch.Tensor]:
    """Purpose: Assemble all ordered classical Landau blocks. Inputs: PDFs, case, pair coefficients, kernel and grid. Output: species fluxes."""

    gradients = [gradient(pdf, grid.dv) for pdf in pdfs]
    fluxes = [torch.zeros_like(value) for value in gradients]
    for source in range(len(pdfs)):
        matrix, vector = convolve_landau_source(fft_kernel, pdfs[source], gradients[source], grid)
        for row in range(len(pdfs)):
            pair = tuple(sorted((row, source)))
            mass_row = config.masses_mp[row]
            mass_source = config.masses_mp[source]
            diffusion = torch.einsum("...ij,...j->...i", matrix, gradients[row]) / mass_row**2
            friction = pdfs[row][..., None] * vector / (mass_row * mass_source)
            density_ratio = config.densities_m3[source] / REFERENCE_DENSITY_M3
            fluxes[row] += prefactors[pair] * density_ratio * (diffusion - friction)
        del matrix, vector
    return fluxes


def save_final_files(
    output_directory: Path,
    records: list[dict[str, np.ndarray]],
    steps: list[int],
    times: list[float],
    index_rows: list[dict[str, object]],
    metadata: dict[str, object],
) -> None:
    """Purpose: Write moment, index and metadata outputs. Inputs: directory, histories and metadata. Output: persistent files."""

    payload = {key: np.stack([record[key] for record in records]) for key in records[0]}
    payload["saved_steps"] = np.asarray(steps, dtype=np.int64)
    payload["time_fs"] = np.asarray(times)
    payload["time_ps"] = np.asarray(times) * 1.0e-3
    atomic_save_npz(output_directory / "moments.npz", payload)
    (output_directory / "index.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in index_rows), encoding="utf-8"
    )
    (output_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


@torch.no_grad()
def simulate_trajectory(
    name: str,
    initial_path: Path,
    config: LandauConfig,
    options: LandauOptions,
    prefactors: dict[tuple[int, int], float],
    prefactor_diagnostics: dict[str, object],
    device: torch.device,
) -> None:
    """Purpose: Evolve one initial state with the classical kernel. Inputs: trajectory, case, controls, coefficients and device. Output: PDFs and moments."""

    trajectory_directory = initial_path.parent.parent
    grid = VelocityGrid.from_trajectory(trajectory_directory, device)
    initial = np.asarray(np.load(initial_path), dtype=np.float64)
    expected = (len(config.species_names), grid.nv, grid.nv, grid.nv)
    if initial.shape != expected:
        raise ValueError(f"Initial PDF {initial_path} has shape {initial.shape}, expected {expected}")
    pdfs = [torch.as_tensor(initial[index], device=device) for index in range(initial.shape[0])]
    if any(not bool(torch.isfinite(pdf).all()) for pdf in pdfs):
        raise FloatingPointError(f"Initial PDF contains NaN or Inf: {initial_path}")
    if any(float(pdf.min()) < -1.0e-12 for pdf in pdfs):
        raise ValueError(f"Initial PDF contains negative cells: {initial_path}")
    norms = [float(pdf_integral(pdf, grid.dv3)) for pdf in pdfs]
    if max(abs(value - 1.0) for value in norms) > 5.0e-3:
        raise ValueError(f"Initial PDF normalization failure: {norms}")

    output_directory = config.output_directory / name / f"landau_{options.prefactor_mode}"
    if output_directory.exists() and (output_directory / "moments.npz").exists() and not options.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=True)
    atomic_save_npy(output_directory / "velocity_bin_centers.npy", grid.centers_cpu)
    fft_kernel = build_fft_kernel(grid)
    records = []
    saved_steps = []
    times_fs = []
    index_rows = []

    def save(step: int) -> None:
        """Purpose: Save current Landau closure state. Input: simulation step. Output: appended PDF and moment records."""

        time_fs = step * options.dt_fs
        files = save_pdf_state(
            output_directory, pdfs, config.species_names, step, time_fs, options.output_dtype
        )
        diagnostics = measure_state(pdfs, config, grid)
        records.append(diagnostics)
        if float(np.max(diagnostics["boundary_absolute_mass"])) > 1.0e-6:
            print(
                f"warning: trajectory={name} step={step} has boundary absolute mass "
                f"{float(np.max(diagnostics['boundary_absolute_mass'])):.3e}; "
                "increase --vmax when rebuilding PDFs if this grows",
                flush=True,
            )
        if float(np.max(diagnostics["negative_mass"])) > 1.0e-8:
            print(
                f"warning: trajectory={name} step={step} has negative mass "
                f"{float(np.max(diagnostics['negative_mass'])):.3e}; reduce --dt-fs",
                flush=True,
            )
        saved_steps.append(step)
        times_fs.append(time_fs)
        index_rows.append({"step": step, "time_fs": time_fs, "pdf_files": files})

    save(0)
    started = time.perf_counter()
    for step in range(1, options.steps + 1):
        try:
            fluxes = collision_fluxes(pdfs, config, prefactors, fft_kernel, grid)
        except torch.OutOfMemoryError as error:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            raise RuntimeError(
                "GPU memory exhausted in Landau simulation; reduce NV or process one trajectory per job."
            ) from error
        if any(not bool(torch.isfinite(flux).all()) for flux in fluxes):
            raise FloatingPointError(f"Non-finite collision flux at simulation step {step}")
        pdfs = [pdf + options.dt_fs * divergence(flux, grid.dv) for pdf, flux in zip(pdfs, fluxes)]
        if any(not bool(torch.isfinite(pdf).all()) for pdf in pdfs):
            raise FloatingPointError(f"Non-finite PDF at simulation step {step}")
        apply_positivity(pdfs, options.positivity, grid.dv3)
        if step % options.save_every == 0 or step == options.steps:
            save(step)
        print(f"trajectory={name} step={step}/{options.steps}", flush=True)

    metadata = {
        "case": config.case_key,
        "kernel": "omega_st = prefactor_st * P(v-vprime)/|v-vprime|",
        "origin_value": 0.0,
        "initial_pdf": str(initial_path.resolve()),
        "species_names": config.species_names,
        "masses_mp": config.masses_mp,
        "charges_e": config.charges_e,
        "densities_m3": config.densities_m3,
        "reference_density_m3": REFERENCE_DENSITY_M3,
        "velocity_unit_m_s": VELOCITY_UNIT_M_S,
        "temperature_ev": options.temperature_ev,
        "dt_fs": options.dt_fs,
        "steps": options.steps,
        "save_every": options.save_every,
        "positivity": options.positivity,
        "elapsed_seconds": time.perf_counter() - started,
        "prefactors": prefactor_diagnostics,
    }
    save_final_files(output_directory, records, saved_steps, times_fs, index_rows, metadata)
    print(f"saved={output_directory}", flush=True)


def run_simulation(config: LandauConfig) -> None:
    """Purpose: Run selected trajectories for one Landau case. Input: case configuration. Output: per-trajectory PDF and moment datasets."""

    options = validate_options(build_parser().parse_args())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    allow_cpu = options.allow_cpu or os.environ.get("ALLOW_CPU", "0").lower() in {"1", "true", "yes"}
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError("CUDA is required for production; pass --allow-cpu only for small tests")
    if not (
        len(config.species_names)
        == len(config.masses_mp)
        == len(config.charges_e)
        == len(config.densities_m3)
    ):
        raise ValueError("Species, masses, charges and densities must have equal lengths")
    prefactors, diagnostics = resolve_prefactors(config, options)
    trajectories = discover_initial_pdfs(config, options)
    print(json.dumps(diagnostics, indent=2), flush=True)
    print(
        f"case={config.case_key} device={device} trajectories={len(trajectories)} "
        f"velocity_unit={VELOCITY_UNIT_M_S:.0e}m/s",
        flush=True,
    )
    for name, initial_path in trajectories:
        simulate_trajectory(
            name, initial_path, config, options, prefactors, diagnostics, device
        )
