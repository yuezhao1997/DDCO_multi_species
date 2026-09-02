"""Reusable velocity-distribution tools for multi-species LAMMPS data files."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np


EV_TO_J = 1.602176634e-19
AMU_TO_KG = 1.66053906660e-27
ANG_PER_FS_TO_M_PER_S = 1.0e5
ANGSTROM3_TO_M3 = 1.0e-30
WRITE_CHUNK_SIZE = 50_000
MIN_FREE_BYTES = 2 * 1024**3


@dataclass
class TemplateMetadata:
    """Compact metadata extracted from a LAMMPS data file."""

    atom_count: int
    atom_ids: np.ndarray
    atom_types: np.ndarray
    masses: Dict[int, float]
    box_bounds_A: np.ndarray
    velocity_header_end: int


def scan_lammps_data(path: Path) -> TemplateMetadata:
    """
    Function: scan_lammps_data
    Purpose: Read atom IDs, species, masses, box bounds, and the Velocities offset.
    Inputs:
        path: Path to a LAMMPS data file containing Masses, Atoms, and Velocities.
    Outputs:
        TemplateMetadata containing compact arrays and file-layout information.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Source data file not found: {path}. Run initial.in first to create final.data."
        )

    atom_count = None
    atom_type_count = None
    atom_ids = None
    atom_types = None
    masses: Dict[int, float] = {}
    box_bounds = {}
    section = ""
    atom_row = 0
    velocity_header_end = None

    with path.open("rb") as handle:
        while True:
            raw = handle.readline()
            if not raw:
                break
            text = raw.decode("utf-8")
            stripped = text.strip()

            if atom_count is None and stripped.endswith(" atoms"):
                token = stripped.split()[0]
                if token.isdigit():
                    atom_count = int(token)
                    atom_ids = np.empty(atom_count, dtype=np.int32)
                    atom_types = np.empty(atom_count, dtype=np.int16)
            if atom_type_count is None and stripped.endswith(" atom types"):
                token = stripped.split()[0]
                if token.isdigit():
                    atom_type_count = int(token)

            fields = stripped.split()
            if len(fields) >= 4 and fields[-2:] == ["xlo", "xhi"]:
                box_bounds[0] = (float(fields[0]), float(fields[1]))
            elif len(fields) >= 4 and fields[-2:] == ["ylo", "yhi"]:
                box_bounds[1] = (float(fields[0]), float(fields[1]))
            elif len(fields) >= 4 and fields[-2:] == ["zlo", "zhi"]:
                box_bounds[2] = (float(fields[0]), float(fields[1]))

            if stripped == "Masses" or stripped.startswith("Masses "):
                section = "masses"
                continue
            if stripped == "Atoms" or stripped.startswith("Atoms "):
                if atom_count is None:
                    raise ValueError("Atom count was not found before the Atoms section")
                section = "atoms"
                continue
            if stripped == "Velocities" or stripped.startswith("Velocities "):
                velocity_header_end = handle.tell()
                break
            if not stripped:
                continue

            if section == "masses" and len(fields) >= 2:
                try:
                    masses[int(fields[0])] = float(fields[1])
                except ValueError:
                    pass
            elif section == "atoms" and atom_count is not None and atom_row < atom_count:
                if len(fields) < 2:
                    raise ValueError(f"Malformed atom row: {stripped}")
                atom_ids[atom_row] = int(fields[0])
                atom_types[atom_row] = int(fields[1])
                atom_row += 1

    if atom_count is None or atom_ids is None or atom_types is None:
        raise ValueError(f"Could not read atom metadata from {path}")
    if atom_row != atom_count:
        raise ValueError(f"Read {atom_row} atom rows, expected {atom_count}")
    if velocity_header_end is None:
        raise ValueError("The source file does not contain a Velocities section")
    if atom_type_count is None or sorted(masses) != list(range(1, atom_type_count + 1)):
        raise ValueError(f"Incomplete Masses section: {masses}")
    if sorted(box_bounds) != [0, 1, 2]:
        raise ValueError(f"Incomplete orthogonal box bounds: {box_bounds}")
    if len(np.unique(atom_ids)) != atom_count:
        raise ValueError("Atom IDs are not unique")

    return TemplateMetadata(
        atom_count=atom_count,
        atom_ids=atom_ids,
        atom_types=atom_types,
        masses=masses,
        box_bounds_A=np.asarray([box_bounds[i] for i in range(3)], dtype=float),
        velocity_header_end=velocity_header_end,
    )


def species_counts(metadata: TemplateMetadata) -> Dict[int, int]:
    """
    Function: species_counts
    Purpose: Count the number of atoms belonging to each species.
    Inputs:
        metadata: TemplateMetadata returned by scan_lammps_data.
    Outputs:
        Dictionary mapping each species ID to its atom count.
    """
    return {
        species: int(np.count_nonzero(metadata.atom_types == species))
        for species in sorted(metadata.masses)
    }


def species_number_densities_m3(metadata: TemplateMetadata) -> Dict[int, float]:
    """
    Function: species_number_densities_m3
    Purpose: Calculate species number densities from counts and box dimensions.
    Inputs:
        metadata: TemplateMetadata with atom types and box bounds in angstrom.
    Outputs:
        Dictionary of species number densities in particles per cubic meter.
    """
    lengths_A = metadata.box_bounds_A[:, 1] - metadata.box_bounds_A[:, 0]
    if np.any(lengths_A <= 0.0):
        raise ValueError(f"Non-positive box length: {lengths_A}")
    volume_m3 = float(np.prod(lengths_A)) * ANGSTROM3_TO_M3
    return {species: count / volume_m3 for species, count in species_counts(metadata).items()}


def available_distributions() -> tuple:
    """
    Function: available_distributions
    Purpose: Return all distribution names accepted by sample_distribution.
    Inputs:
        None.
    Outputs:
        Tuple of supported distribution-name strings.
    """
    return (
        "uniform",
        "gaussian",
        "bi_maxwellian",
        "symmetric_double_well",
        "asymmetric_double_well",
        "trimodal",
        "angular_trimodal",
    )


def _shuffle_columns_independently(
    values: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Function: _shuffle_columns_independently
    Purpose: Remove artificial row-wise correlations while preserving each marginal.
    Inputs:
        values: Array with shape (N, 3).
        rng: NumPy random-number generator.
    Outputs:
        Copy of values with each Cartesian column independently shuffled.
    """
    result = values.copy()
    for axis in range(3):
        result[:, axis] = result[rng.permutation(len(result)), axis]
    return result


def sample_uniform(
    n: int,
    rng: np.random.Generator,
    low: float = -1.0,
    high: float = 1.0,
) -> np.ndarray:
    """
    Function: sample_uniform
    Purpose: Sample independent Cartesian velocities from a uniform distribution.
    Inputs:
        n: Number of particles.
        rng: NumPy random-number generator.
        low: Lower raw-velocity bound.
        high: Upper raw-velocity bound.
    Outputs:
        Raw velocity array with shape (n, 3).
    """
    if not high > low:
        raise ValueError("Uniform-distribution high must exceed low")
    return rng.uniform(low, high, size=(n, 3))


def sample_gaussian(
    n: int,
    rng: np.random.Generator,
    standard_deviation: float = 1.0,
) -> np.ndarray:
    """
    Function: sample_gaussian
    Purpose: Sample an isotropic three-dimensional Gaussian distribution.
    Inputs:
        n: Number of particles.
        rng: NumPy random-number generator.
        standard_deviation: Positive raw standard deviation.
    Outputs:
        Raw velocity array with shape (n, 3).
    """
    if standard_deviation <= 0.0:
        raise ValueError("Gaussian standard deviation must be positive")
    return rng.normal(0.0, standard_deviation, size=(n, 3))


def sample_bimaxwellian(
    n: int,
    rng: np.random.Generator,
    axis_scales: Sequence[float] = (1.0, 2.0, 2.0),
) -> np.ndarray:
    """
    Function: sample_bimaxwellian
    Purpose: Sample an anisotropic Gaussian with selectable Cartesian widths.
    Inputs:
        n: Number of particles.
        rng: NumPy random-number generator.
        axis_scales: Three positive width multipliers for vx, vy, and vz.
    Outputs:
        Raw anisotropic velocity array with shape (n, 3).
    """
    scales = np.asarray(axis_scales, dtype=float)
    if scales.shape != (3,) or np.any(scales <= 0.0):
        raise ValueError("axis_scales must contain three positive values")
    return rng.normal(0.0, 1.0, size=(n, 3)) * scales


def sample_symmetric_double_well(
    n: int,
    rng: np.random.Generator,
    signal_fraction: float = 0.8,
) -> np.ndarray:
    """
    Function: sample_symmetric_double_well
    Purpose: Sample equal-width peaks centered symmetrically about zero in each axis.
    Inputs:
        n: Number of particles.
        rng: NumPy random-number generator.
        signal_fraction: Fraction of raw variance assigned to peak separation.
    Outputs:
        Raw symmetric double-well velocity array with shape (n, 3).
    """
    if not 0.0 <= signal_fraction <= 1.0:
        raise ValueError("signal_fraction must be between zero and one")
    center = math.sqrt(signal_fraction)
    noise = math.sqrt(1.0 - signal_fraction)
    signs = np.where(rng.random((n, 3)) < 0.5, -1.0, 1.0)
    return signs * center + rng.normal(0.0, noise, size=(n, 3))


def sample_asymmetric_double_well(
    n: int,
    rng: np.random.Generator,
    left_variance: float = 0.05,
    right_variance: float = 0.20,
    center_squared: float = 0.875,
) -> np.ndarray:
    """
    Function: sample_asymmetric_double_well
    Purpose: Sample two equally populated peaks with unequal component widths.
    Inputs:
        n: Number of particles.
        rng: NumPy random-number generator.
        left_variance: Positive variance of the negative-velocity peak.
        right_variance: Positive variance of the positive-velocity peak.
        center_squared: Positive squared magnitude of each raw peak center.
    Outputs:
        Raw asymmetric double-well velocity array with shape (n, 3).
    """
    if min(left_variance, right_variance, center_squared) <= 0.0:
        raise ValueError("Double-well variances and center_squared must be positive")
    left_count = n // 2
    center = math.sqrt(center_squared)
    values = np.empty((n, 3), dtype=float)
    values[:left_count] = -center
    values[left_count:] = center
    values[:left_count] += rng.normal(
        0.0, math.sqrt(left_variance), size=(left_count, 3)
    )
    values[left_count:] += rng.normal(
        0.0, math.sqrt(right_variance), size=(n - left_count, 3)
    )
    return _shuffle_columns_independently(values, rng)


def sample_trimodal(
    n: int,
    rng: np.random.Generator,
    peak_shift: float = 1.35,
    component_standard_deviation: float = 0.30,
    weights: Sequence[float] = (0.25, 0.50, 0.25),
) -> np.ndarray:
    """
    Function: sample_trimodal
    Purpose: Sample independent three-peak Gaussian mixtures in all axes.
    Inputs:
        n: Number of particles.
        rng: NumPy random-number generator.
        peak_shift: Positive location of the two outer raw peaks.
        component_standard_deviation: Positive width of each component.
        weights: Probabilities of the negative, central, and positive peaks.
    Outputs:
        Raw Cartesian trimodal velocity array with shape (n, 3).
    """
    probabilities = np.asarray(weights, dtype=float)
    if probabilities.shape != (3,) or np.any(probabilities < 0.0):
        raise ValueError("weights must contain three non-negative values")
    if not math.isclose(float(probabilities.sum()), 1.0, abs_tol=1e-12):
        raise ValueError("trimodal weights must sum to one")
    if peak_shift <= 0.0 or component_standard_deviation <= 0.0:
        raise ValueError("Trimodal peak_shift and width must be positive")
    component = rng.choice(3, size=(n, 3), p=probabilities)
    means = np.choose(component, (-peak_shift, 0.0, peak_shift))
    return means + rng.normal(0.0, component_standard_deviation, size=(n, 3))


def sample_angular_trimodal(
    n: int,
    rng: np.random.Generator,
    angular_standard_deviation: float = 0.25,
) -> np.ndarray:
    """
    Function: sample_angular_trimodal
    Purpose: Sample three angular modes in vx-vy and a Gaussian vz component.
    Inputs:
        n: Number of particles.
        rng: NumPy random-number generator.
        angular_standard_deviation: Positive angular width in radians.
    Outputs:
        Raw folder-13-style angular trimodal array with shape (n, 3).
    """
    if angular_standard_deviation <= 0.0:
        raise ValueError("Angular standard deviation must be positive")
    mode = rng.integers(0, 3, size=n)
    theta = (
        2.0 * np.pi * mode / 3.0
        + rng.normal(0.0, angular_standard_deviation, size=n)
    )
    radius = np.sqrt(rng.gamma(shape=2.0, scale=1.0, size=n))
    return np.column_stack(
        (
            radius * np.cos(theta),
            radius * np.sin(theta),
            rng.normal(0.0, 1.0 / np.sqrt(2.0), size=n),
        )
    )


def sample_distribution(
    n: int,
    rng: np.random.Generator,
    name: str,
    parameters: Optional[Mapping] = None,
    mirror: bool = False,
) -> np.ndarray:
    """
    Function: sample_distribution
    Purpose: Dispatch a distribution name and parameter dictionary to its sampler.
    Inputs:
        n: Number of particles.
        rng: NumPy random-number generator.
        name: One name returned by available_distributions.
        parameters: Optional keyword arguments for the selected sampler.
        mirror: If True, multiply every sampled velocity by minus one.
    Outputs:
        Raw velocity array with shape (n, 3).
    """
    samplers = {
        "uniform": sample_uniform,
        "gaussian": sample_gaussian,
        "bi_maxwellian": sample_bimaxwellian,
        "symmetric_double_well": sample_symmetric_double_well,
        "asymmetric_double_well": sample_asymmetric_double_well,
        "trimodal": sample_trimodal,
        "angular_trimodal": sample_angular_trimodal,
    }
    if name not in samplers:
        raise ValueError(f"Unknown distribution {name!r}; choose from {available_distributions()}")
    values = samplers[name](n, rng, **dict(parameters or {}))
    return -values if mirror else values


def resolve_mean_momenta(
    counts: Mapping[int, int],
    configured_momenta: Mapping[int, Optional[Sequence[float]]],
    balance_species: int,
) -> Dict[int, np.ndarray]:
    """
    Function: resolve_mean_momenta
    Purpose: Solve one species mean momentum so the system total momentum is zero.
    Inputs:
        counts: Species atom counts.
        configured_momenta: Mean momentum per particle in amu*angstrom/fs; the
            balance species value must be None, while all other values have length 3.
        balance_species: Species whose mean momentum is solved automatically.
    Outputs:
        Dictionary of mean momentum vectors for every species.
    """
    species_ids = sorted(counts)
    if balance_species not in counts:
        raise ValueError(f"Unknown balance species: {balance_species}")
    if set(configured_momenta) != set(species_ids):
        raise ValueError("configured_momenta must contain every species exactly once")
    if configured_momenta[balance_species] is not None:
        raise ValueError("The balance species momentum must be set to None")

    momenta: Dict[int, np.ndarray] = {}
    total_without_balance = np.zeros(3)
    for species in species_ids:
        if species == balance_species:
            continue
        vector = np.asarray(configured_momenta[species], dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid momentum vector for species {species}: {vector}")
        momenta[species] = vector
        total_without_balance += counts[species] * vector
    momenta[balance_species] = -total_without_balance / counts[balance_species]
    return {species: momenta[species] for species in species_ids}


def build_energy_budget(
    counts: Mapping[int, int],
    masses_amu: Mapping[int, float],
    mean_momenta: Mapping[int, np.ndarray],
    target_total_temperature_ev: float,
    thermal_weights: Mapping[int, float],
) -> dict:
    """
    Function: build_energy_budget
    Purpose: Allocate the fixed total kinetic energy between drift and thermal motion.
    Inputs:
        counts: Species atom counts.
        masses_amu: Species masses in atomic mass units.
        mean_momenta: Mean momentum per particle in amu*angstrom/fs.
        target_total_temperature_ev: Required global kinetic temperature in eV.
        thermal_weights: Positive relative thermal-temperature weights by species.
    Outputs:
        Dictionary containing drift velocities, species temperatures, and energy terms.
    """
    species_ids = sorted(counts)
    if target_total_temperature_ev <= 0.0:
        raise ValueError("Target total temperature must be positive")
    if set(masses_amu) != set(species_ids) or set(thermal_weights) != set(species_ids):
        raise ValueError("Masses and thermal weights must cover every species")
    if any(float(thermal_weights[s]) <= 0.0 for s in species_ids):
        raise ValueError("Every thermal weight must be positive")

    mean_velocities = {
        species: np.asarray(mean_momenta[species], dtype=float) / masses_amu[species]
        for species in species_ids
    }
    drift_numerator_ev = sum(
        counts[species]
        * masses_amu[species]
        * AMU_TO_KG
        * ANG_PER_FS_TO_M_PER_S**2
        * float(np.dot(mean_velocities[species], mean_velocities[species]))
        / EV_TO_J
        for species in species_ids
    )
    total_dof = 3 * sum(counts.values()) - 3
    target_numerator_ev = target_total_temperature_ev * total_dof
    thermal_numerator_ev = target_numerator_ev - drift_numerator_ev
    if thermal_numerator_ev <= 0.0:
        drift_temperature = drift_numerator_ev / total_dof
        raise ValueError(
            "Mean momenta are too large: their drift energy alone corresponds to "
            f"{drift_temperature:.6g} eV, which is not below the "
            f"{target_total_temperature_ev:.6g} eV target."
        )

    species_dof = {species: 3 * counts[species] - 3 for species in species_ids}
    normalization = sum(
        species_dof[species] * float(thermal_weights[species])
        for species in species_ids
    )
    temperature_scale = thermal_numerator_ev / normalization
    temperatures = {
        species: temperature_scale * float(thermal_weights[species])
        for species in species_ids
    }
    reconstructed = (
        drift_numerator_ev
        + sum(species_dof[s] * temperatures[s] for s in species_ids)
    ) / total_dof
    return {
        "mean_momenta_amu_A_per_fs": mean_momenta,
        "mean_velocities_A_per_fs": mean_velocities,
        "thermal_temperatures_eV": temperatures,
        "thermal_weights": dict(thermal_weights),
        "drift_temperature_contribution_eV": drift_numerator_ev / total_dof,
        "target_total_temperature_eV": target_total_temperature_ev,
        "reconstructed_total_temperature_eV": reconstructed,
    }


def center_and_match_temperature(
    values: np.ndarray,
    mass_amu: float,
    target_temperature_ev: float,
    standardize_axes: bool = False,
) -> np.ndarray:
    """
    Function: center_and_match_temperature
    Purpose: Remove sample drift and rescale thermal velocities to an exact temperature.
    Inputs:
        values: Raw velocity array with shape (N, 3).
        mass_amu: Particle mass in atomic mass units.
        target_temperature_ev: Required temp/com thermal temperature in eV.
        standardize_axes: If True, normalize raw axis widths before energy matching.
    Outputs:
        Zero-mean thermal velocity array with the requested kinetic energy.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) < 2:
        raise ValueError("values must have shape (N, 3) with N at least two")
    if mass_amu <= 0.0 or target_temperature_ev <= 0.0:
        raise ValueError("Mass and target temperature must be positive")
    values -= values.mean(axis=0, keepdims=True)
    if standardize_axes:
        standard_deviations = values.std(axis=0)
        if np.any(standard_deviations <= 0.0):
            raise ValueError(f"Zero raw variance on a velocity axis: {standard_deviations}")
        values /= standard_deviations

    target_sum_v2 = (
        (3 * len(values) - 3)
        * target_temperature_ev
        * EV_TO_J
        / (mass_amu * AMU_TO_KG * ANG_PER_FS_TO_M_PER_S**2)
    )
    for _ in range(3):
        values -= values.mean(axis=0, keepdims=True)
        current_sum_v2 = float(np.sum(values * values))
        if current_sum_v2 <= 0.0:
            raise ValueError("Sampled velocities have zero variance")
        values *= math.sqrt(target_sum_v2 / current_sum_v2)
    return values


def measure_species_temperature(values: np.ndarray, mass_amu: float) -> float:
    """
    Function: measure_species_temperature
    Purpose: Measure a species temp/com thermal temperature from its velocities.
    Inputs:
        values: Species velocity array in angstrom/fs with shape (N, 3).
        mass_amu: Species particle mass in atomic mass units.
    Outputs:
        Thermal temperature in eV after subtracting the species mean velocity.
    """
    centered = values - values.mean(axis=0, keepdims=True)
    numerator_ev = (
        mass_amu
        * AMU_TO_KG
        * ANG_PER_FS_TO_M_PER_S**2
        * float(np.sum(centered * centered))
        / EV_TO_J
    )
    return numerator_ev / (3 * len(values) - 3)


def validate_generated_velocities(
    metadata: TemplateMetadata,
    velocities: np.ndarray,
    budget: Mapping,
    expected_counts: Mapping[int, int],
    expected_masses_amu: Mapping[int, float],
    expected_densities_m3: Mapping[int, float],
) -> dict:
    """
    Function: validate_generated_velocities
    Purpose: Verify counts, density, masses, finite values, momentum, and kinetic energy.
    Inputs:
        metadata: TemplateMetadata for the source data file.
        velocities: Generated velocity array with shape (N, 3).
        budget: Output of build_energy_budget.
        expected_counts: Required atom counts by species.
        expected_masses_amu: Required masses by species.
        expected_densities_m3: Required number densities by species.
    Outputs:
        JSON-compatible diagnostics dictionary; raises ValueError on any failure.
    """
    counts = species_counts(metadata)
    densities = species_number_densities_m3(metadata)
    species_ids = sorted(counts)
    if dict(expected_counts) != counts:
        raise ValueError(f"Count mismatch: measured {counts}, expected {expected_counts}")
    for species in species_ids:
        if not math.isclose(
            metadata.masses[species], float(expected_masses_amu[species]), abs_tol=1e-14
        ):
            raise ValueError(f"Mass mismatch for species {species}")
        if not math.isclose(
            densities[species], float(expected_densities_m3[species]), rel_tol=1e-12
        ):
            raise ValueError(
                f"Density mismatch for species {species}: {densities[species]:.12e}"
            )
    if velocities.shape != (metadata.atom_count, 3):
        raise ValueError(f"Velocity shape mismatch: {velocities.shape}")
    if not np.isfinite(velocities).all():
        raise ValueError("Generated velocities contain NaN or Inf")

    diagnostics = {"species": {}}
    total_momentum = np.zeros(3)
    total_numerator_ev = 0.0
    for species in species_ids:
        selected = velocities[metadata.atom_types == species]
        mean_velocity = selected.mean(axis=0)
        measured_temperature = measure_species_temperature(
            selected, metadata.masses[species]
        )
        expected_velocity = budget["mean_velocities_A_per_fs"][species]
        expected_temperature = budget["thermal_temperatures_eV"][species]
        if not np.allclose(mean_velocity, expected_velocity, rtol=0.0, atol=2e-12):
            raise ValueError(f"Mean-velocity mismatch for species {species}")
        if not math.isclose(
            measured_temperature, expected_temperature, rel_tol=0.0, abs_tol=2e-10
        ):
            raise ValueError(f"Temperature mismatch for species {species}")

        total_momentum += metadata.masses[species] * selected.sum(axis=0)
        total_numerator_ev += (
            metadata.masses[species]
            * AMU_TO_KG
            * ANG_PER_FS_TO_M_PER_S**2
            * float(np.sum(selected * selected))
            / EV_TO_J
        )
        diagnostics["species"][str(species)] = {
            "count": counts[species],
            "number_density_m-3": densities[species],
            "mass_amu": metadata.masses[species],
            "mean_momentum_per_particle_amu_A_per_fs": (
                metadata.masses[species] * mean_velocity
            ).tolist(),
            "mean_velocity_A_per_fs": mean_velocity.tolist(),
            "thermal_temperature_eV": measured_temperature,
        }

    total_temperature = total_numerator_ev / (3 * metadata.atom_count - 3)
    momentum_norm = float(np.linalg.norm(total_momentum))
    if momentum_norm > 1e-5:
        raise ValueError(f"Total momentum is not zero within tolerance: {total_momentum}")
    if not math.isclose(
        total_temperature,
        budget["target_total_temperature_eV"],
        rel_tol=0.0,
        abs_tol=2e-9,
    ):
        raise ValueError(f"Total kinetic-temperature mismatch: {total_temperature}")
    diagnostics.update(
        total_momentum_amu_A_per_fs=total_momentum.tolist(),
        total_momentum_norm_amu_A_per_fs=momentum_norm,
        total_kinetic_temperature_eV=total_temperature,
        target_total_kinetic_temperature_eV=budget["target_total_temperature_eV"],
    )
    return diagnostics


def write_lammps_data(
    source_data: Path,
    output_data: Path,
    metadata: TemplateMetadata,
    velocities: np.ndarray,
    overwrite: bool = False,
) -> None:
    """
    Function: write_lammps_data
    Purpose: Copy the source data structure and atom records, replacing velocities only.
    Inputs:
        source_data: Template LAMMPS data file.
        output_data: Destination data-file path.
        metadata: TemplateMetadata for source_data.
        velocities: Replacement velocity array in atom-record order.
        overwrite: Whether an existing destination may be replaced.
    Outputs:
        None; writes output_data atomically through a temporary partial file.
    """
    source_data = Path(source_data)
    output_data = Path(output_data)
    if output_data.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {output_data}")
    output_data.parent.mkdir(parents=True, exist_ok=True)
    partial = output_data.with_name(f".{output_data.name}.partial")
    if partial.exists():
        raise FileExistsError(f"Inspect or remove stale partial file before retrying: {partial}")
    if shutil.disk_usage(output_data.parent).free < source_data.stat().st_size + MIN_FREE_BYTES:
        raise OSError("Insufficient free space for a new LAMMPS data file")

    with source_data.open("rb") as source, partial.open("xb") as target:
        remaining = metadata.velocity_header_end
        while remaining:
            block = source.read(min(8 * 1024**2, remaining))
            if not block:
                raise EOFError("Unexpected EOF while copying the source-data prefix")
            target.write(block)
            remaining -= len(block)
        target.write(b"\n")
        for start in range(0, metadata.atom_count, WRITE_CHUNK_SIZE):
            stop = min(start + WRITE_CHUNK_SIZE, metadata.atom_count)
            text = "".join(
                f"{int(atom_id)} {v[0]:.16g} {v[1]:.16g} {v[2]:.16g}\n"
                for atom_id, v in zip(
                    metadata.atom_ids[start:stop], velocities[start:stop]
                )
            )
            target.write(text.encode("utf-8"))
    partial.replace(output_data)


def _json_ready(value):
    """
    Function: _json_ready
    Purpose: Recursively convert NumPy objects and integer dictionary keys for JSON.
    Inputs:
        value: Arbitrary nested Python or NumPy value.
    Outputs:
        JSON-serializable representation of value.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def generate_initial_data(
    source_data: Path,
    output_data: Path,
    summary_file: Path,
    target_total_temperature_ev: float,
    distributions: Mapping[int, Mapping],
    configured_mean_momenta: Mapping[int, Optional[Sequence[float]]],
    balance_species: int,
    thermal_weights: Mapping[int, float],
    seeds: Mapping[int, int],
    expected_counts: Mapping[int, int],
    expected_masses_amu: Mapping[int, float],
    expected_densities_m3: Mapping[int, float],
    overwrite: bool = False,
) -> dict:
    """
    Function: generate_initial_data
    Purpose: Generate, constrain, validate, and write a complete velocity initial state.
    Inputs:
        source_data: Equilibrated LAMMPS final.data used as the atom/position template.
        output_data: Destination initial.data path.
        summary_file: Destination JSON diagnostics path.
        target_total_temperature_ev: Fixed global kinetic temperature in eV.
        distributions: Per-species distribution name, parameters, and mirror flag.
        configured_mean_momenta: Per-particle momenta; balance species must be None.
        balance_species: Species automatically adjusted for zero total momentum.
        thermal_weights: Positive relative species thermal-temperature weights.
        seeds: Per-species random seeds.
        expected_counts: Required atom counts by species.
        expected_masses_amu: Required masses by species.
        expected_densities_m3: Required number densities by species.
        overwrite: Whether an existing output_data may be replaced.
    Outputs:
        Diagnostics dictionary; also writes output_data and summary_file.
    """
    source_data = Path(source_data)
    output_data = Path(output_data)
    summary_file = Path(summary_file)
    metadata = scan_lammps_data(source_data)
    counts = species_counts(metadata)
    species_ids = sorted(counts)
    if set(distributions) != set(species_ids) or set(seeds) != set(species_ids):
        raise ValueError("Distribution and seed dictionaries must cover every species")

    mean_momenta = resolve_mean_momenta(
        counts, configured_mean_momenta, balance_species
    )
    budget = build_energy_budget(
        counts,
        metadata.masses,
        mean_momenta,
        target_total_temperature_ev,
        thermal_weights,
    )
    velocities = np.empty((metadata.atom_count, 3), dtype=float)
    distribution_record = {}
    for species in species_ids:
        selected_rows = np.where(metadata.atom_types == species)[0]
        configuration = dict(distributions[species])
        name = configuration.pop("name")
        parameters = configuration.pop("parameters", {})
        mirror = bool(configuration.pop("mirror", False))
        standardize_axes = bool(configuration.pop("standardize_axes", False))
        if configuration:
            raise ValueError(
                f"Unknown distribution configuration keys for species {species}: "
                f"{sorted(configuration)}"
            )
        rng = np.random.default_rng(int(seeds[species]))
        raw = sample_distribution(
            len(selected_rows), rng, name, parameters=parameters, mirror=mirror
        )
        thermal = center_and_match_temperature(
            raw,
            metadata.masses[species],
            budget["thermal_temperatures_eV"][species],
            standardize_axes=standardize_axes,
        )
        velocities[selected_rows] = (
            thermal + budget["mean_velocities_A_per_fs"][species]
        )
        distribution_record[str(species)] = {
            "name": name,
            "parameters": dict(parameters),
            "mirror": mirror,
            "standardize_axes": standardize_axes,
            "seed": int(seeds[species]),
        }

    diagnostics = validate_generated_velocities(
        metadata,
        velocities,
        budget,
        expected_counts,
        expected_masses_amu,
        expected_densities_m3,
    )
    write_lammps_data(
        source_data, output_data, metadata, velocities, overwrite=overwrite
    )
    result = {
        "source_data": str(source_data.resolve()),
        "output_data": str(output_data.resolve()),
        "target_total_temperature_eV": target_total_temperature_ev,
        "balance_species": balance_species,
        "distributions": distribution_record,
        "energy_budget": _json_ready(budget),
        "diagnostics": diagnostics,
    }
    summary_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
