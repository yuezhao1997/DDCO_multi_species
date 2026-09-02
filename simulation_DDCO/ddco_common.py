#!/usr/bin/env python3
"""Shared FFT solver for the public multi-species DDCO collision models."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch


torch.set_default_dtype(torch.float64)

PROTON_MASS_KG = 1.67262192369e-27
EV_J = 1.602176634e-19
VELOCITY_UNIT_M_S = 1.0e4
REFERENCE_DENSITY_M3 = 1.0e24
PAIR_LABELS = "ABC"
SPATIAL_DIMS = (0, 1, 2)


@dataclass(frozen=True)
class SimulationConfig:
    """Purpose: Define one DDCO simulation. Inputs: case, species, masses, densities, model and paths. Output: immutable settings."""

    case_key: str
    species_names: tuple[str, ...]
    masses_mp: tuple[float, ...]
    densities_m3: tuple[float, ...]
    model_kind: str
    training_directory: Path
    pdf_directory: Path
    output_directory: Path


@dataclass(frozen=True)
class RuntimeOptions:
    """Purpose: Store command-line controls. Inputs: parsed numerical and I/O options. Output: immutable runtime settings."""

    train_step: int | None
    initial_frame: int
    dt_fs: float
    steps: int
    save_every: int
    trajectory: str | None
    trajectory_index: int | None
    network_chunk: int
    cache_general_basis: bool
    positivity: str
    output_dtype: str
    overwrite: bool
    allow_cpu: bool


@dataclass
class VelocityGrid:
    """Purpose: Hold midpoint and relative FFT grids. Inputs: saved one-dimensional centers. Output: device-resident grid tensors."""

    centers_cpu: np.ndarray
    centers: torch.Tensor
    points: torch.Tensor
    relative_points: torch.Tensor
    relative_radius: torch.Tensor
    relative_squared: torch.Tensor
    valid_relative: torch.Tensor
    reorder: torch.Tensor
    dv: float
    dv3: float
    nv: int

    @classmethod
    def from_trajectory(cls, trajectory_directory: Path, device: torch.device) -> "VelocityGrid":
        """Purpose: Load and validate an MD-to-PDF midpoint grid. Inputs: trajectory directory and device. Output: VelocityGrid instance."""

        centers_path = trajectory_directory / "velocity_bin_centers.npy"
        if not centers_path.is_file():
            raise FileNotFoundError(f"Missing velocity grid: {centers_path}")
        centers_cpu = np.asarray(np.load(centers_path), dtype=np.float64)
        if centers_cpu.ndim != 1 or centers_cpu.size < 4 or centers_cpu.size % 2:
            raise ValueError("The FFT solver requires an even one-dimensional grid with at least four cells")
        differences = np.diff(centers_cpu)
        dv = float(differences[0])
        if dv <= 0.0 or not np.allclose(differences, dv, rtol=1.0e-12, atol=1.0e-14):
            raise ValueError(f"Velocity centers are not uniformly spaced: {centers_path}")
        if not np.allclose(centers_cpu, -centers_cpu[::-1], rtol=1.0e-12, atol=1.0e-12):
            raise ValueError(f"Velocity centers are not symmetric about zero: {centers_path}")

        centers = torch.as_tensor(centers_cpu, device=device)
        vx, vy, vz = torch.meshgrid(centers, centers, centers, indexing="ij")
        points = torch.stack((vx, vy, vz), dim=-1)
        nv = int(centers_cpu.size)
        left_axis = (torch.arange(nv, device=device, dtype=torch.float64) - nv // 2) * dv
        ux, uy, uz = torch.meshgrid(left_axis, left_axis, left_axis, indexing="ij")
        relative_points = torch.stack((ux, uy, uz), dim=-1)
        relative_squared = relative_points.square().sum(dim=-1)
        valid_relative = relative_squared > 1.0e-12
        half = nv // 2
        reorder = torch.cat(
            (torch.arange(half, nv, device=device), torch.arange(0, half, device=device))
        )
        return cls(
            centers_cpu=centers_cpu,
            centers=centers,
            points=points,
            relative_points=relative_points,
            relative_radius=torch.sqrt(relative_squared),
            relative_squared=relative_squared,
            valid_relative=valid_relative,
            reorder=reorder,
            dv=dv,
            dv3=dv**3,
            nv=nv,
        )

    def reorder_convolution(self, value: torch.Tensor) -> torch.Tensor:
        """Purpose: Map circular-convolution output to midpoint ordering. Input: FFT output with three leading grid axes. Output: reordered tensor."""

        return value[self.reorder][:, self.reorder][:, :, self.reorder]


def pair_keys(n_species: int) -> tuple[tuple[int, int], ...]:
    """Purpose: Enumerate unique species blocks. Input: species count. Output: pairs satisfying left <= right."""

    return tuple((left, right) for left in range(n_species) for right in range(left, n_species))


def pair_prefix(pair: tuple[int, int]) -> str:
    """Purpose: Convert a species-index pair to AA, AB and similar labels. Input: index pair. Output: checkpoint prefix."""

    return PAIR_LABELS[pair[0]] + PAIR_LABELS[pair[1]]


def natural_key(path: Path) -> list[object]:
    """Purpose: Sort trajectory paths by embedded integers. Input: filesystem path. Output: natural-sort components."""

    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.as_posix())]


def build_parser() -> argparse.ArgumentParser:
    """Purpose: Define DDCO simulation options. Input: none. Output: configured argument parser."""

    parser = argparse.ArgumentParser(description="Run a multi-species DDCO simulation with FFT convolutions")
    parser.add_argument("--train-step", type=int, default=None, help="Checkpoint step; default is latest complete step")
    parser.add_argument("--initial-frame", type=int, default=int(os.environ.get("INITIAL_FRAME", "2")))
    parser.add_argument(
        "--dt-fs",
        type=float,
        default=float(os.environ.get("DT_FS", os.environ.get("DT", "10.0"))),
        help="Explicit-Euler time step in femtoseconds (default: 10 fs)",
    )
    parser.add_argument("--steps", type=int, default=int(os.environ.get("T_STEPS", "500")))
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("SAVE_EVERY", "5")))
    parser.add_argument("--trajectory", default=None, help="Relative trajectory name to process")
    parser.add_argument("--trajectory-index", type=int, default=None, help="Process one 1-based trajectory index")
    parser.add_argument("--network-chunk", type=int, default=int(os.environ.get("NETWORK_CHUNK", "500000")))
    parser.add_argument(
        "--cache-general-basis",
        action="store_true",
        default=os.environ.get("CACHE_GENERAL_BASIS", "0").lower() in {"1", "true", "yes"},
        help="Cache model2 tensor FFTs for speed; leave off to minimize GPU memory",
    )
    parser.add_argument("--positivity", choices=("none", "clip"), default=os.environ.get("POSITIVITY", "none"))
    parser.add_argument("--output-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true", help="Permit CPU execution for small tests")
    return parser


def runtime_options(namespace: argparse.Namespace) -> RuntimeOptions:
    """Purpose: Validate parsed arguments. Input: argparse namespace. Output: immutable RuntimeOptions."""

    if namespace.initial_frame < 0:
        raise ValueError("initial-frame must be non-negative")
    if min(namespace.dt_fs, namespace.steps, namespace.save_every, namespace.network_chunk) <= 0:
        raise ValueError("dt-fs, steps, save-every and network-chunk must be positive")
    if namespace.train_step is not None and namespace.train_step <= 0:
        raise ValueError("train-step must be positive")
    if namespace.trajectory_index is not None and namespace.trajectory_index <= 0:
        raise ValueError("trajectory-index must be positive")
    return RuntimeOptions(
        train_step=namespace.train_step,
        initial_frame=namespace.initial_frame,
        dt_fs=namespace.dt_fs,
        steps=namespace.steps,
        save_every=namespace.save_every,
        trajectory=namespace.trajectory,
        trajectory_index=namespace.trajectory_index,
        network_chunk=namespace.network_chunk,
        cache_general_basis=namespace.cache_general_basis,
        positivity=namespace.positivity,
        output_dtype=namespace.output_dtype,
        overwrite=namespace.overwrite,
        allow_cpu=namespace.allow_cpu,
    )


def discover_initial_pdfs(config: SimulationConfig, options: RuntimeOptions) -> list[tuple[str, Path]]:
    """Purpose: Find selected MD-to-PDF initial states. Inputs: case and runtime options. Output: trajectory-name/path pairs."""

    case_root = config.pdf_directory / config.case_key
    pattern = f"frame_{options.initial_frame:04d}_step_*.npy"
    files = sorted(case_root.rglob(f"pdf_3d/{pattern}"), key=natural_key) if case_root.is_dir() else []
    if not files:
        raise FileNotFoundError(
            f"No {pattern} files below {case_root}. Run MD_to_pdf/md_to_pdf.py first."
        )
    entries = []
    for path in files:
        trajectory_directory = path.parent.parent
        name = trajectory_directory.relative_to(case_root).as_posix()
        entries.append((name, path))
    if options.trajectory is not None:
        entries = [entry for entry in entries if entry[0] == options.trajectory]
        if not entries:
            raise ValueError(f"Unknown trajectory {options.trajectory!r}")
    if options.trajectory_index is not None:
        if options.trajectory_index > len(entries):
            raise IndexError(f"trajectory-index exceeds the {len(entries)} discovered trajectories")
        entries = [entries[options.trajectory_index - 1]]
    return entries


def complete_checkpoint_steps(config: SimulationConfig) -> list[int]:
    """Purpose: Find steps available for every trained block. Input: simulation configuration. Output: sorted complete steps."""

    net_directory = config.training_directory / "net"
    step_sets = []
    for pair in pair_keys(len(config.species_names)):
        prefix = pair_prefix(pair)
        expression = re.compile(rf"^{prefix}_{config.model_kind}_(\d+)\.pt$")
        steps = {
            int(match.group(1))
            for path in net_directory.glob(f"{prefix}_{config.model_kind}_*.pt")
            if (match := expression.match(path.name))
        }
        step_sets.append(steps)
    complete = set.intersection(*step_sets) if step_sets else set()
    return sorted(complete)


def resolve_train_step(config: SimulationConfig, requested: int | None) -> int:
    """Purpose: Select and validate a common checkpoint step. Inputs: configuration and optional request. Output: resolved step."""

    available = complete_checkpoint_steps(config)
    if not available:
        raise FileNotFoundError(f"No complete checkpoints in {config.training_directory / 'net'}")
    if requested is None:
        return available[-1]
    if requested not in available:
        raise FileNotFoundError(f"Checkpoint {requested} is incomplete; complete steps are {available}")
    return requested


def import_training_kernel(code_root: Path):
    """Purpose: Import the exact architecture used in training. Input: code_github root. Output: KernelBlock class."""

    training_root = code_root / "training"
    sys.path.insert(0, str(training_root))
    from training_common import KernelBlock

    return KernelBlock


def load_state_dict(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    """Purpose: Load a PyTorch state dictionary with safe mode when supported. Inputs: path and device. Output: state mapping."""

    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_kernel_blocks(
    config: SimulationConfig,
    step: int,
    device: torch.device,
    code_root: Path,
) -> dict[tuple[int, int], torch.nn.Module]:
    """Purpose: Restore all trained kernel blocks. Inputs: config, checkpoint step, device and project root. Output: evaluated blocks."""

    kernel_class = import_training_kernel(code_root)
    width = int(os.environ.get("NETWORK_WIDTH", "10"))
    rank = int(os.environ.get("NUM_SEP", "4"))
    if rank != 4:
        raise ValueError("The public checkpoints require NUM_SEP=4")
    output = {}
    for pair in pair_keys(len(config.species_names)):
        block = kernel_class(pair, config.masses_mp, config.model_kind, rank, width).to(device)
        checkpoint = config.training_directory / "net" / f"{pair_prefix(pair)}_{config.model_kind}_{step}.pt"
        block.load_state_dict(load_state_dict(checkpoint, device))
        block.eval()
        block.requires_grad_(False)
        output[pair] = block
    return output


@torch.no_grad()
def evaluate_scalar_net(net: torch.nn.Module, values: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Purpose: Evaluate one radial network without excessive temporary memory. Inputs: network, scalar grid and chunk size. Output: grid-shaped values."""

    flat = values.reshape(-1)
    output = torch.empty_like(flat)
    for start in range(0, flat.numel(), chunk_size):
        stop = min(start + chunk_size, flat.numel())
        output[start:stop] = net(flat[start:stop, None]).squeeze(1)
    return output.reshape(values.shape)


def projector_grid(grid: VelocityGrid) -> torch.Tensor:
    """Purpose: Build P(u)=I-uuT/|u|^2 with P(0)=0. Input: velocity grid. Output: matrix field."""

    points = grid.relative_points
    safe = torch.clamp(grid.relative_squared, min=1.0e-12)
    identity = torch.eye(3, device=points.device, dtype=points.dtype)
    projector = identity - points[..., :, None] * points[..., None, :] / safe[..., None, None]
    return torch.where(grid.valid_relative[..., None, None], projector, torch.zeros_like(projector))


def gradient(pdf: torch.Tensor, dv: float) -> torch.Tensor:
    """Purpose: Compute a periodic centered velocity gradient. Inputs: PDF and cell width. Output: vector grid."""

    output = torch.empty((*pdf.shape, 3), device=pdf.device, dtype=pdf.dtype)
    for axis in range(3):
        output[..., axis] = (torch.roll(pdf, -1, axis) - torch.roll(pdf, 1, axis)) / (2.0 * dv)
    return output


def divergence(flux: torch.Tensor, dv: float) -> torch.Tensor:
    """Purpose: Compute a periodic centered velocity divergence. Inputs: vector flux and cell width. Output: scalar grid."""

    output = torch.zeros(flux.shape[:-1], device=flux.device, dtype=flux.dtype)
    for axis in range(3):
        output += (torch.roll(flux[..., axis], -1, axis) - torch.roll(flux[..., axis], 1, axis)) / (2.0 * dv)
    return output


def pdf_integral(pdf: torch.Tensor, dv3: float) -> torch.Tensor:
    """Purpose: Integrate one grid PDF. Inputs: PDF and cell volume. Output: scalar normalization."""

    return pdf.sum() * dv3


def mean_velocity(pdf: torch.Tensor, grid: VelocityGrid) -> torch.Tensor:
    """Purpose: Compute one species mean velocity in 1e4 m/s units. Inputs: PDF and grid. Output: three-vector."""

    norm = torch.clamp(pdf_integral(pdf, grid.dv3), min=1.0e-300)
    return (pdf[..., None] * grid.points).sum(dim=SPATIAL_DIMS) * grid.dv3 / norm


def mixture_velocity(pdfs: Sequence[torch.Tensor], config: SimulationConfig, grid: VelocityGrid) -> torch.Tensor:
    """Purpose: Compute the mass-density weighted mixture velocity. Inputs: species PDFs, case and grid. Output: three-vector."""

    means = [mean_velocity(pdf, grid) for pdf in pdfs]
    weights = [mass * density * float(pdf_integral(pdf, grid.dv3)) for mass, density, pdf in zip(config.masses_mp, config.densities_m3, pdfs)]
    return sum(weight * value for weight, value in zip(weights, means)) / sum(weights)


def fft_convolution(
    fft_kernel: torch.Tensor,
    fft_source: torch.Tensor,
    grid: VelocityGrid,
) -> torch.Tensor:
    """Purpose: Evaluate one circular FFT convolution. Inputs: transformed kernel/source and grid. Output: real midpoint-grid convolution."""

    value = torch.fft.ifftn(fft_kernel * fft_source, dim=SPATIAL_DIMS)
    return grid.reorder_convolution(value).real * grid.dv3


def factor_groups(
    encoder: torch.nn.Module,
    grid: VelocityGrid,
    centered_radius: torch.Tensor,
    reverse: bool,
    chunk_size: int,
) -> Iterable[tuple[torch.Tensor, list[tuple[float, torch.Tensor, torch.Tensor]]]]:
    """Purpose: Expand g^2 into radial convolution groups. Inputs: encoder, grids, row orientation and chunk size. Output: radial/self/source factor groups."""

    rank = int(encoder.rank)
    l_values = [evaluate_scalar_net(net, grid.relative_radius, chunk_size) for net in encoder.nets_l]
    m_values = [evaluate_scalar_net(net, centered_radius, chunk_size) for net in encoder.nets_m]
    n_values = [evaluate_scalar_net(net, centered_radius, chunk_size) for net in encoder.nets_n]
    envelope = torch.exp(-2.0 * centered_radius.square())

    for left in range(rank):
        for right in range(left, rank):
            pair_weight = 1.0 if left == right else 2.0
            radial = l_values[left] * l_values[right]
            factors: list[tuple[float, torch.Tensor, torch.Tensor]] = []
            if encoder.diagonal:
                if left == right:
                    factors.extend(
                        (
                            (1.0, m_values[left].square() * envelope, n_values[left].square() * envelope),
                            (2.0, m_values[left] * n_values[left] * envelope, m_values[left] * n_values[left] * envelope),
                            (1.0, n_values[left].square() * envelope, m_values[left].square() * envelope),
                        )
                    )
                else:
                    factors.extend(
                        (
                            (pair_weight, m_values[left] * m_values[right] * envelope, n_values[left] * n_values[right] * envelope),
                            (pair_weight, m_values[left] * n_values[right] * envelope, n_values[left] * m_values[right] * envelope),
                            (pair_weight, n_values[left] * m_values[right] * envelope, m_values[left] * n_values[right] * envelope),
                            (pair_weight, n_values[left] * n_values[right] * envelope, m_values[left] * m_values[right] * envelope),
                        )
                    )
            else:
                self_values = n_values if reverse else m_values
                other_values = m_values if reverse else n_values
                factors.append(
                    (
                        pair_weight,
                        self_values[left] * self_values[right] * envelope,
                        other_values[left] * other_values[right] * envelope,
                    )
                )
            yield radial, factors


@torch.no_grad()
def model1_factor_flux(
    fft_matrix_kernel: torch.Tensor,
    self_weight: torch.Tensor,
    other_weight: torch.Tensor,
    pdf_self: torch.Tensor,
    pdf_other: torch.Tensor,
    grad_self: torch.Tensor,
    grad_other: torch.Tensor,
    mass_self: float,
    mass_other: float,
    grid: VelocityGrid,
) -> torch.Tensor:
    """Purpose: Evaluate one g^2 P separated flux term. Inputs: FFT kernel, factors, PDFs, gradients, masses and grid. Output: vector flux."""

    fft_pdf = torch.fft.fftn(other_weight * pdf_other, dim=SPATIAL_DIMS)
    diffusion_matrix = fft_convolution(fft_matrix_kernel, fft_pdf[..., None, None], grid)
    diffusion = torch.einsum("...ij,...j->...i", diffusion_matrix, grad_self) / (mass_self**2)
    del fft_pdf, diffusion_matrix

    fft_gradient = torch.fft.fftn(other_weight[..., None] * grad_other, dim=SPATIAL_DIMS)
    transformed = torch.einsum("...ij,...j->...i", fft_matrix_kernel, fft_gradient)
    friction = fft_convolution(transformed, torch.ones((), device=transformed.device), grid)
    friction = pdf_self[..., None] * friction / (mass_self * mass_other)
    return self_weight[..., None] * (diffusion - friction)


class GeneralRadialBasis:
    """Purpose: Build, and optionally cache, radial tensor FFTs. Input: radial grid. Output: reusable convolution basis."""

    def __init__(self, radial: torch.Tensor, grid: VelocityGrid, cache_components: bool):
        """Purpose: Construct a zero-at-origin general basis. Inputs: radial factor, grid and cache policy. Output: initialized basis."""

        self.grid = grid
        self.radial = radial * grid.valid_relative
        self.cache_components = cache_components
        self.fft_zero = torch.fft.fftn(self.radial, dim=SPATIAL_DIMS)
        self.fft_second: dict[tuple[int, int], torch.Tensor] = {}
        self.fft_fourth: dict[tuple[int, int, int, int], torch.Tensor] = {}

    def second(self, first: int, second: int) -> torch.Tensor:
        """Purpose: Return FFT of L u_i u_j/|u|^2 with zero at u=0. Inputs: two indices. Output: complex scalar grid."""

        key = tuple(sorted((first, second)))
        if key not in self.fft_second:
            points = self.grid.relative_points
            numerator = points[..., key[0]] * points[..., key[1]]
            ratio = torch.where(
                self.grid.valid_relative,
                numerator / torch.clamp(self.grid.relative_squared, min=1.0e-12),
                torch.zeros_like(numerator),
            )
            value = torch.fft.fftn(self.radial * ratio, dim=SPATIAL_DIMS)
            if self.cache_components:
                self.fft_second[key] = value
                return self.fft_second[key]
            return value
        return self.fft_second[key]

    def fourth(self, indices: tuple[int, int, int, int]) -> torch.Tensor:
        """Purpose: Return FFT of L u_i u_j u_k u_l/|u|^4 with zero at u=0. Input: four indices. Output: complex scalar grid."""

        key = tuple(sorted(indices))
        if key not in self.fft_fourth:
            points = self.grid.relative_points
            numerator = torch.ones_like(self.grid.relative_squared)
            for index in key:
                numerator = numerator * points[..., index]
            denominator = torch.clamp(self.grid.relative_squared.square(), min=1.0e-24)
            ratio = torch.where(
                self.grid.valid_relative,
                numerator / denominator,
                torch.zeros_like(numerator),
            )
            value = torch.fft.fftn(self.radial * ratio, dim=SPATIAL_DIMS)
            if self.cache_components:
                self.fft_fourth[key] = value
                return self.fft_fourth[key]
            return value
        return self.fft_fourth[key]

    def convolve(self, fft_kernel: torch.Tensor, fft_fields: torch.Tensor) -> torch.Tensor:
        """Purpose: Convolve one cached scalar kernel with four source fields. Inputs: kernel and source FFTs. Output: four real fields."""

        return fft_convolution(fft_kernel[..., None], fft_fields, self.grid)


def ordered_pairs_for_symmetric_key(key: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    """Purpose: Expand a symmetric second-order key. Input: sorted index pair. Output: one or two ordered pairs."""

    return (key,) if key[0] == key[1] else (key, (key[1], key[0]))


def fourth_index_groups() -> dict[tuple[int, int, int, int], list[tuple[int, int, int, int]]]:
    """Purpose: Group 81 ordered fourth-order indices into 15 symmetric kernels. Input: none. Output: sorted-key mapping."""

    groups: dict[tuple[int, int, int, int], list[tuple[int, int, int, int]]] = {}
    for ordered in itertools.product(range(3), repeat=4):
        groups.setdefault(tuple(sorted(ordered)), []).append(ordered)
    return groups


FOURTH_GROUPS = fourth_index_groups()


@torch.no_grad()
def general_tensor_actions(
    basis: GeneralRadialBasis,
    fft_fields: torch.Tensor,
    local_gradient: torch.Tensor,
    centered_points: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Purpose: Apply the two formula-2.14 tensors by FFT. Inputs: radial basis, source FFTs, local gradient and c grid. Output: T1 diffusion/friction and T2 diffusion/friction vectors."""

    convolution_zero = basis.convolve(basis.fft_zero, fft_fields)
    scalar_zero = convolution_zero[..., 0]
    vector_zero = convolution_zero[..., 1:4]
    c_squared = centered_points.square().sum(dim=-1)
    c_dot_gradient = (centered_points * local_gradient).sum(dim=-1)
    c_dot_vector_zero = (centered_points * vector_zero).sum(dim=-1)

    diffusion_t1 = 4.0 * c_squared[..., None] * scalar_zero[..., None] * local_gradient
    friction_t1 = 4.0 * c_squared[..., None] * vector_zero
    diffusion_t2 = 4.0 * centered_points * c_dot_gradient[..., None] * scalar_zero[..., None]
    friction_t2 = 4.0 * centered_points * c_dot_vector_zero[..., None]
    second_contraction = torch.zeros_like(convolution_zero)

    for first in range(3):
        for second in range(first, 3):
            key = (first, second)
            value = basis.convolve(basis.second(first, second), fft_fields)
            multiplicity = 1.0 if first == second else 2.0
            second_contraction += (
                multiplicity
                * centered_points[..., first, None]
                * centered_points[..., second, None]
                * value
            )
            for row, column in ordered_pairs_for_symmetric_key(key):
                diffusion_t1[..., row] -= 4.0 * c_squared * value[..., 0] * local_gradient[..., column]
                friction_t1[..., row] -= 4.0 * c_squared * value[..., 1 + column]

                diffusion_t2 -= (
                    4.0
                    * centered_points
                    * (centered_points[..., column] * value[..., 0] * local_gradient[..., row])[..., None]
                )
                friction_t2 -= (
                    4.0
                    * centered_points
                    * (centered_points[..., column] * value[..., 1 + row])[..., None]
                )

                diffusion_t2[..., row] -= (
                    4.0 * centered_points[..., column] * value[..., 0] * c_dot_gradient
                )
                friction_t2[..., row] -= (
                    4.0
                    * centered_points[..., column]
                    * (centered_points * value[..., 1:4]).sum(dim=-1)
                )
            del value

    diffusion_t1 -= 4.0 * second_contraction[..., 0, None] * local_gradient
    friction_t1 -= 4.0 * second_contraction[..., 1:4]
    del second_contraction, convolution_zero

    for key, ordered_indices in FOURTH_GROUPS.items():
        value = basis.convolve(basis.fourth(key), fft_fields)
        for first, second, row, column in ordered_indices:
            coefficient = centered_points[..., first] * centered_points[..., second]
            diffusion_addition = 4.0 * coefficient * value[..., 0] * local_gradient[..., column]
            friction_addition = 4.0 * coefficient * value[..., 1 + column]
            diffusion_t1[..., row] += diffusion_addition
            diffusion_t2[..., row] += diffusion_addition
            friction_t1[..., row] += friction_addition
            friction_t2[..., row] += friction_addition
        del value

    return diffusion_t1, friction_t1, diffusion_t2, friction_t2


@torch.no_grad()
def model1_block_flux(
    block: torch.nn.Module,
    reverse: bool,
    pdf_self: torch.Tensor,
    pdf_other: torch.Tensor,
    grad_self: torch.Tensor,
    grad_other: torch.Tensor,
    mass_self: float,
    mass_other: float,
    centered_radius: torch.Tensor,
    grid: VelocityGrid,
    chunk_size: int,
) -> torch.Tensor:
    """Purpose: Assemble one ordered model1 block. Inputs: block orientation, PDFs, gradients, masses, centered grid and controls. Output: vector flux."""

    total = torch.zeros_like(grad_self)
    projector = projector_grid(grid)
    for radial, factors in factor_groups(block.encoder_g1, grid, centered_radius, reverse, chunk_size):
        fft_matrix = torch.fft.fftn(radial[..., None, None] * projector, dim=SPATIAL_DIMS)
        for coefficient, self_weight, other_weight in factors:
            total += coefficient * model1_factor_flux(
                fft_matrix,
                self_weight,
                other_weight,
                pdf_self,
                pdf_other,
                grad_self,
                grad_other,
                mass_self,
                mass_other,
                grid,
            )
        del fft_matrix
    return total


@torch.no_grad()
def accumulate_general_encoder(
    total: torch.Tensor,
    encoder: torch.nn.Module,
    contribution: str,
    reverse: bool,
    pdf_self: torch.Tensor,
    pdf_other: torch.Tensor,
    grad_self: torch.Tensor,
    grad_other: torch.Tensor,
    mass_self: float,
    mass_other: float,
    centered_points: torch.Tensor,
    centered_radius: torch.Tensor,
    grid: VelocityGrid,
    chunk_size: int,
    cache_general_basis: bool,
) -> None:
    """Purpose: Add g1^2(T1-T2) or g2^2 T2 convolution terms. Inputs: accumulator, encoder, orientation, state, masses and grids. Output: in-place flux update."""

    for radial, factors in factor_groups(encoder, grid, centered_radius, reverse, chunk_size):
        basis = GeneralRadialBasis(radial, grid, cache_general_basis)
        for coefficient, self_weight, other_weight in factors:
            source_fields = torch.cat(
                ((other_weight * pdf_other)[..., None], other_weight[..., None] * grad_other),
                dim=-1,
            )
            fft_fields = torch.fft.fftn(source_fields, dim=SPATIAL_DIMS)
            d1, f1, d2, f2 = general_tensor_actions(
                basis, fft_fields, grad_self, centered_points
            )
            if contribution == "g1":
                diffusion, friction = d1 - d2, f1 - f2
            elif contribution == "g2":
                diffusion, friction = d2, f2
            else:
                raise ValueError(f"Unknown general contribution: {contribution}")
            total += coefficient * self_weight[..., None] * (
                diffusion / (mass_self**2)
                - pdf_self[..., None] * friction / (mass_self * mass_other)
            )
            del source_fields, fft_fields, d1, f1, d2, f2, diffusion, friction
        del basis


@torch.no_grad()
def model2_block_flux(
    block: torch.nn.Module,
    reverse: bool,
    pdf_self: torch.Tensor,
    pdf_other: torch.Tensor,
    grad_self: torch.Tensor,
    grad_other: torch.Tensor,
    mass_self: float,
    mass_other: float,
    centered_points: torch.Tensor,
    centered_radius: torch.Tensor,
    grid: VelocityGrid,
    chunk_size: int,
    cache_general_basis: bool,
) -> torch.Tensor:
    """Purpose: Assemble formula-2.14 model2 by finite FFT convolutions. Inputs: block orientation, state, masses, centered grid and controls. Output: vector flux."""

    if block.encoder_g2 is None:
        raise RuntimeError("model2 checkpoint has no g2 encoder")
    total = torch.zeros_like(grad_self)
    accumulate_general_encoder(
        total,
        block.encoder_g1,
        "g1",
        reverse,
        pdf_self,
        pdf_other,
        grad_self,
        grad_other,
        mass_self,
        mass_other,
        centered_points,
        centered_radius,
        grid,
        chunk_size,
        cache_general_basis,
    )
    accumulate_general_encoder(
        total,
        block.encoder_g2,
        "g2",
        reverse,
        pdf_self,
        pdf_other,
        grad_self,
        grad_other,
        mass_self,
        mass_other,
        centered_points,
        centered_radius,
        grid,
        chunk_size,
        cache_general_basis,
    )
    return total


@torch.no_grad()
def collision_fluxes(
    pdfs: Sequence[torch.Tensor],
    blocks: dict[tuple[int, int], torch.nn.Module],
    config: SimulationConfig,
    grid: VelocityGrid,
    chunk_size: int,
    cache_general_basis: bool = False,
) -> list[torch.Tensor]:
    """Purpose: Sum every ordered species collision block. Inputs: PDFs, trained blocks, case, grid and chunk size. Output: one flux per species."""

    gradients = [gradient(pdf, grid.dv) for pdf in pdfs]
    center = mixture_velocity(pdfs, config, grid)
    centered_points = grid.points - center
    centered_radius = centered_points.square().sum(dim=-1).sqrt()
    fluxes = [torch.zeros_like(value) for value in gradients]
    for pair, block in blocks.items():
        left, right = pair
        rows = (left,) if left == right else (left, right)
        for row in rows:
            other = right if row == left else left
            reverse = row != left
            arguments = (
                block,
                reverse,
                pdfs[row],
                pdfs[other],
                gradients[row],
                gradients[other],
                float(config.masses_mp[row]),
                float(config.masses_mp[other]),
            )
            if config.model_kind == "model1":
                block_flux = model1_block_flux(
                    *arguments, centered_radius, grid, chunk_size
                )
            else:
                block_flux = model2_block_flux(
                    *arguments,
                    centered_points,
                    centered_radius,
                    grid,
                    chunk_size,
                    cache_general_basis,
                )
            density_ratio = config.densities_m3[other] / REFERENCE_DENSITY_M3
            fluxes[row] += density_ratio * block_flux
            del block_flux
    return fluxes


def measure_state(
    pdfs: Sequence[torch.Tensor], config: SimulationConfig, grid: VelocityGrid
) -> dict[str, np.ndarray]:
    """Purpose: Measure normalization, 3D mean velocity, temperature and entropy. Inputs: PDFs, case and grid. Output: NumPy diagnostics."""

    normalization = []
    means = []
    directional_temperature = []
    entropy = []
    negative_mass = []
    boundary_absolute_mass = []
    for pdf, mass in zip(pdfs, config.masses_mp):
        norm = pdf_integral(pdf, grid.dv3)
        mean = mean_velocity(pdf, grid)
        variance = (
            pdf[..., None] * (grid.points - mean).square()
        ).sum(dim=SPATIAL_DIMS) * grid.dv3 / torch.clamp(norm, min=1.0e-300)
        temperature = mass * PROTON_MASS_KG * VELOCITY_UNIT_M_S**2 * variance / EV_J
        positive = torch.clamp(pdf, min=0.0)
        entropy_argument = torch.clamp(positive, min=1.0e-300)
        boundary_width = min(4, max(1, grid.nv // 10))
        interior = pdf[
            boundary_width:-boundary_width,
            boundary_width:-boundary_width,
            boundary_width:-boundary_width,
        ]
        normalization.append(float(norm))
        means.append(mean.detach().cpu().numpy())
        directional_temperature.append(temperature.detach().cpu().numpy())
        entropy.append(float(-(positive * torch.log(entropy_argument)).sum() * grid.dv3))
        negative_mass.append(float(torch.clamp(-pdf, min=0.0).sum() * grid.dv3))
        boundary_absolute_mass.append(
            float((pdf.abs().sum() - interior.abs().sum()) * grid.dv3)
        )
    mean_array = np.asarray(means)
    temperature_array = np.asarray(directional_temperature)
    return {
        "normalization": np.asarray(normalization),
        "mean_velocity": mean_array,
        "mean_velocity_m_s": mean_array * VELOCITY_UNIT_M_S,
        "mean_velocity_km_s": mean_array * VELOCITY_UNIT_M_S / 1.0e3,
        "temperature_directional_ev": temperature_array,
        "temperature_ev": temperature_array.mean(axis=1),
        "entropy": np.asarray(entropy),
        "minimum_pdf": np.asarray([float(pdf.min()) for pdf in pdfs]),
        "negative_mass": np.asarray(negative_mass),
        "boundary_absolute_mass": np.asarray(boundary_absolute_mass),
    }


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    """Purpose: Save an NPY array atomically. Inputs: path and array. Output: completed file."""

    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value)
    os.replace(temporary, path)


def atomic_save_npz(path: Path, payload: dict[str, np.ndarray]) -> None:
    """Purpose: Save an NPZ archive atomically. Inputs: path and named arrays. Output: completed archive."""

    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **payload)
    os.replace(temporary, path)


def save_pdf_state(
    output_directory: Path,
    pdfs: Sequence[torch.Tensor],
    species_names: Sequence[str],
    step: int,
    time_fs: float,
    dtype: str,
) -> dict[str, str]:
    """Purpose: Save every species PDF at one time. Inputs: directory, PDFs, names, step, time and dtype. Output: relative file mapping."""

    result = {}
    for name, pdf in zip(species_names, pdfs):
        species_directory = output_directory / f"pdf_{name.lower()}"
        species_directory.mkdir(parents=True, exist_ok=True)
        path = species_directory / f"step_{step:08d}_time_{time_fs:.8f}fs.npy"
        atomic_save_npy(path, pdf.detach().cpu().numpy().astype(dtype, copy=False))
        result[name] = str(path.relative_to(output_directory))
    return result


def apply_positivity(pdfs: Sequence[torch.Tensor], policy: str, dv3: float) -> None:
    """Purpose: Optionally clip and renormalize negative PDF cells. Inputs: PDFs, policy and cell volume. Output: in-place updated PDFs."""

    if policy == "none":
        return
    for pdf in pdfs:
        pdf.clamp_(min=0.0)
        pdf /= torch.clamp(pdf_integral(pdf, dv3), min=1.0e-300)


def write_results(
    output_directory: Path,
    records: list[dict[str, np.ndarray]],
    saved_steps: list[int],
    times_fs: list[float],
    index_rows: list[dict[str, object]],
    metadata: dict[str, object],
) -> None:
    """Purpose: Finalize moment, index and metadata files. Inputs: output path and accumulated records. Output: persistent result files."""

    keys = records[0].keys()
    payload = {key: np.stack([record[key] for record in records]) for key in keys}
    payload["saved_steps"] = np.asarray(saved_steps, dtype=np.int64)
    payload["time_fs"] = np.asarray(times_fs)
    payload["time_ps"] = np.asarray(times_fs) * 1.0e-3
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
    config: SimulationConfig,
    options: RuntimeOptions,
    blocks: dict[tuple[int, int], torch.nn.Module],
    train_step: int,
    device: torch.device,
) -> None:
    """Purpose: Evolve and save one trajectory initial state. Inputs: trajectory, config, options, blocks, step and device. Output: PDF and moment files."""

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

    output_directory = config.output_directory / name / f"{config.model_kind}_train_{train_step}"
    if output_directory.exists() and (output_directory / "moments.npz").exists() and not options.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=True)
    atomic_save_npy(output_directory / "velocity_bin_centers.npy", grid.centers_cpu)

    records = []
    saved_steps = []
    times_fs = []
    index_rows = []

    def save(step: int) -> None:
        """Purpose: Save the current closure state. Input: simulation step. Output: appended PDF and diagnostics files."""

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
            fluxes = collision_fluxes(
                pdfs,
                blocks,
                config,
                grid,
                options.network_chunk,
                options.cache_general_basis,
            )
        except torch.OutOfMemoryError as error:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            raise RuntimeError(
                "GPU memory exhausted in DDCO simulation. Keep --cache-general-basis off, "
                "reduce NETWORK_CHUNK, or reduce NV."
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
        "model": config.model_kind,
        "kernel_formula": (
            "g1^2 P" if config.model_kind == "model1" else
            "g1^2 |P r|^2 P + (g2^2-g1^2) (P r)(P r)^T"
        ),
        "model2_fft_decomposition": (
            "L, L*u_i*u_j/|u|^2, L*u_i*u_j*u_k*u_l/|u|^4; all are zero at u=0"
            if config.model_kind == "model2" else None
        ),
        "initial_pdf": str(initial_path.resolve()),
        "train_step": train_step,
        "species_names": config.species_names,
        "masses_mp": config.masses_mp,
        "densities_m3": config.densities_m3,
        "reference_density_m3": REFERENCE_DENSITY_M3,
        "velocity_unit_m_s": VELOCITY_UNIT_M_S,
        "dt_fs": options.dt_fs,
        "steps": options.steps,
        "save_every": options.save_every,
        "cache_general_basis": options.cache_general_basis,
        "positivity": options.positivity,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_results(output_directory, records, saved_steps, times_fs, index_rows, metadata)
    print(f"saved={output_directory}", flush=True)


def run_simulation(config: SimulationConfig) -> None:
    """Purpose: Run selected trajectories for one trained DDCO case. Input: simulation configuration. Output: per-trajectory PDF and moment datasets."""

    namespace = build_parser().parse_args()
    options = runtime_options(namespace)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    allow_cpu = options.allow_cpu or os.environ.get("ALLOW_CPU", "0").lower() in {"1", "true", "yes"}
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError("CUDA is required for production; pass --allow-cpu only for small tests")
    if config.model_kind not in {"model1", "model2"}:
        raise ValueError(f"Unknown model kind: {config.model_kind}")
    if not (len(config.species_names) == len(config.masses_mp) == len(config.densities_m3)):
        raise ValueError("Species, mass and density arrays must have equal lengths")

    train_step = resolve_train_step(config, options.train_step)
    code_root = Path(__file__).resolve().parents[1]
    blocks = load_kernel_blocks(config, train_step, device, code_root)
    trajectories = discover_initial_pdfs(config, options)
    print(
        f"case={config.case_key} model={config.model_kind} train_step={train_step} "
        f"device={device} trajectories={len(trajectories)} velocity_unit={VELOCITY_UNIT_M_S:.0e}m/s",
        flush=True,
    )
    for name, initial_path in trajectories:
        simulate_trajectory(name, initial_path, config, options, blocks, train_step, device)
