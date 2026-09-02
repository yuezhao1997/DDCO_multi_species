#!/usr/bin/env python3
"""Shared weak-form training code for the public multi-species DDCO models."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR


torch.set_default_dtype(torch.float64)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
EV_J = 1.602176634e-19
PROTON_MASS_KG = 1.67262192369e-27
RAW_H5MD_VELOCITY_UNIT_M_S = 1.0e5
VELOCITY_UNIT_M_S = 1.0e4
RAW_TO_TRAINING_VELOCITY = RAW_H5MD_VELOCITY_UNIT_M_S / VELOCITY_UNIT_M_S
REFERENCE_TEMPERATURE_EV = 0.2
REFERENCE_DENSITY_M3 = 1.0e24
N_TEST = 21
PAIR_LABELS = "ABC"
VALIDATED_TRAJECTORY_LAYOUTS: set[tuple[Path, tuple[int, ...]]] = set()


@dataclass(frozen=True)
class CaseConfig:
    """Purpose: Store one mixture case. Inputs: names, masses, counts, densities and data path. Output: immutable configuration."""

    key: str
    species_names: tuple[str, ...]
    masses_mp: tuple[float, ...]
    particle_counts: tuple[int, ...]
    densities_m3: tuple[float, ...]
    data_directory: Path


def activation(values: torch.Tensor) -> torch.Tensor:
    """Purpose: Apply the scalar-network nonlinearity. Input: tensor values. Output: sigmoid-transformed tensor."""

    return torch.sigmoid(values)


class ScalarNet(nn.Module):
    """Purpose: Approximate one radial scalar factor. Input: one scalar invariant. Output: one learned scalar."""

    def __init__(self, width: int) -> None:
        """Purpose: Construct five hidden affine layers. Input: hidden width. Output: initialized module."""

        super().__init__()
        self.layer_in = nn.Linear(1, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(4))
        self.layer_out = nn.Linear(width, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Purpose: Evaluate the radial network. Input: tensor shaped (N,1). Output: tensor shaped (N,1)."""

        output = activation(self.layer_in(values))
        for layer in self.hidden:
            output = activation(layer(output))
        return self.layer_out(output)


class SeparatedEncoder(nn.Module):
    """Purpose: Represent one g encoder with rank-four L/M/N factors. Input: scalar velocity invariants. Output: scalar g values."""

    def __init__(self, rank: int, width: int, diagonal: bool) -> None:
        """Purpose: Construct separated factors. Inputs: rank, width and diagonal symmetry flag. Output: initialized encoder."""

        super().__init__()
        self.rank = rank
        self.diagonal = diagonal
        self.nets_l = nn.ModuleList(ScalarNet(width) for _ in range(rank))
        self.nets_m = nn.ModuleList(ScalarNet(width) for _ in range(rank))
        self.nets_n = nn.ModuleList(ScalarNet(width) for _ in range(rank))

    def forward(
        self,
        velocity_left: torch.Tensor,
        velocity_right: torch.Tensor,
        mixture_velocity: torch.Tensor,
    ) -> torch.Tensor:
        """Purpose: Evaluate a separated encoder. Inputs: ordered velocity pairs and mixture velocity. Output: g for every pair."""

        center = mixture_velocity.to(velocity_left)
        c_left = velocity_left - center
        c_right = velocity_right - center
        distance = torch.linalg.vector_norm(velocity_left - velocity_right, dim=1, keepdim=True)
        radius_left = torch.linalg.vector_norm(c_left, dim=1, keepdim=True)
        radius_right = torch.linalg.vector_norm(c_right, dim=1, keepdim=True)
        value = torch.zeros_like(distance)
        for net_l, net_m, net_n in zip(self.nets_l, self.nets_m, self.nets_n):
            if self.diagonal:
                radial = net_m(radius_left) * net_n(radius_right)
                radial = radial + net_n(radius_left) * net_m(radius_right)
            else:
                radial = net_m(radius_left) * net_n(radius_right)
            value = value + net_l(distance) * radial
        envelope = torch.exp(-(radius_left.square() + radius_right.square()))
        return value * envelope


def orthogonal_projector(
    velocity_left: torch.Tensor, velocity_right: torch.Tensor
) -> torch.Tensor:
    """Purpose: Construct P=I-uu^T/|u|^2. Inputs: paired velocities. Output: (N,3,3) projectors, zero at u=0."""

    relative_velocity = velocity_left - velocity_right
    norm_squared = relative_velocity.square().sum(dim=1)
    safe_norm_squared = torch.clamp(norm_squared, min=1.0e-12)
    identity = torch.eye(3, device=velocity_left.device, dtype=velocity_left.dtype)
    identity = identity.expand(velocity_left.shape[0], 3, 3)
    projector = identity - (
        relative_velocity[:, :, None] * relative_velocity[:, None, :]
        / safe_norm_squared[:, None, None]
    )
    return torch.where(
        (norm_squared > 1.0e-12)[:, None, None], projector, torch.zeros_like(projector)
    )


class KernelBlock(nn.Module):
    """Purpose: Represent one unordered species block. Input: ordered velocities. Output: reciprocal row kernels."""

    def __init__(
        self,
        pair: tuple[int, int],
        masses_mp: Sequence[float],
        model_kind: str,
        rank: int,
        width: int,
    ) -> None:
        """Purpose: Build a simple or general block. Inputs: species pair, masses, model kind, rank and width. Output: initialized block."""

        super().__init__()
        if model_kind not in {"model1", "model2"}:
            raise ValueError(f"Unknown model kind: {model_kind}")
        self.pair = pair
        self.masses_mp = tuple(float(value) for value in masses_mp)
        self.model_kind = model_kind
        diagonal = pair[0] == pair[1]
        self.encoder_g1 = SeparatedEncoder(rank, width, diagonal)
        self.encoder_g2 = SeparatedEncoder(rank, width, diagonal) if model_kind == "model2" else None

    def ordered_base_kernel(
        self,
        velocity_left: torch.Tensor,
        velocity_right: torch.Tensor,
        mixture_velocity: torch.Tensor,
    ) -> torch.Tensor:
        """Purpose: Evaluate omega_st before the row-mass factor. Inputs: velocities in stored species order and mixture velocity. Output: PSD kernel matrices."""

        projector = orthogonal_projector(velocity_left, velocity_right)
        g1 = self.encoder_g1(velocity_left, velocity_right, mixture_velocity).squeeze(1)
        if self.model_kind == "model1":
            return g1.square()[:, None, None] * projector

        center = mixture_velocity.to(velocity_left)
        vector_r = (velocity_left - center) + (velocity_right - center)
        projected_r = torch.bmm(projector, vector_r[:, :, None]).squeeze(2)
        projected_r_outer = projected_r[:, :, None] * projected_r[:, None, :]
        projected_r_squared = projected_r.square().sum(dim=1)
        if self.encoder_g2 is None:
            raise RuntimeError("model2 requires the second encoder")
        g2 = self.encoder_g2(velocity_left, velocity_right, mixture_velocity).squeeze(1)
        return (
            g1.square()[:, None, None] * projected_r_squared[:, None, None] * projector
            + (g2.square() - g1.square())[:, None, None] * projected_r_outer
        )

    def row_kernel(
        self,
        velocity_self: torch.Tensor,
        velocity_other: torch.Tensor,
        row_species: int,
        mixture_velocity: torch.Tensor,
    ) -> torch.Tensor:
        """Purpose: Evaluate a collision-row kernel. Inputs: row/other velocities, row index and mixture velocity. Output: omega divided by row mass."""

        left, right = self.pair
        if row_species == left:
            base = self.ordered_base_kernel(velocity_self, velocity_other, mixture_velocity)
        elif row_species == right and left != right:
            base = self.ordered_base_kernel(velocity_other, velocity_self, mixture_velocity)
        else:
            raise ValueError(f"Species {row_species} is not a valid row for pair {self.pair}")
        return base / self.masses_mp[row_species]


def pair_keys(n_species: int) -> tuple[tuple[int, int], ...]:
    """Purpose: Enumerate diagonal and unique cross blocks. Input: species count. Output: pairs with i<=j."""

    return tuple((left, right) for left in range(n_species) for right in range(left, n_species))


def pair_prefix(pair: tuple[int, int]) -> str:
    """Purpose: Convert a species pair to a checkpoint prefix. Input: integer pair. Output: AA, AB, and similar label."""

    return PAIR_LABELS[pair[0]] + PAIR_LABELS[pair[1]]


def build_kernels(
    config: CaseConfig, model_kind: str, rank: int, width: int
) -> nn.ModuleDict:
    """Purpose: Build all mixture kernel blocks. Inputs: case, model kind, rank and width. Output: ModuleDict on the active device."""

    kernels = nn.ModuleDict(
        {
            pair_prefix(pair): KernelBlock(pair, config.masses_mp, model_kind, rank, width)
            for pair in pair_keys(len(config.species_names))
        }
    )
    return kernels.to(DEVICE)


def find_particle_group(h5: h5py.File) -> str:
    """Purpose: Locate an H5MD velocity group. Input: open H5 file. Output: particles/all or particles/mobile path."""

    for group in ("particles/all", "particles/mobile"):
        if f"{group}/velocity/value" in h5:
            return group
    raise KeyError("The H5MD file has no supported velocity dataset")


def validate_trajectory_layout(
    path: Path, group: str, h5: h5py.File, particle_counts: tuple[int, ...]
) -> None:
    """Purpose: Validate saved contiguous species labels once per file. Inputs: file path, group, handle and expected counts. Output: cached validation."""

    key = (path.resolve(), particle_counts)
    if key in VALIDATED_TRAJECTORY_LAYOUTS:
        return
    species_path = f"{group}/species/value"
    if species_path not in h5:
        raise KeyError(f"Missing /{species_path}; training requires saved species labels")
    species_dataset = h5[species_path]
    labels = np.asarray(
        species_dataset[:] if species_dataset.ndim == 1 else species_dataset[0],
        dtype=np.int64,
    ).reshape(-1)
    if labels.size != sum(particle_counts):
        raise ValueError(f"Species-label count mismatch in {path}: {labels.size}")
    start = 0
    for species, count in enumerate(particle_counts, start=1):
        stop = start + count
        if not np.all(labels[start:stop] == species):
            raise ValueError(
                f"Species ordering/count mismatch in {path}; expected contiguous labels "
                f"1..{len(particle_counts)} with counts {particle_counts}. "
                "Use dump_modify sort id when generating H5MD."
            )
        start = stop
    VALIDATED_TRAJECTORY_LAYOUTS.add(key)


def natural_path_key(path: Path) -> list[object]:
    """Purpose: Sort paths containing integer trajectory labels naturally. Input: path. Output: text/integer sort key."""

    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.as_posix())
    ]


def collect_trajectories(
    config: CaseConfig,
    requested_names: Sequence[str] = (),
    requested_indices: Sequence[int] = (),
) -> list[Path]:
    """Purpose: Discover and optionally select training trajectories. Inputs: case plus relative names or 1-based indices. Output: selected H5MD paths."""

    data_root = Path(os.environ.get("DATA_ROOT", str(config.data_directory))).expanduser().resolve()
    pattern = os.environ.get("DATA_GLOB", "*.h5md")
    files = sorted(
        (path.resolve() for path in data_root.rglob(pattern) if path.is_file()),
        key=natural_path_key,
    )
    if not files:
        raise FileNotFoundError(f"No H5MD files matching {pattern!r} under {data_root}")
    if any(index <= 0 or index > len(files) for index in requested_indices):
        raise IndexError(
            f"Trajectory indices are 1-based and must lie in [1, {len(files)}]"
        )

    selected: set[Path] = {files[index - 1] for index in requested_indices}
    relative_names = {path: path.relative_to(data_root).as_posix() for path in files}
    for raw_name in requested_names:
        name = raw_name.strip().removeprefix("./").rstrip("/")
        if not name:
            continue
        matches = [
            path
            for path in files
            if name
            in {
                relative_names[path],
                path.name,
                path.stem,
                path.parent.name,
            }
        ]
        if not matches:
            available = ", ".join(relative_names[path] for path in files)
            raise ValueError(f"Unknown trajectory {raw_name!r}; available files: {available}")
        if len(matches) > 1:
            choices = ", ".join(relative_names[path] for path in matches)
            raise ValueError(
                f"Ambiguous trajectory {raw_name!r}; use one relative path from: {choices}"
            )
        selected.add(matches[0])

    if requested_names or requested_indices:
        return [path for path in files if path in selected]
    return files


def thermal_sigma(mass_mp: float) -> float:
    """Purpose: Calculate sqrt(kT/m) in 1e4 m/s units. Input: mass in proton masses. Output: dimensionless thermal sigma."""

    return float(
        np.sqrt(REFERENCE_TEMPERATURE_EV * EV_J / (mass_mp * PROTON_MASS_KG))
        / VELOCITY_UNIT_M_S
    )


def test_functions(
    velocity: torch.Tensor, mass_mp: float, mixture_velocity: torch.Tensor
) -> torch.Tensor:
    """Purpose: Evaluate 21 weak-form probes. Inputs: particle velocities, species mass and mixture velocity. Output: (N,21) probe matrix."""

    centered = (velocity - mixture_velocity.to(velocity)) / thermal_sigma(mass_mp)
    x, y, z = centered[:, 0], centered[:, 1], centered[:, 2]
    radius_squared = centered.square().sum(dim=1)
    envelope = torch.exp(-0.25 * radius_squared)
    centers = (
        centered.new_tensor([0.5, 0.5, 0.5]),
        centered.new_tensor([0.5, 0.5, -0.5]),
        centered.new_tensor([0.2, 0.2, 0.2]),
        centered.new_tensor([0.2, 0.2, -0.2]),
    )
    values = [
        torch.exp(-radius_squared),
        radius_squared * torch.exp(-0.2 * radius_squared),
        torch.exp(-(radius_squared - 1.0).square()),
        torch.exp(-(radius_squared - 0.5).square()),
        torch.exp(-(radius_squared - 0.2).square()),
        x * envelope,
        y * envelope,
        z * envelope,
        (x.square() - y.square()) * envelope,
        (2.0 * z.square() - x.square() - y.square()) * envelope,
        x * y * envelope,
    ]
    for local_center in centers:
        values.append(torch.exp(-(centered - local_center).square().sum(dim=1)))
        values.append(torch.exp(-(centered + local_center).square().sum(dim=1)))
    values.append(torch.exp(-(centered + centered.new_tensor([0.5, 0.5, 0.0])).square().sum(dim=1)))
    values.append(torch.exp(-(centered - centered.new_tensor([1.0, 0.0, 0.0])).square().sum(dim=1)))
    return torch.stack(values, dim=1)


def mixture_mean_velocity(velocities: Sequence[torch.Tensor], config: CaseConfig) -> torch.Tensor:
    """Purpose: Compute the mass-concentration mean velocity. Inputs: species snapshots and case. Output: tensor shaped (1,3)."""

    numerator = sum(
        mass * count * values.mean(dim=0, keepdim=True)
        for mass, count, values in zip(config.masses_mp, config.particle_counts, velocities)
    )
    denominator = sum(mass * count for mass, count in zip(config.masses_mp, config.particle_counts))
    return numerator / denominator


def load_snapshot(path: Path, relative_time: int, start_frame: int, config: CaseConfig) -> dict[str, object]:
    """Purpose: Read and scale one multi-species H5MD frame. Inputs: file, relative time, first frame and case. Output: CPU velocities and mixture mean."""

    with h5py.File(path, "r") as h5:
        group = find_particle_group(h5)
        dataset = h5[f"{group}/velocity/value"]
        if int(dataset.shape[1]) != sum(config.particle_counts):
            raise ValueError(f"Particle count mismatch in {path}: {dataset.shape[1]}")
        frame = start_frame + relative_time
        if frame < 0 or frame >= int(dataset.shape[0]):
            raise IndexError(
                f"Requested frame {frame} from {path}, which has {dataset.shape[0]} frames"
            )
        validate_trajectory_layout(path, group, h5, config.particle_counts)
        velocities = []
        offset = 0
        for count in config.particle_counts:
            raw = np.asarray(dataset[frame, offset : offset + count, :], dtype=np.float64)
            if not np.isfinite(raw).all():
                raise FloatingPointError(f"NaN or Inf velocity in {path} at frame {frame}")
            velocities.append(torch.from_numpy(raw * RAW_TO_TRAINING_VELOCITY))
            offset += count
    return {"velocities": velocities, "mixture_velocity": mixture_mean_velocity(velocities, config)}


def frame_time_step(path: Path, start_frame: int) -> float:
    """Purpose: Read the physical interval between adjacent H5MD frames. Inputs: trajectory and first frame. Output: interval in femtoseconds."""

    with h5py.File(path, "r") as h5:
        group = find_particle_group(h5)
        times = np.asarray(h5[f"{group}/velocity/time"]).reshape(-1)
    if len(times) <= start_frame + 1:
        raise ValueError(f"Insufficient time frames in {path}")
    return float(times[start_frame + 1] - times[start_frame])


def mean_test_functions(
    velocity_cpu: torch.Tensor,
    mass_mp: float,
    mixture_velocity: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Purpose: Average probes without loading all particles onto the GPU. Inputs: CPU velocities, mass, mixture velocity and chunk size. Output: 21 CPU means."""

    total = torch.zeros(N_TEST, device=DEVICE)
    for start in range(0, velocity_cpu.shape[0], chunk_size):
        batch = velocity_cpu[start : start + chunk_size].to(DEVICE)
        total += test_functions(batch, mass_mp, mixture_velocity).sum(dim=0)
    return (total / velocity_cpu.shape[0]).cpu()


def cache_path(
    trajectories: Sequence[Path], config: CaseConfig, start_frame: int, intervals: int
) -> Path:
    """Purpose: Create a content-sensitive weak-moment cache path. Inputs: files, case and frame range. Output: cache filename."""

    signature = [
        repr(config),
        repr((start_frame, intervals, VELOCITY_UNIT_M_S, RAW_TO_TRAINING_VELOCITY)),
        inspect.getsource(test_functions),
        inspect.getsource(load_snapshot),
        inspect.getsource(mixture_mean_velocity),
    ]
    for path in trajectories:
        stat = path.stat()
        signature.append(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}")
    digest = hashlib.sha256("\n".join(signature).encode()).hexdigest()[:16]
    return Path(__file__).resolve().parent / "cache" / f"{config.key}_{digest}.pt"


def precompute_md_moments(
    trajectories: Sequence[Path],
    config: CaseConfig,
    start_frame: int,
    intervals: int,
    chunk_size: int,
) -> torch.Tensor:
    """Purpose: Precompute MD weak moments. Inputs: trajectories, case, frame range and chunk size. Output: (trajectory,time,species,test) CPU tensor."""

    path = cache_path(trajectories, config, start_frame, intervals)
    expected_shape = (len(trajectories), intervals + 1, len(config.species_names), N_TEST)
    if path.exists():
        cached = torch.load(path, map_location="cpu")
        if tuple(cached.shape) == expected_shape:
            print(f"Loaded weak-moment cache: {path}", flush=True)
            return cached
    output = torch.empty(expected_shape)
    for trajectory_index, trajectory in enumerate(trajectories):
        for time_index in range(intervals + 1):
            snapshot = load_snapshot(trajectory, time_index, start_frame, config)
            for species, (velocity, mass) in enumerate(zip(snapshot["velocities"], config.masses_mp)):
                output[trajectory_index, time_index, species] = mean_test_functions(
                    velocity, mass, snapshot["mixture_velocity"], chunk_size
                )
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(output, temporary)
    temporary.replace(path)
    return output


def loss_scales(md_moments: torch.Tensor) -> torch.Tensor:
    """Purpose: Estimate stable per-species/test residual scales. Input: cached MD moments. Output: positive (species,test) scales."""

    increments = md_moments[:, 1:] - md_moments[:, :-1]
    scales = torch.sqrt(torch.mean(increments.square(), dim=(0, 1)))
    for species in range(scales.shape[0]):
        floor = max(float(scales[species].max()) * 1.0e-2, 1.0e-10)
        scales[species].clamp_(min=floor)
    return scales


def sample_same_species(n_particles: int, n_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Purpose: Draw distinct within-species particle pairs. Inputs: population and sample sizes. Output: two CPU index tensors."""

    first = torch.randint(n_particles, (n_samples,))
    second = torch.randint(n_particles - 1, (n_samples,))
    second += (second >= first).to(second.dtype)
    return first, second


def sample_training_pairs(
    snapshot: dict[str, object], pairs: Sequence[tuple[int, int]], n_diag: int, n_cross: int
) -> dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]:
    """Purpose: Sample velocities for every kernel block. Inputs: snapshot, pairs and sample sizes. Output: device-resident paired tensors."""

    velocities = snapshot["velocities"]
    output = {}
    for left, right in pairs:
        if left == right:
            first, second = sample_same_species(velocities[left].shape[0], n_diag)
        else:
            first = torch.randint(velocities[left].shape[0], (n_cross,))
            second = torch.randint(velocities[right].shape[0], (n_cross,))
        output[(left, right)] = (velocities[left][first].to(DEVICE), velocities[right][second].to(DEVICE))
    return output


def weak_collision_moments(
    velocity_self: torch.Tensor,
    velocity_other: torch.Tensor,
    kernel_function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    mass_self: float,
    mass_other: float,
    mixture_velocity: torch.Tensor,
) -> torch.Tensor:
    """Purpose: Evaluate weak drift-diffusion moments. Inputs: paired velocities, row kernel, two masses and mixture velocity. Output: 21 collision moments."""

    x_self = velocity_self.detach().clone().requires_grad_(True)
    x_other = velocity_other.detach().clone().requires_grad_(True)
    omega = kernel_function(x_self, x_other)
    divergence = torch.zeros(x_self.shape[0], 3, device=DEVICE)
    for row in range(3):
        for column in range(3):
            gradient_self = torch.autograd.grad(
                omega[:, row, column], x_self, torch.ones_like(omega[:, row, column]), create_graph=True
            )[0]
            gradient_other = torch.autograd.grad(
                omega[:, row, column], x_other, torch.ones_like(omega[:, row, column]), create_graph=True
            )[0]
            divergence[:, row] += gradient_other[:, column] / mass_other
            divergence[:, row] -= gradient_self[:, column] / mass_self
    probes = test_functions(x_self, mass_self, mixture_velocity)
    drift = torch.zeros(x_self.shape[0], N_TEST, device=DEVICE)
    diffusion = torch.zeros_like(drift)
    for test_index in range(N_TEST):
        gradient_probe = torch.autograd.grad(
            probes[:, test_index], x_self, torch.ones_like(probes[:, test_index]), create_graph=True
        )[0]
        drift[:, test_index] = (divergence * gradient_probe).sum(dim=1)
        for row in range(3):
            hessian_row = torch.autograd.grad(
                gradient_probe[:, row], x_self, torch.ones_like(gradient_probe[:, row]), create_graph=True
            )[0]
            diffusion[:, test_index] += (omega[:, row, :] * hessian_row).sum(dim=1) / mass_self
    return drift.mean(dim=0) - diffusion.mean(dim=0)


def affected_species(pair: tuple[int, int]) -> tuple[int, ...]:
    """Purpose: List residual rows affected by one block. Input: species pair. Output: one or two species indices."""

    return (pair[0],) if pair[0] == pair[1] else pair


def block_contribution(
    species: int,
    pair: tuple[int, int],
    samples: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]],
    block: KernelBlock,
    mixture_velocity: torch.Tensor,
    config: CaseConfig,
) -> torch.Tensor:
    """Purpose: Compute one block contribution to one species residual. Inputs: row species, pair samples, block, center and case. Output: density-weighted weak moments."""

    left, right = pair
    values_left, values_right = samples[pair]
    if species == left:
        self_values, other_values, other_species = values_left, values_right, right
    elif species == right and left != right:
        self_values, other_values, other_species = values_right, values_left, left
    else:
        raise ValueError(f"Species {species} is not affected by {pair}")
    moments = weak_collision_moments(
        self_values,
        other_values,
        lambda first, second: block.row_kernel(first, second, species, mixture_velocity),
        config.masses_mp[species],
        config.masses_mp[other_species],
        mixture_velocity,
    )
    density_ratio = config.densities_m3[other_species] / REFERENCE_DENSITY_M3
    return density_ratio * moments


def detached_block_contribution_chunked(
    species: int,
    pair: tuple[int, int],
    samples: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]],
    block: KernelBlock,
    mixture_velocity: torch.Tensor,
    config: CaseConfig,
    chunk_size: int,
) -> torch.Tensor:
    """Purpose: Evaluate an exact full-sample block mean while releasing each chunk graph. Inputs: block data and pair chunk size. Output: detached collision moments."""

    left_values, right_values = samples[pair]
    sample_count = left_values.shape[0]
    result = torch.zeros(N_TEST, device=DEVICE)
    for start in range(0, sample_count, chunk_size):
        stop = min(start + chunk_size, sample_count)
        chunk_samples = {pair: (left_values[start:stop], right_values[start:stop])}
        try:
            chunk = block_contribution(
                species, pair, chunk_samples, block, mixture_velocity, config
            )
        except torch.OutOfMemoryError as error:
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
            raise RuntimeError(
                "GPU memory exhausted while evaluating a pair chunk; lower PAIR_CHUNK_SIZE."
            ) from error
        result += chunk.detach() * ((stop - start) / sample_count)
        del chunk, chunk_samples
    return result


def backward_block_contribution_chunked(
    species: int,
    pair: tuple[int, int],
    samples: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]],
    block: KernelBlock,
    mixture_velocity: torch.Tensor,
    config: CaseConfig,
    chunk_size: int,
    output_gradient: torch.Tensor,
) -> None:
    """Purpose: Backpropagate the exact gradient of a full-sample block mean in chunks. Inputs: block data, chunk size and d(loss)/d(moment). Output: accumulated parameter gradients."""

    left_values, right_values = samples[pair]
    sample_count = left_values.shape[0]
    for start in range(0, sample_count, chunk_size):
        stop = min(start + chunk_size, sample_count)
        chunk_samples = {pair: (left_values[start:stop], right_values[start:stop])}
        try:
            chunk = block_contribution(
                species, pair, chunk_samples, block, mixture_velocity, config
            )
            chunk.backward(output_gradient * ((stop - start) / sample_count))
        except torch.OutOfMemoryError as error:
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
            raise RuntimeError(
                "GPU memory exhausted during exact pair-chunk backpropagation; "
                "lower PAIR_CHUNK_SIZE."
            ) from error
        del chunk, chunk_samples


def normalized_residual(residual: torch.Tensor, scale: torch.Tensor, dt_fs: float) -> torch.Tensor:
    """Purpose: Normalize a derivative residual. Inputs: residual, MD increment scale and frame time. Output: dimensionless residual."""

    return residual * dt_fs / scale.to(DEVICE)


def latest_checkpoint(net_dir: Path, model_kind: str, prefixes: Sequence[str]) -> int:
    """Purpose: Find the latest checkpoint shared by every species block. Inputs: directory, model kind and prefixes. Output: complete step or zero."""

    step_sets = []
    for prefix in prefixes:
        steps = {
            int(path.stem.rsplit("_", 1)[1])
            for path in net_dir.glob(f"{prefix}_{model_kind}_*.pt")
        }
        step_sets.append(steps)
    state_steps = {
        int(path.stem.rsplit("_", 1)[1])
        for path in net_dir.glob("training_state_*.pt")
    }
    step_sets.append(state_steps)
    complete = set.intersection(*step_sets) if step_sets else set()
    return max(complete, default=0)


def save_checkpoint(
    kernels: nn.ModuleDict,
    optimizer: optim.Optimizer,
    scheduler: StepLR,
    net_dir: Path,
    model_kind: str,
    step: int,
    training_signature: dict[str, object],
) -> None:
    """Purpose: Save every block and optimizer state. Inputs: models, optimizer, scheduler, directory, kind and step. Output: checkpoint files."""

    for prefix, block in kernels.items():
        torch.save(block.state_dict(), net_dir / f"{prefix}_{model_kind}_{step}.pt")
    torch.save(
        {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "training_signature": training_signature,
        },
        net_dir / f"training_state_{step}.pt",
    )


def load_checkpoint(kernels: nn.ModuleDict, net_dir: Path, model_kind: str, step: int) -> None:
    """Purpose: Restore every kernel block. Inputs: models, directory, model kind and step. Output: updated model parameters."""

    for prefix, block in kernels.items():
        path = net_dir / f"{prefix}_{model_kind}_{step}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Incomplete checkpoint: {path}")
        block.load_state_dict(torch.load(path, map_location=DEVICE))


def build_argument_parser() -> argparse.ArgumentParser:
    """Purpose: Define public training arguments. Input: none. Output: configured argument parser."""

    parser = argparse.ArgumentParser(description="Train a multi-species DDCO kernel from H5MD velocities")
    parser.add_argument("steps", type=int, help="Number of additional optimization steps")
    parser.add_argument(
        "--trajectory",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Use only this trajectory (repeatable). NAME may be its relative path, "
            "filename, stem, or a unique parent-directory name."
        ),
    )
    parser.add_argument(
        "--trajectory-index",
        action="append",
        default=[],
        type=int,
        metavar="N",
        help="Use only this trajectory's 1-based position in the naturally sorted file list (repeatable).",
    )
    return parser


def run_training(config: CaseConfig, model_kind: str, output_directory: Path) -> None:
    """Purpose: Execute weak-form training. Inputs: case, model kind and output directory. Output: checkpoints and loss histories."""

    arguments = build_argument_parser().parse_args()
    if arguments.steps <= 0:
        raise ValueError("steps must be positive")
    allow_cpu = os.environ.get("ALLOW_CPU", "0").lower() in {"1", "true", "yes"}
    if DEVICE.type != "cuda" and not allow_cpu:
        raise RuntimeError("CUDA is required; set ALLOW_CPU=1 only for small smoke tests")

    rank = int(os.environ.get("NUM_SEP", "4"))
    if rank != 4:
        raise ValueError("This public configuration requires NUM_SEP=4")
    width = int(os.environ.get("NETWORK_WIDTH", "10"))
    start_frame = int(os.environ.get("T_START", "2"))
    intervals = int(os.environ.get("T_INTERVALS", "98"))
    n_diag = int(os.environ.get("NTRAIN_DIAG", "100000"))
    n_cross = int(os.environ.get("NTRAIN_CROSS", "100000"))
    reuse = int(os.environ.get("SNAPSHOT_REUSE", "10"))
    save_every = int(os.environ.get("SAVE_EVERY", "5000"))
    print_every = int(os.environ.get("PRINT_EVERY", "10"))
    chunk_size = int(os.environ.get("PSI_CHUNK", "200000"))
    pair_chunk_size = int(os.environ.get("PAIR_CHUNK_SIZE", "25000"))
    if min(
        intervals,
        n_diag,
        n_cross,
        reuse,
        save_every,
        print_every,
        chunk_size,
        pair_chunk_size,
    ) <= 0:
        raise ValueError("All integer training controls must be positive")

    selected_names = list(arguments.trajectory)
    selected_names.extend(
        value.strip()
        for value in os.environ.get("TRAIN_TRAJECTORIES", "").split(",")
        if value.strip()
    )
    selected_indices = list(arguments.trajectory_index)
    try:
        selected_indices.extend(
            int(value.strip())
            for value in os.environ.get("TRAIN_TRAJECTORY_INDICES", "").split(",")
            if value.strip()
        )
    except ValueError as error:
        raise ValueError("TRAIN_TRAJECTORY_INDICES must be a comma-separated list of integers") from error

    output_directory = output_directory.resolve()
    net_dir, loss_dir = output_directory / "net", output_directory / "loss"
    net_dir.mkdir(exist_ok=True)
    loss_dir.mkdir(exist_ok=True)
    trajectories = collect_trajectories(config, selected_names, selected_indices)
    dt_fs = frame_time_step(trajectories[0], start_frame)
    for trajectory in trajectories[1:]:
        candidate_dt = frame_time_step(trajectory, start_frame)
        if not np.isclose(candidate_dt, dt_fs, rtol=1.0e-12, atol=1.0e-12):
            raise ValueError(
                f"Selected trajectories have inconsistent frame intervals: "
                f"{trajectories[0]} gives {dt_fs:g} fs but {trajectory} gives {candidate_dt:g} fs"
            )
    md_moments = precompute_md_moments(trajectories, config, start_frame, intervals, chunk_size)
    training_signature: dict[str, object] = {
        "weak_moment_cache": cache_path(trajectories, config, start_frame, intervals).name,
        "trajectories": [str(path.resolve()) for path in trajectories],
        "start_frame": start_frame,
        "intervals": intervals,
    }
    scales = loss_scales(md_moments)
    pairs = pair_keys(len(config.species_names))
    train_seed = int(os.environ.get("TRAIN_SEED", "20260902"))
    torch.manual_seed(train_seed)
    kernels = build_kernels(config, model_kind, rank, width)
    optimizer = optim.Adam(kernels.parameters(), lr=5.0e-4)
    scheduler = StepLR(optimizer, step_size=500, gamma=0.95 if len(config.species_names) == 3 else 0.98)
    old_step = latest_checkpoint(net_dir, model_kind, tuple(kernels.keys()))
    if old_step:
        load_checkpoint(kernels, net_dir, model_kind, old_step)
        state_path = net_dir / f"training_state_{old_step}.pt"
        state = torch.load(state_path, map_location=DEVICE)
        saved_signature = state.get("training_signature")
        allow_changed_data = os.environ.get("ALLOW_RESUME_DATA_CHANGE", "0").lower() in {
            "1",
            "true",
            "yes",
        }
        if saved_signature != training_signature and not allow_changed_data:
            raise ValueError(
                "The selected trajectories/frame range differ from this checkpoint. "
                "Use a clean output directory, or set ALLOW_RESUME_DATA_CHANGE=1 for intentional fine-tuning."
            )
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    print(f"Case={config.key} model={model_kind} device={DEVICE} rank={rank}", flush=True)
    print(f"Density(m^-3)={config.densities_m3} T={REFERENCE_TEMPERATURE_EV} eV", flush=True)
    print(f"Velocity unit={VELOCITY_UNIT_M_S:.0e} m/s raw multiplier={RAW_TO_TRAINING_VELOCITY:g}", flush=True)
    print(f"Trajectories={len(trajectories)} frame dt={dt_fs:g} fs", flush=True)
    for index, trajectory in enumerate(trajectories, start=1):
        print(f"  selected[{index}]={trajectory}", flush=True)
    print(f"Pair graph chunk={pair_chunk_size} samples", flush=True)

    sampling_seed = train_seed + old_step
    torch.manual_seed(sampling_seed)
    generator = torch.Generator().manual_seed(sampling_seed)
    draws = (arguments.steps + reuse - 1) // reuse
    trajectory_draws = torch.randint(len(trajectories), (draws,), generator=generator)
    time_draws = torch.randint(intervals, (draws,), generator=generator)
    column_names = (
        ["step", "trajectory", "time_index"]
        + [f"residual_{name}" for name in config.species_names]
        + [f"loss_{pair_prefix(pair)}" for pair in pairs]
        + ["raw_total", "scaled_total", "scaled_md", "learning_rate"]
    )
    records = np.empty((arguments.steps, len(column_names)), dtype=np.float64)
    snapshot = None
    snapshot_key = None
    started = time.time()

    for local_step in range(arguments.steps):
        draw = local_step // reuse
        trajectory_index = int(trajectory_draws[draw])
        time_index = int(time_draws[draw])
        key = (trajectory_index, time_index)
        if key != snapshot_key:
            snapshot = load_snapshot(trajectories[trajectory_index], time_index, start_frame, config)
            snapshot_key = key
        samples = sample_training_pairs(snapshot, pairs, n_diag, n_cross)
        mixture_velocity = snapshot["mixture_velocity"].to(DEVICE)
        md_increment = (md_moments[trajectory_index, time_index + 1] - md_moments[trajectory_index, time_index]).to(DEVICE)
        optimizer.zero_grad(set_to_none=True)

        kernels.requires_grad_(False)
        cached: dict[tuple[int, tuple[int, int]], torch.Tensor] = {}
        for pair in pairs:
            block = kernels[pair_prefix(pair)]
            for species in affected_species(pair):
                cached[(species, pair)] = detached_block_contribution_chunked(
                    species,
                    pair,
                    samples,
                    block,
                    mixture_velocity,
                    config,
                    pair_chunk_size,
                )
        base_residuals = []
        for species in range(len(config.species_names)):
            residual = md_increment[species] / dt_fs
            for pair in pairs:
                if species in affected_species(pair):
                    residual = residual + cached[(species, pair)]
            base_residuals.append(residual.detach())

        block_losses = {}
        for pair in pairs:
            block = kernels[pair_prefix(pair)]
            block.requires_grad_(True)
            pair_loss = torch.zeros((), device=DEVICE)
            for species in affected_species(pair):
                train_value = cached[(species, pair)].detach().clone().requires_grad_(True)
                residual = base_residuals[species] - cached[(species, pair)] + train_value
                scaled = normalized_residual(residual, scales[species], dt_fs)
                species_loss = scaled.square().sum()
                if not torch.isfinite(species_loss):
                    raise FloatingPointError(
                        f"Non-finite loss for {pair_prefix(pair)} species {config.species_names[species]}"
                    )
                output_gradient = torch.autograd.grad(species_loss, train_value)[0].detach()
                backward_block_contribution_chunked(
                    species,
                    pair,
                    samples,
                    block,
                    mixture_velocity,
                    config,
                    pair_chunk_size,
                    output_gradient,
                )
                pair_loss = pair_loss + species_loss.detach()
            if not torch.isfinite(pair_loss):
                raise FloatingPointError(f"Non-finite loss for {pair_prefix(pair)}")
            block_losses[pair] = float(torch.sqrt(pair_loss.detach()))
            block.requires_grad_(False)
        kernels.requires_grad_(True)
        for parameter_name, parameter in kernels.named_parameters():
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
                raise FloatingPointError(f"Non-finite gradient in {parameter_name}")
        optimizer.step()
        for parameter_name, parameter in kernels.named_parameters():
            if not bool(torch.isfinite(parameter).all()):
                raise FloatingPointError(f"Non-finite parameter after optimizer step: {parameter_name}")
        scheduler.step()

        residual_norms = [float(torch.linalg.vector_norm(value)) for value in base_residuals]
        raw_total = float(torch.sqrt(sum(value.square().sum() for value in base_residuals)))
        scaled_values = [normalized_residual(base_residuals[s], scales[s], dt_fs) for s in range(len(base_residuals))]
        scaled_total = float(torch.sqrt(sum(value.square().sum() for value in scaled_values)))
        scaled_md = float(torch.sqrt(sum(normalized_residual(md_increment[s] / dt_fs, scales[s], dt_fs).square().sum() for s in range(len(base_residuals)))))
        global_step = old_step + local_step + 1
        row = [global_step, trajectory_index, time_index]
        row.extend(residual_norms)
        row.extend(block_losses[pair] for pair in pairs)
        row.extend([raw_total, scaled_total, scaled_md, optimizer.param_groups[0]["lr"]])
        records[local_step] = row

        if local_step == 0 or global_step % print_every == 0 or local_step + 1 == arguments.steps:
            print(" ".join(f"{name}={value:.6g}" for name, value in zip(column_names, row)), flush=True)
        if global_step % save_every == 0:
            np.savetxt(loss_dir / f"loss_{global_step}.txt", records[: local_step + 1], header=" ".join(column_names))
            save_checkpoint(
                kernels,
                optimizer,
                scheduler,
                net_dir,
                model_kind,
                global_step,
                training_signature,
            )

    final_step = old_step + arguments.steps
    if final_step % save_every:
        np.savetxt(loss_dir / f"loss_{final_step}.txt", records, header=" ".join(column_names))
        save_checkpoint(
            kernels,
            optimizer,
            scheduler,
            net_dir,
            model_kind,
            final_step,
            training_signature,
        )
    print(f"Training time: {time.time() - started:.3f} s", flush=True)
    if DEVICE.type == "cuda":
        print(f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated(DEVICE) / 1024**3:.3f} GiB", flush=True)
