#!/usr/bin/env python3
"""Convert LAMMPS H5MD trajectories to species velocity PDFs and moments.

LAMMPS ``units real`` stores velocity in angstrom/fs, i.e. 1e5 m/s.  This
script converts it to numerical units of 1e4 m/s by multiplying raw velocities
by 10.  Its default grid is the grid-mid discretization with 200 cells on
[-8, 8] in each velocity direction.

For each trajectory the output contains one 3D PDF file per selected frame,
x/y/z marginal PDFs, particle moments, PDF-discretized moments, grid arrays,
and JSON metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np


PARTICLE_GROUP_CANDIDATES = ("particles/all", "particles/mobile")
INPUT_VELOCITY_UNIT_M_S = 1.0e5       # angstrom/fs in LAMMPS real units
VELOCITY_UNIT_M_S = 1.0e4             # requested output/grid velocity unit
RAW_TO_GRID_VELOCITY = INPUT_VELOCITY_UNIT_M_S / VELOCITY_UNIT_M_S
PROTON_MASS_KG = 1.67262192369e-27
EV_J = 1.602176634e-19
DEFAULT_NV = 200
DEFAULT_VMAX = 8.0


def natural_key(path: Path) -> list[object]:
    """Return a natural-sort key for paths containing integer identifiers."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.as_posix())
    ]


def parse_int_list(value: str) -> tuple[int, ...]:
    """Parse comma-separated positive integers."""
    result = tuple(int(x.strip()) for x in value.split(",") if x.strip())
    if not result or any(x <= 0 for x in result):
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers")
    return result


def parse_float_list(value: str) -> tuple[float, ...]:
    """Parse comma-separated positive floats."""
    result = tuple(float(x.strip()) for x in value.split(",") if x.strip())
    if not result or any(not np.isfinite(x) or x <= 0.0 for x in result):
        raise argparse.ArgumentTypeError("Expected comma-separated positive numbers")
    return result


def collect_files(inputs: Sequence[Path], pattern: str) -> list[Path]:
    """Collect unique H5MD files from files and recursively searched directories."""
    found: dict[Path, None] = {}
    for item in inputs:
        item = item.expanduser().resolve()
        if item.is_file():
            found[item] = None
        elif item.is_dir():
            for path in item.rglob(pattern):
                if path.is_file():
                    found[path.resolve()] = None
        else:
            raise FileNotFoundError(f"Input does not exist: {item}")
    files = sorted(found, key=natural_key)
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} were found")
    return files


def find_particle_group(h5: h5py.File) -> str:
    """Find the H5MD particle group containing the velocity trajectory."""
    for group in PARTICLE_GROUP_CANDIDATES:
        if f"{group}/velocity/value" in h5:
            return group
    raise KeyError("Could not find particles/all/velocity/value or particles/mobile/velocity/value")


def species_ranges(
    h5: h5py.File,
    group: str,
    n_particles: int,
    manual_counts: tuple[int, ...] | None,
) -> list[dict[str, int]]:
    """Return contiguous particle ranges for all species in species-label order."""
    if manual_counts is not None:
        if sum(manual_counts) != n_particles:
            raise ValueError(
                f"--species-counts sums to {sum(manual_counts)}, but H5MD has {n_particles} particles"
            )
        result = []
        start = 0
        for label, count in enumerate(manual_counts, start=1):
            result.append({"label": label, "start": start, "stop": start + count, "count": count})
            start += count
        return result

    path = f"{group}/species/value"
    if path not in h5:
        raise KeyError(f"Missing /{path}; provide --species-counts N1,N2[,N3]")
    dataset = h5[path]
    labels = np.asarray(dataset[:] if dataset.ndim == 1 else dataset[0], dtype=np.int32).reshape(-1)
    if labels.size != n_particles:
        raise ValueError(f"Species array has {labels.size} entries; expected {n_particles}")

    changes = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.concatenate(([0], changes))
    stops = np.concatenate((changes, [n_particles]))
    result = [
        {
            "label": int(labels[start]),
            "start": int(start),
            "stop": int(stop),
            "count": int(stop - start),
        }
        for start, stop in zip(starts, stops)
    ]
    species_labels = [item["label"] for item in result]
    if len(species_labels) != len(set(species_labels)):
        raise ValueError(
            "Particles of one species are not contiguous. The project LAMMPS files should use "
            "dump_modify sort id; otherwise provide a sorted trajectory."
        )
    return sorted(result, key=lambda item: item["label"])


def infer_masses_mp(n_species: int) -> tuple[float, ...]:
    """Infer the masses used by this project, in proton-mass units."""
    if n_species == 2:
        return (1.0, 3.0)
    if n_species == 3:
        return (1.0, 2.0, 3.0)
    raise ValueError(f"Cannot infer masses for {n_species} species; use --masses-mp")


def grid(nv: int, vmax: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct grid-mid centers, cell edges, and cell width."""
    if nv <= 0 or vmax <= 0.0:
        raise ValueError("--nv and --vmax must be positive")
    dv = 2.0 * vmax / nv
    edges = np.linspace(-vmax, vmax, nv + 1, dtype=np.float64)
    centers = np.linspace(-vmax + dv / 2.0, vmax - dv / 2.0, nv, dtype=np.float64)
    return centers, edges, dv


def direct_moments(values: np.ndarray, mass_mp: float) -> dict[str, np.ndarray | float]:
    """Compute velocity and thermal moments directly from the particles."""
    mean = values.mean(axis=0, dtype=np.float64)
    fluctuation = values - mean
    variance = np.mean(fluctuation * fluctuation, axis=0, dtype=np.float64)
    directional_temperature = (
        mass_mp * PROTON_MASS_KG * VELOCITY_UNIT_M_S**2 * variance / EV_J
    )
    return {
        "mean": mean,
        "bulk_speed": float(np.linalg.norm(mean)),
        "variance": variance,
        "temperature_directional_ev": directional_temperature,
        "temperature_ev": float(directional_temperature.mean()),
        "minimum": values.min(axis=0),
        "maximum": values.max(axis=0),
    }


def make_pdf(
    values: np.ndarray,
    centers: np.ndarray,
    nv: int,
    vmax: float,
    dv: float,
    out_dtype: np.dtype,
    outside_policy: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray | float | int]]:
    """Build one normalized 3D PDF, its x/y/z marginals, and grid moments."""
    indices = np.floor((values + vmax) / dv).astype(np.int64)
    outside = (indices < 0) | (indices >= nv)
    outside_components = int(np.count_nonzero(outside))
    outside_particles = int(np.count_nonzero(np.any(outside, axis=1)))
    if outside_particles and outside_policy == "error":
        raise ValueError(
            f"{outside_particles} particles are outside [-{vmax}, {vmax}]. "
            f"Observed minima={values.min(axis=0)}, maxima={values.max(axis=0)}. "
            "Increase --vmax or use --outside-policy clip."
        )
    np.clip(indices, 0, nv - 1, out=indices)
    flat = indices[:, 0] * nv * nv + indices[:, 1] * nv + indices[:, 2]
    counts = np.bincount(flat, minlength=nv**3).astype(np.float64, copy=False)
    pdf = counts.reshape(nv, nv, nv) / (values.shape[0] * dv**3)

    # True 1D density marginals: sum(pdf_axis) * dv = 1.
    marginals = np.stack(
        (
            pdf.sum(axis=(1, 2), dtype=np.float64) * dv**2,
            pdf.sum(axis=(0, 2), dtype=np.float64) * dv**2,
            pdf.sum(axis=(0, 1), dtype=np.float64) * dv**2,
        ),
        axis=0,
    )
    mean = np.sum(marginals * centers[None, :], axis=1) * dv
    second = np.sum(marginals * centers[None, :] ** 2, axis=1) * dv
    variance = np.maximum(second - mean**2, 0.0)
    diagnostics = {
        "mean": mean,
        "variance": variance,
        "integral": float(pdf.sum(dtype=np.float64) * dv**3),
        "outside_component_count": outside_components,
        "outside_particle_count": outside_particles,
    }
    return pdf.astype(out_dtype, copy=False), marginals.astype(out_dtype), diagnostics


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """Save an NPY array using an atomic rename."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array)
    os.replace(temporary, path)


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    """Save an uncompressed NPZ archive using an atomic rename."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)


def atomic_write(path: Path, text: str) -> None:
    """Save text using an atomic rename."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def frame_series(h5: h5py.File, path: str, n_frames: int) -> np.ndarray:
    """Read an H5MD step/time dataset and verify one value per frame."""
    if path not in h5:
        raise KeyError(f"Missing /{path}")
    values = np.asarray(h5[path]).reshape(-1)
    if values.size != n_frames:
        raise ValueError(f"/{path} has {values.size} values; expected {n_frames}")
    return values


def output_directory(source: Path, input_root: Path, output_root: Path) -> Path:
    """Preserve a source trajectory's relative location in the output tree."""
    try:
        relative = source.resolve().relative_to(input_root.resolve())
        return output_root / relative.parent / relative.stem
    except ValueError:
        return output_root / source.parent.name / source.stem


def process(source: Path, args: argparse.Namespace) -> None:
    """Convert one H5MD trajectory."""
    start_time = time.perf_counter()
    out_dir = output_directory(source, args.input_root, args.output_root)
    pdf_dir = out_dir / "pdf_3d"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    centers, edges, dv = grid(args.nv, args.vmax)
    out_dtype = np.dtype(args.dtype)

    with h5py.File(source, "r") as h5:
        group = find_particle_group(h5)
        velocity = h5[f"{group}/velocity/value"]
        if velocity.ndim != 3 or velocity.shape[2] != 3:
            raise ValueError(f"Expected velocity shape (time, particle, 3), got {velocity.shape}")
        n_frames, n_particles, _ = map(int, velocity.shape)
        steps_all = frame_series(h5, f"{group}/velocity/step", n_frames).astype(np.int64)
        times_fs_all = frame_series(h5, f"{group}/velocity/time", n_frames).astype(np.float64)
        ranges = species_ranges(h5, group, n_particles, args.species_counts)
        n_species = len(ranges)
        masses_mp = args.masses_mp or infer_masses_mp(n_species)
        if len(masses_mp) != n_species:
            raise ValueError(f"Received {len(masses_mp)} masses for {n_species} species")

        stop = n_frames if args.stop_frame is None else min(args.stop_frame, n_frames)
        if args.start_frame < 0 or args.start_frame >= stop:
            raise ValueError(f"Invalid frame range [{args.start_frame}, {stop})")
        frames = np.arange(args.start_frame, stop, args.frame_stride, dtype=np.int64)
        nt = len(frames)
        shape = (nt, n_species, 3)
        result: dict[str, np.ndarray] = {
            "frames": frames,
            "steps": steps_all[frames],
            "time_fs": times_fs_all[frames],
            "time_ps": times_fs_all[frames] * 1.0e-3,
            "species_labels": np.asarray([x["label"] for x in ranges], dtype=np.int32),
            "species_counts": np.asarray([x["count"] for x in ranges], dtype=np.int64),
            "masses_mp": np.asarray(masses_mp, dtype=np.float64),
            "mean_velocity": np.empty(shape),
            "mean_velocity_m_s": np.empty(shape),
            "mean_velocity_km_s": np.empty(shape),
            "bulk_speed": np.empty((nt, n_species)),
            "velocity_variance": np.empty(shape),
            "temperature_directional_ev": np.empty(shape),
            "temperature_ev": np.empty((nt, n_species)),
            "minimum_velocity": np.empty(shape),
            "maximum_velocity": np.empty(shape),
            "pdf_mean_velocity": np.empty(shape),
            "pdf_velocity_variance": np.empty(shape),
            "pdf_temperature_directional_ev": np.empty(shape),
            "pdf_temperature_ev": np.empty((nt, n_species)),
            "pdf_integral": np.empty((nt, n_species)),
            "outside_component_count": np.empty((nt, n_species), dtype=np.int64),
            "outside_particle_count": np.empty((nt, n_species), dtype=np.int64),
            "center_of_mass_velocity": np.empty((nt, 3)),
            "number_weighted_mean_temperature_ev": np.empty(nt),
            "mixture_temperature_ev": np.empty(nt),
            "total_kinetic_temperature_ev": np.empty(nt),
        }
        marginal = np.empty((nt, n_species, 3, args.nv), dtype=out_dtype)
        index_rows = []
        counts = result["species_counts"].astype(np.float64)
        masses = result["masses_mp"]
        total_particles = counts.sum()
        conversion_to_ev = PROTON_MASS_KG * VELOCITY_UNIT_M_S**2 / EV_J

        for ti, frame in enumerate(frames):
            frame_start = time.perf_counter()
            pdf_all = np.empty((n_species, args.nv, args.nv, args.nv), dtype=out_dtype)
            for si, (selection, mass_mp) in enumerate(zip(ranges, masses_mp)):
                raw = np.asarray(
                    velocity[int(frame), selection["start"] : selection["stop"], :],
                    dtype=np.float64,
                )
                values = raw * RAW_TO_GRID_VELOCITY
                moments = direct_moments(values, float(mass_mp))
                pdf, marginal_pdf, discrete = make_pdf(
                    values, centers, args.nv, args.vmax, dv, out_dtype, args.outside_policy
                )
                pdf_all[si] = pdf
                marginal[ti, si] = marginal_pdf
                result["mean_velocity"][ti, si] = moments["mean"]
                result["mean_velocity_m_s"][ti, si] = moments["mean"] * VELOCITY_UNIT_M_S
                result["mean_velocity_km_s"][ti, si] = moments["mean"] * VELOCITY_UNIT_M_S / 1e3
                result["bulk_speed"][ti, si] = moments["bulk_speed"]
                result["velocity_variance"][ti, si] = moments["variance"]
                result["temperature_directional_ev"][ti, si] = moments["temperature_directional_ev"]
                result["temperature_ev"][ti, si] = moments["temperature_ev"]
                result["minimum_velocity"][ti, si] = moments["minimum"]
                result["maximum_velocity"][ti, si] = moments["maximum"]
                result["pdf_mean_velocity"][ti, si] = discrete["mean"]
                result["pdf_velocity_variance"][ti, si] = discrete["variance"]
                pdf_t_dir = float(mass_mp) * conversion_to_ev * discrete["variance"]
                result["pdf_temperature_directional_ev"][ti, si] = pdf_t_dir
                result["pdf_temperature_ev"][ti, si] = np.mean(pdf_t_dir)
                result["pdf_integral"][ti, si] = discrete["integral"]
                result["outside_component_count"][ti, si] = discrete["outside_component_count"]
                result["outside_particle_count"][ti, si] = discrete["outside_particle_count"]

            means = result["mean_velocity"][ti]
            variances = result["velocity_variance"][ti]
            mass_weights = counts * masses
            com = np.sum(mass_weights[:, None] * means, axis=0) / mass_weights.sum()
            result["center_of_mass_velocity"][ti] = com
            result["number_weighted_mean_temperature_ev"][ti] = (
                np.sum(counts * result["temperature_ev"][ti]) / total_particles
            )
            relative_drift = means - com
            result["mixture_temperature_ev"][ti] = conversion_to_ev * np.sum(
                counts * masses * (variances.sum(axis=1) + (relative_drift**2).sum(axis=1))
            ) / (3.0 * total_particles)
            result["total_kinetic_temperature_ev"][ti] = conversion_to_ev * np.sum(
                counts * masses * (variances.sum(axis=1) + (means**2).sum(axis=1))
            ) / (3.0 * total_particles)

            step = int(steps_all[frame])
            pdf_path = pdf_dir / f"frame_{frame:04d}_step_{step:08d}.npy"
            skipped = pdf_path.exists() and not args.overwrite
            if not skipped:
                atomic_save_npy(pdf_path, pdf_all)
            elapsed = time.perf_counter() - frame_start
            row = {
                "frame": int(frame),
                "step": step,
                "time_fs": float(times_fs_all[frame]),
                "pdf_file": str(pdf_path.relative_to(out_dir)),
                "skipped_pdf_write": skipped,
                "pdf_integrals": result["pdf_integral"][ti].tolist(),
                "outside_particle_counts": result["outside_particle_count"][ti].tolist(),
            }
            index_rows.append(row)
            print(
                f"[{source.name}] frame={frame} step={step} "
                f"outside={row['outside_particle_counts']} elapsed={elapsed:.2f}s",
                flush=True,
            )

    atomic_save_npy(out_dir / "velocity_bin_centers.npy", centers)
    atomic_save_npy(out_dir / "velocity_bin_edges.npy", edges)
    atomic_save_npz(out_dir / "moments.npz", **result)
    atomic_save_npz(
        out_dir / "marginal_pdfs_xyz.npz",
        frames=result["frames"],
        steps=result["steps"],
        time_fs=result["time_fs"],
        species_labels=result["species_labels"],
        velocity_bin_centers=centers,
        pdf_x=marginal[:, :, 0],
        pdf_y=marginal[:, :, 1],
        pdf_z=marginal[:, :, 2],
    )
    atomic_write(out_dir / "index.jsonl", "".join(json.dumps(x) + "\n" for x in index_rows))
    metadata = {
        "source_h5md": str(source.resolve()),
        "particle_group": group,
        "input_velocity_unit": "angstrom/fs",
        "input_velocity_unit_m_s": INPUT_VELOCITY_UNIT_M_S,
        "velocity_unit_m_s": VELOCITY_UNIT_M_S,
        "raw_to_grid_velocity_multiplier": RAW_TO_GRID_VELOCITY,
        "grid": {
            "type": "grid-mid",
            "nv": args.nv,
            "edges": [-args.vmax, args.vmax],
            "center_range": [float(centers[0]), float(centers[-1])],
            "dv": dv,
            "velocity_unit": "1e4 m/s",
        },
        "species": [
            {
                "axis": axis,
                "label": item["label"],
                "particle_count": item["count"],
                "mass_mp": float(masses_mp[axis]),
            }
            for axis, item in enumerate(ranges)
        ],
        "temperature_definition": (
            "T_s,alpha = m_s <(v_alpha-u_s,alpha)^2>/e; "
            "T_s is the mean over x, y, z"
        ),
        "pdf_normalization": "sum(pdf_3d)*dv^3=1; sum(pdf_axis)*dv=1",
        "outside_policy": args.outside_policy,
        "pdf_dtype": args.dtype,
        "files": {
            "pdf_3d": "pdf_3d/frame_{frame:04d}_step_{step:08d}.npy",
            "marginal_pdfs": "marginal_pdfs_xyz.npz",
            "moments": "moments.npz",
            "frame_index": "index.jsonl",
        },
    }
    atomic_write(out_dir / "metadata.json", json.dumps(metadata, indent=2) + "\n")
    print(
        f"[done] {source} -> {out_dir} in {(time.perf_counter() - start_time) / 60:.2f} min",
        flush=True,
    )


def parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    here = Path(__file__).resolve().parent
    default_input = here.parent / "MD_simulation"
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("inputs", nargs="*", type=Path, help="H5MD files/directories")
    command.add_argument("--input-root", type=Path, default=default_input)
    command.add_argument("--pattern", default="*.h5md")
    command.add_argument("--output-root", type=Path, default=here / "velocity_pdf_gridmid_npy")
    command.add_argument("--nv", type=int, default=DEFAULT_NV)
    command.add_argument("--vmax", type=float, default=DEFAULT_VMAX)
    command.add_argument("--start-frame", type=int, default=0)
    command.add_argument("--stop-frame", type=int, default=None)
    command.add_argument("--frame-stride", type=int, default=1)
    command.add_argument("--species-counts", type=parse_int_list, default=None)
    command.add_argument("--masses-mp", type=parse_float_list, default=None)
    command.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    command.add_argument("--outside-policy", choices=("error", "clip"), default="error")
    command.add_argument("--file-index", type=int, default=None, help="Process one 1-based file index")
    command.add_argument("--list-files", action="store_true")
    command.add_argument("--overwrite", action="store_true")
    return command


def main() -> None:
    """Run conversion for all selected trajectories."""
    args = parser().parse_args()
    if args.frame_stride <= 0:
        raise ValueError("--frame-stride must be positive")
    args.input_root = args.input_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    files = collect_files(args.inputs or [args.input_root], args.pattern)
    if args.list_files:
        for index, path in enumerate(files, start=1):
            print(f"{index:4d}  {path}")
        return
    if args.file_index is not None:
        if args.file_index < 1 or args.file_index > len(files):
            raise ValueError(f"--file-index must lie in [1, {len(files)}]")
        files = [files[args.file_index - 1]]
    _, _, dv = grid(args.nv, args.vmax)
    args.output_root.mkdir(parents=True, exist_ok=True)
    print(f"Input trajectories: {len(files)}")
    print(f"Velocity unit: 1 numerical unit = {VELOCITY_UNIT_M_S:.0e} m/s")
    print(f"Raw H5MD velocity multiplier: {RAW_TO_GRID_VELOCITY:g}")
    print(f"Grid: [-{args.vmax:g}, {args.vmax:g}], NV={args.nv}, dv={dv:g}")
    print(f"Output root: {args.output_root}")
    for source in files:
        process(source, args)


if __name__ == "__main__":
    main()
