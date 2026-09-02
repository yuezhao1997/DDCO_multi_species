# DDCO simulations

See the [top-level README](../README.md) for the tested software stack, HPC
requirements, checkpoint preparation, and complete commands from MD generation
through simulation.

The six case directories match the six directories in `training`. All velocities are nondimensionalized by `1e4 m/s`, densities by `1e24 m^-3`, and masses by one proton mass. Therefore the two-species mass ratios are `(1, 3)` and the three-species ratios are `(1, 2, 3)`.

Run one case from its directory, for example:

```bash
python simulation.py --train-step 100000 --steps 500 --dt-fs 10 --save-every 5
```

Omit `--train-step` to select the latest checkpoint that exists for every species pair. By default every MD trajectory found in `MD_to_pdf/velocity_pdf_gridmid_npy/<case>` is evolved. Use `--trajectory-index 1` or `--trajectory <relative-name>` to select one.

`model1` evaluates the separated `g^2 P` kernel by FFT convolution. `model2` implements formula (2.14) as a finite collection of FFT convolutions. Terms containing `u_i u_j/|u|^2` and `u_i u_j u_k u_l/|u|^4` are explicitly set to zero at `u=0`.

Each trajectory output contains:

- `pdf_a`, `pdf_b`, and optionally `pdf_c`: one three-dimensional PDF per saved time;
- `moments.npz`: normalization, xyz mean velocity, directional and scalar temperature, and entropy;
- `velocity_bin_centers.npy`, `index.jsonl`, and `metadata.json`.

Mean velocity is saved both in simulation units, m/s, and km/s. Temperature is saved in eV. The default output PDF dtype is `float32`; use `--output-dtype float64` when needed.

The default step is 10 fs. The MD files save every 100 fs, so ten DDCO steps
equal one saved MD interval. `moments.npz` also records minimum PDF,
negative mass, and absolute mass in the outer four grid cells. These diagnose
explicit-Euler instability and periodic FFT boundary contamination. NaN/Inf in
the initial PDF, flux, or updated PDF stops the run immediately.

Model2 defaults to a low-memory tensor-FFT path. On a large-memory GPU,
`--cache-general-basis` can trade several GiB of memory for speed. If memory is
tight, leave it off and lower `NETWORK_CHUNK`. Process one trajectory per Slurm
job with `--trajectory-index` when necessary. `--positivity clip` is available,
but clipping and renormalizing changes momentum and energy and should not be
used to conceal an unstable time step.

The supplied Slurm scripts require `TRAIN_STEP`, for example:

```bash
TRAIN_STEP=100000 sbatch simulation.slurm
```
