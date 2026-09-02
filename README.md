# Multi-species MD, DDCO, and Landau workflow

This repository contains molecular-dynamics (MD) data generation, data-driven
collision-operator (DDCO) training, and homogeneous velocity-space simulation
code for two- and three-species Coulomb systems. The supplied cases use a base
number density of `1e24 m^-3`, a target global kinetic temperature of `0.2 eV`,
and the velocity unit `1e4 m/s`.

> **HPC research code**
>
> This is large-scale research software, not a desktop application. The
> production cases contain millions of MD particles, training uses higher-order
> PyTorch automatic differentiation, and the `200^3` velocity-space simulations
> require a high-memory GPU. A Slurm cluster with MPI-enabled LAMMPS and an
> NVIDIA GPU is strongly recommended. CPU execution is intended only for small
> smoke tests.

## Contents

- [Cases and models](#cases-and-models)
- [Reference production environment](#reference-production-environment)
- [Python environment](#python-environment)
- [Repository layout](#repository-layout)
- [End-to-end workflow](#end-to-end-workflow)
- [Main outputs](#main-outputs)
- [Numerical conventions](#numerical-conventions)

## Cases and models

| Case | Species masses | Species number densities (`m^-3`) |
| --- | --- | --- |
| `2sp_1_3` | `(1, 3) m_p` | `(1, 3) x 1e24` |
| `2sp_3_1` | `(1, 3) m_p` | `(3, 1) x 1e24` |
| `3sp` | `(1, 2, 3) m_p` | `(1, 1, 1) x 1e24` |

Two learned DDCO kernels are available:

- `model1`: the simple transverse kernel `g1^2 P`;
- `model2`: the general two-eigenvalue kernel
  `g1^2 |P r|^2 P + (g2^2-g1^2) (P r)(P r)^T`.

A classical Landau solver is also provided for every physical case.

## Reference production environment

The following stack was used for the original HPC training and simulation
runs. Exact reproduction is easiest with these versions. Newer compatible
versions may work but have not been systematically tested.

| Component | Reference version |
| --- | --- |
| Operating system | Linux x86_64; repository validation on Ubuntu 22.04.5 LTS |
| Python | 3.9.19 |
| PyTorch | 2.3.1 |
| PyTorch CUDA build | CUDA 11.8 |
| cuDNN | 8.7.0 |
| GPU | NVIDIA A100-SXM4, 80 GB |
| NumPy | 1.26.4 |
| h5py | 3.11.0 |
| Jupyter Notebook | 7.0.8 |
| JupyterLab | 4.0.11 |
| IPython / ipykernel | 8.25.0 / 6.28.0 |
| jupyter_core | 5.7.2 |
| LAMMPS | 17Apr2024, `lmp_g++_openmpi` build |
| MPI used with LAMMPS | OpenMPI 4.0.6 |

The recorded A100 runs used a PyTorch installation built against CUDA 11.8.
The NVIDIA driver on another cluster must support that CUDA runtime, but the
system-wide CUDA toolkit does not have to be exactly the same version.

### LAMMPS requirements

LAMMPS must be built with:

- MPI support for the production MD jobs;
- the `H5MD` package and HDF5 library for `dump ... h5md`;
- the `KSPACE` package for `kspace_style pppm` and long-range Coulomb forces.

The supplied inputs do not require GPU-enabled LAMMPS. The reference binary was
a CPU/OpenMPI build run with 128 MPI tasks. Verify a candidate binary before a
long production job:

```bash
export LAMMPS_EXEC=/path/to/lmp_mpi
"$LAMMPS_EXEC" -h
```

The help output should list the H5MD and KSPACE packages. Module names are
cluster-specific, so all `YOUR_*` values in the MD Slurm templates must be
replaced before submission.

## Python environment

One way to reproduce the reference environment is:

```bash
conda create --name ddco python=3.9.19 --yes
conda activate ddco

python -m pip install \
    numpy==1.26.4 \
    h5py==3.11.0 \
    notebook==7.0.8 \
    jupyterlab==4.0.11 \
    ipykernel==6.28.0

python -m pip install \
    torch==2.3.1 \
    --index-url https://download.pytorch.org/whl/cu118
```

On a compute node, verify the installation with:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))"
```

The reference output contains PyTorch `2.3.1`, CUDA `11.8`, and
`NVIDIA A100-SXM4-80GB`. A CPU-only installation can run preprocessing and
small tests, but not the supplied production training jobs.

## Repository layout

```text
MD_initialization/   Equilibrate positions and construct validated velocities
MD_simulation/       Run NVE production MD and write H5MD trajectories
MD_to_pdf/           Convert particle velocities to velocity-space PDFs
training/            Train model1 and model2 DDCO kernels
simulation_DDCO/     Evolve PDFs with trained DDCO kernels
simulation_Landau/   Evolve PDFs with the classical Landau operator
```

Large generated files are intentionally not included. A four-million-particle
H5MD trajectory can occupy tens of GB, and a complete `NV=200` PDF trajectory
can occupy several GB. Store production data on a scratch filesystem rather
than in the Git repository.

## End-to-end workflow

The commands below use `2sp_1_3` and `model1`. Change the variables to run a
different supplied case or model.

### 1. Clone the repository and select a case

```bash
git clone <repository-url> ddco-multispecies
cd ddco-multispecies

export CASE=2sp_1_3
export MODEL=model1
```

Valid cases are `2sp_1_3`, `2sp_3_1`, and `3sp`. Valid learned models are
`model1` and `model2`.

### 2. Configure the MD Slurm templates

Edit these two files for the selected case:

```text
MD_initialization/${CASE}/initial.slurm
MD_simulation/${CASE}/run.slurm
```

Replace `YOUR_ALLOCATION`, `YOUR_PARTITION`, `YOUR_MPI_MODULE`, and
`YOUR_LAMMPS_DEPENDENCIES`. Set `LAMMPS_EXEC` to the MPI-enabled LAMMPS binary,
either in the scripts or at submission time.

### 3. Equilibrate particle positions

```bash
cd "MD_initialization/${CASE}"
sbatch --export=ALL,LAMMPS_EXEC=/path/to/lmp_mpi initial.slurm
cd ../..
```

Wait for the job to finish successfully. It should create `final.data` in the
case directory.

### 4. Generate a non-equilibrium velocity distribution

Open the case notebook and edit `DISTRIBUTIONS`, `MEAN_MOMENTA`,
`THERMAL_WEIGHTS`, and `SEEDS` if needed:

```bash
conda activate ddco
jupyter notebook "MD_initialization/${CASE}/generate_initial_data.ipynb"
```

Run all cells. The notebook writes:

```text
MD_initialization/${CASE}/initial.data
MD_initialization/${CASE}/initial_generation_summary.json
```

The output is finalized only after checking particle counts, masses, densities,
finite velocities, zero total momentum, and the `0.2 eV` global kinetic-
temperature budget.

### 5. Run one production MD trajectory

Keep each initial condition in its own trajectory directory:

```bash
export TRAJECTORY=run_01
mkdir -p "MD_simulation/${CASE}/${TRAJECTORY}"

cp "MD_initialization/${CASE}/initial.data" \
   "MD_simulation/${CASE}/${TRAJECTORY}/initial.data"
cp "MD_simulation/${CASE}/lmp.in" \
   "MD_simulation/${CASE}/${TRAJECTORY}/lmp.in"
cp "MD_simulation/${CASE}/run.slurm" \
   "MD_simulation/${CASE}/${TRAJECTORY}/run.slurm"

cd "MD_simulation/${CASE}/${TRAJECTORY}"
sbatch --export=ALL,LAMMPS_EXEC=/path/to/lmp_mpi run.slurm
cd ../../..
```

The MD step is `0.2 fs`, and an H5MD frame is written every 500 steps. Adjacent
saved frames are therefore separated by `100 fs`. A successful job creates
`all.h5md` and `final.data` in the trajectory directory. Repeat Steps 4-5 with
new seeds and directory names to build a trajectory ensemble.

### 6. Convert H5MD velocities to PDFs

From the repository root:

```bash
conda activate ddco

python MD_to_pdf/md_to_pdf.py \
    "MD_simulation/${CASE}" \
    --input-root MD_simulation \
    --output-root MD_to_pdf/velocity_pdf_gridmid_npy \
    --nv 200 \
    --vmax 8 \
    --start-frame 0 \
    --frame-stride 1
```

LAMMPS real-unit velocities are multiplied by 10 to convert `angstrom/fs`
(`1e5 m/s`) to the numerical unit `1e4 m/s`. The default
`--outside-policy error` prevents silent clipping outside `[-8,8]^3`.

Inspect the naturally sorted H5MD input order with:

```bash
python MD_to_pdf/md_to_pdf.py \
    "MD_simulation/${CASE}" \
    --input-root MD_simulation \
    --list-files
```

### 7. Train a DDCO model

Production training requires one CUDA GPU. The reference jobs used one
A100-SXM4-80GB and 128 GB of host memory.

```bash
conda activate ddco
cd "training/${CASE}_${MODEL}"

EPOCH=120000 \
PAIR_CHUNK_SIZE=25000 \
sbatch train.slurm

cd ../..
```

By default, every H5MD trajectory below `MD_simulation/${CASE}` is used. Select
a subset with unique trajectory-directory names:

```bash
cd "training/${CASE}_${MODEL}"

EPOCH=120000 \
PAIR_CHUNK_SIZE=25000 \
TRAIN_TRAJECTORIES=run_01,run_07 \
sbatch train.slurm

cd ../..
```

The equivalent command in an interactive GPU allocation is:

```bash
cd "training/${CASE}_${MODEL}"
python train.py 120000 \
    --trajectory run_01 \
    --trajectory run_07
cd ../..
```

Set `DATA_ROOT=/external/path` when H5MD data are stored outside the cloned
repository. Lower `PAIR_CHUNK_SIZE` if exact chunked backpropagation exceeds
available GPU memory. See [training/README.md](training/README.md) for details.

### 8. Run a DDCO simulation

Choose a checkpoint step that exists for every species block:

```bash
export TRAIN_STEP=120000

cd "simulation_DDCO/${CASE}_${MODEL}"

TRAIN_STEP="${TRAIN_STEP}" \
DT_FS=10 \
T_STEPS=500 \
SAVE_EVERY=5 \
sbatch simulation.slurm

cd ../..
```

Ten DDCO steps of `10 fs` correspond to one MD frame interval of `100 fs`.
By default all converted trajectories are simulated. To process one trajectory
in an interactive GPU allocation:

```bash
cd "simulation_DDCO/${CASE}_${MODEL}"
python simulation.py \
    --train-step "${TRAIN_STEP}" \
    --dt-fs 10 \
    --steps 500 \
    --save-every 5 \
    --trajectory-index 1
cd ../..
```

Model2 uses its low-memory FFT path by default. Enable
`--cache-general-basis` only with sufficient GPU memory. See
[simulation_DDCO/README.md](simulation_DDCO/README.md) for output and stability
diagnostics.

### 9. Run the classical Landau reference simulation

```bash
conda activate ddco
cd "simulation_Landau/${CASE}"

PREFACTOR_MODE=suggested \
DT_FS=10 \
T_STEPS=500 \
SAVE_EVERY=5 \
sbatch simulation.slurm

cd ../..
```

The equivalent interactive command is:

```bash
cd "simulation_Landau/${CASE}"
python simulation.py \
    --prefactor-mode suggested \
    --dt-fs 10 \
    --steps 500 \
    --save-every 5 \
    --trajectory-index 1
cd ../..
```

The `physical` and `custom` prefactor modes are described in
[simulation_Landau/README.md](simulation_Landau/README.md).

## Main outputs

- Training checkpoints: `training/<case>_<model>/net/`
- Training loss histories: `training/<case>_<model>/loss/`
- Converted PDFs: `MD_to_pdf/velocity_pdf_gridmid_npy/<case>/`
- DDCO results: `simulation_DDCO/<case>_<model>/results/`
- Landau results: `simulation_Landau/<case>/results/`

Simulation results include saved PDFs, `moments.npz`, `index.jsonl`,
`metadata.json`, and the velocity grid. Diagnostics include normalization,
mean velocity, temperature, entropy, minimum PDF, negative mass, and velocity-
boundary mass. A run stops if an initial PDF, collision flux, or updated PDF
contains NaN or Inf.

## Numerical conventions

- Velocity unit: `1e4 m/s`
- Reference density: `1e24 m^-3`
- Reference temperature: `0.2 eV`
- Default velocity grid: `[-8,8]^3`, `NV=200`, `dv=0.08`
- MD saved-frame interval: `100 fs`
- DDCO/Landau default time step: `10 fs`
- Separation rank: four for all public DDCO models
- Stored PDF dtype: `float32` by default; internal calculations use `float64`

Before interpreting production results, perform time-step and grid-convergence
tests and inspect normalization, negative mass, and boundary mass. Positivity
clipping changes momentum and energy and should not be used to hide an unstable
time step.
