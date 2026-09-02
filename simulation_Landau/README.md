# Classical Landau simulations

See the [top-level README](../README.md) for the tested Python/CUDA environment,
HPC requirements, PDF-generation workflow, and complete execution commands.

The three directories correspond to the `2sp_1_3`, `2sp_3_1`, and `3sp` cases. Velocity, density, and mass units are `1e4 m/s`, `1e24 m^-3`, and one proton mass. The mass ratios remain `(1, 3)` and `(1, 2, 3)`.

The solver uses `P(u)/|u|`, sets the kernel to zero at `u=0`, and evaluates all velocity integrals by FFT convolution. Three prefactor choices are available:

```bash
# Recommended coefficient obtained by rescaling the existing 1e30/1e5 fit
python simulation.py --prefactor-mode suggested

# Classical dimensional coefficient with a computed Coulomb logarithm
python simulation.py --prefactor-mode physical

# A user-selected common coefficient
python simulation.py --prefactor-mode custom --custom-prefactor 5.0e-5

# Pair-specific user coefficients (include every unique pair)
python simulation.py --prefactor-mode custom \
  --pair-prefactors AA=5e-5,AB=4e-5,BB=5e-5
```

For `physical` mode, `--coulomb-log VALUE` overrides the calculated magnitude for every pair. All selected, suggested, and physical prefactors are recorded in `metadata.json`.

Runtime/output controls are the same as for DDCO, for example `--steps 500 --dt-fs 10 --save-every 5 --trajectory-index 1`. The default 10 fs step makes ten solver steps equal one 100 fs saved MD interval. Each trajectory stores every requested PDF and its xyz mean velocity, temperature, normalization, entropy, negative-mass, and boundary-mass history. NaN/Inf in the initial PDF, flux, or updated PDF stops the run immediately.
