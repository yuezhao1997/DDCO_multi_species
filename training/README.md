# DDCO training

See the [top-level README](../README.md) for the tested Python/PyTorch/CUDA
versions, HPC requirements, data layout, and the complete MD-to-training
workflow.

The six directories cover the three mixtures with two kernel models. `model1` is
the simple transverse kernel `g1^2 P`. `model2` is the two-eigenvalue,
rotation-equivariant kernel

```text
g1^2 |P r|^2 P + (g2^2 - g1^2) (P r)(P r)^T.
```

Both use separation rank four. Each encoder contains the envelope
`exp(-|v-U|^2-|v'-U|^2)`; because the kernel uses `g^2`, its final envelope is
`exp(-2|v-U|^2-2|v'-U|^2)`.

By default all H5MD files below the configured MD case are used. A user may
select any subset by repeating either selector:

```bash
python train.py 120000 --trajectory run_01 --trajectory run_07
python train.py 120000 --trajectory-index 1 --trajectory-index 7
```

`--trajectory` accepts an exact relative path, filename, stem, or unique parent
directory. The equivalent batch-job variables are comma-separated, for example
`TRAIN_TRAJECTORIES=run_01,run_07` or `TRAIN_TRAJECTORY_INDICES=1,7`.

Weak-form pair graphs use exact chunked backpropagation. The default
`PAIR_CHUNK_SIZE=25000` computes the same full-sample mean and gradient as an
unchunked batch while releasing each chunk graph before the next one. Lower it
if GPU memory is limited; this changes memory and runtime, not the objective.
`PSI_CHUNK` independently controls the particle chunk used to cache MD moments.

Training validates particle counts, contiguous species ordering, frame bounds,
equal frame intervals across selected trajectories, and finite loss values.
Checkpoints resume only from the newest step present for every species block
and its optimizer state. The selected trajectories and frame range are stored
in that state; an accidental resume with different data is rejected. Set
`ALLOW_RESUME_DATA_CHANGE=1` only for intentional fine-tuning.
