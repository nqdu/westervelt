# Partition weights: recommended values

`xmesh3D` gives every MPI rank about the same total *weight*, where the weight of an element
is its cost per time step relative to other elements. The `partition` section of `mesh.yaml`
sets the weights; [mesh.md](mesh.md#partition-weights) describes its keys. This page says
which values to use and how to find better ones for your own mesh and machine.

- [Recommended values](#recommended-values)
- [What they gain](#what-they-gain)
- [Where they apply](#where-they-apply)
- [How sensitive the speed is](#how-sensitive-the-speed-is)
- [A quick estimate: `xscan_weights`](#a-quick-estimate-xscan_weights)
- [Tuning for your own mesh](#tuning-for-your-own-mesh)
- [One weight per element](#one-weight-per-element)

## Recommended values

Add the block for your build and hardware to `mesh.yaml`. Keys left out keep their defaults.

**CPU, Cartesian build** (`WSEM_USE_CURVSYS=OFF`):

```yaml
partition:
  weights: {solid: 12}
  pml_factor: 1.5
```

**CPU, curvilinear build** (`WSEM_USE_CURVSYS=ON`):

```yaml
partition:
  weights: {solid: 12}
  pml_factor: {fluid: 2.5, solid: 2}
```

**GPU, Cartesian build:** the weights matter much less (about 5% at most in the scans below). Keep
the default `solid: 16` and lower only the PML factor:

```yaml
partition:
  pml_factor: 1.5
```

For the curvilinear build on GPUs, elastic runs with factors 1.5 and 2.5 took the same time
within the noise. Other values and the acoustic solver were not tried in full runs.

**Attenuation, anisotropy, or another machine:** run
[`xscan_weights`](#a-quick-estimate-xscan_weights) and copy the section it prints for your
materials. The values above are for isotropic materials without attenuation.

The built-in defaults (`solid: 16`, `pml_factor` 3, or 5.5 in a curvilinear build) are
older. They were tuned before the CPU kernels learned to skip the undamped directions of a
PML element, which made PML elements much cheaper. They are kept so that a `mesh.yaml`
without the section still gives the same partition.

> The weights change which elements each rank owns. After changing them, rerun every step
> after `xmesh3D` and make the [boundary field files](mesh.md#boundary-field-files) again.

## What they gain

CPU time per step with the same solver, default against recommended weights. PML 5 elements
thick on the sides and the bottom:

| Case | 1 node, default → recommended | Gain | 2 nodes, default → recommended | Gain |
|---|---|---:|---|---:|
| Elastic, Cartesian PML | 63.0 → 58.4 ms | 1.08x | 60.8 → 57.3 ms | 1.06x |
| Acoustic, Cartesian PML | 30.7 → 28.5 ms | 1.08x | 29.5 → 27.6 ms | 1.07x |
| Acoustic-elastic, Cartesian PML | 59.7 → 51.7 ms | 1.16x | 55.2 → 51.3 ms | 1.08x |
| Elastic, curvilinear PML | 71.2 → 64.0 ms | 1.11x | 69.5 → 61.7 ms | 1.13x |
| Acoustic, curvilinear PML | 37.9 → 33.0 ms | 1.15x | 35.3 → 31.2 ms | 1.13x |
| Acoustic-elastic, curvilinear PML | 74.0 → 59.6 ms | 1.24x | 74.8 → 59.8 ms | 1.25x |
| Acoustic-elastic, no PML | 47.9 → 46.8 ms | 1.02x | | |

A mesh of one material without a PML has equal weights everywhere, so nothing changes there.

## Where they apply

Measured with Newmark time stepping in single precision, on Trillium: 192 and 384 ranks on
AMD EPYC 9655 nodes (1.9 and 3.8 million elements), and 4 ranks on 4 H100 GPUs (0.8 million
elements). Tune again, or at least be careful, in these cases:

- **Runge-Kutta time stepping.** It updates every direction of a PML element, so PML elements
  cost more than with Newmark. The factors above are probably too low.
- **Attenuation and anisotropy.** Their element costs were measured with
  [`xscan_weights`](#a-quick-estimate-xscan_weights), but no full runs were made. Attenuation
  matters most on a GPU, where a viscoelastic element costs four elastic ones.
- **Porous and gravity elements.** They were not part of these runs.
- **Another CPU, or few ranks per node.** Many ranks per node share the memory bandwidth,
  which changes the relative cost of the elements.
- **A PML with many corner and edge elements**, such as a small mesh with a thick PML. An
  element damped in two or three directions costs more than one damped in one direction, and
  one factor describes them all.

## How sensitive the speed is

CPU time per step in ms, one node, changing one value at a time. The best value of each row
is in bold.

**PML factor** (acoustic-elastic: both materials, solid 12):

| Factor | 1 | 1.25 | 1.5 | 1.75 | 2 | 2.5 | 3 | 3.5 | 4 | 5–5.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Elastic, Cartesian | 59.5 | 58.1 | **58.0** | 59.1 | 59.5 | 60.8 | 62.2 | 63.4 | | |
| Acoustic, Cartesian | 29.1 | **28.4** | **28.4** | 28.7 | 29.3 | 29.8 | 30.8 | 31.3 | | |
| Acoustic-elastic, Cartesian | 53.2 | **51.3** | 51.6 | | 52.9 | 54.5 | | | | |
| Elastic, curvilinear | | 71.0 | 67.0 | **64.3** | **64.3** | 64.4 | 65.8 | 67.3 | 68.9 | 72.0 |
| Acoustic, curvilinear | | | 34.8 | | **33.0** | **33.0** | 33.8 | | 35.4 | 37.3 |

**Weight of the solid** (fluid 10), acoustic-elastic:

| Solid | 7 | 8 | 9 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|
| No PML | 49.4 | 47.2 | 47.1 | **46.0** | 46.9 | 46.9 | 48.1 | 47.8 | 48.3 |
| Cartesian PML, factor 1.5 | | | | 52.9 | **51.8** | 52.8 | 53.7 | | |
| Curvilinear PML, factors 2.5 and 2 | | | | **59.4** | **59.4** | 60.1 | 64.5 | | |

**Coupling factor**, acoustic-elastic without PML, solid 10: 47.2 (1), **46.1** (1.2), 47.1
(1.5), 46.9 (2). The default of 1.2 is fine.

**GPU**, 4 H100, ms per step:

| PML factor | 1.5 | 2.5 | 4 | 5.5 |
|---|---|---|---|---|
| Elastic, Cartesian | **2.56** | 2.58 | 2.65 | 2.69 |
| Acoustic, Cartesian | **1.34** | 1.36 | 1.38 | 1.41 |
| Elastic, curvilinear | **2.84** | 2.86 | | |

Acoustic-elastic without PML on the GPU: 2.04 (solid 10), **1.99** (16), 2.02 (22).

The optimum is flat, so there is no point in a second decimal. Repeated runs on one partition
mostly agree within 1%, but any change of a weight also gives a different partition. That
alone moves the time by about 2%, and by up to 4% for the acoustic-elastic curvilinear case.

## A quick estimate: `xscan_weights`

For attenuating or anisotropic materials, or on another machine, use `xscan_weights`. It needs no mesh or input file and takes a
few seconds:

```sh
./bin/xscan_weights                    # one core
mpirun -np 192 ./bin/xscan_weights     # a full node, closer to a real run
./bin/xscan_weights --gpu_mode
```

It runs the kernels of one element of each type many times and prints the time and the weight
of each type, on a scale where a plain fluid element is 10. Weights measured on Trillium (192
ranks on one node; one H100), PML elements with one damped direction:

| Element type | CPU | CPU, PML Cartesian | CPU, PML curvilinear | GPU | GPU, PML Cartesian | GPU, PML curvilinear |
|---|---|---|---|---|---|---|
| Fluid | 10 | 14 | 29 | 10 | 18 | 32 |
| Viscoacoustic fluid | 18 | 22 | 37 | 26 | 34 | 48 |
| Elastic solid | 16 | 34 | 71 | 15 | 33 | 47 |
| Viscoelastic solid | 24 | as elastic | as elastic | 59 | as elastic | as elastic |
| Anisotropic elastic solid | 17 | 36 | 73 | 22 | 36 | 50 |
| Anisotropic viscoelastic solid | 28 | as elastic | as elastic | 64 | as elastic | as elastic |

There is no viscoelastic PML: the PML of an attenuating solid uses the elastic law. The PML of
an attenuating fluid does attenuate. The program also prints PML elements with two and three
damped directions, a gravity (Poisson) element, a heat element and a fluid-solid face.

Attenuation and anisotropy hold for the whole run, so `mesh.yaml` has no keys for them. The
output ends with four `partition` sections, with and without each of the two. Copy the one that
fits your run.

`--nsls` sets the number of relaxation mechanisms (default 5) and `--seconds` the time spent per
type. With `--gpu_mode` one launch runs 20000 copies of the element, since a launch with one
element would only measure the cost of launching. `--nelem` changes that number.

The result is a starting point, because it leaves out field updates, communication and the
sharing of memory between ranks. Without attenuation and anisotropy it
compares with the tuned values as follows (192 ranks; one H100):

| Value | CPU, suggested | CPU, tuned | GPU, suggested | GPU, best scanned |
|---|---|---|---|---|
| Solid weight (fluid 10) | 16 | 12 | 15 | 16 |
| PML factor, Cartesian, fluid | 1.4 | 1.5 | 1.8 | 1.5 |
| PML factor, Cartesian, solid | 2.1 | 1.5 | 2.2 | 1.5 |
| PML factor, curvilinear, fluid | 2.9 | 2.5 | 3.2 | not measured |
| PML factor, curvilinear, solid | 4.4 | 2 | 3.1 | 1.5 |

Used as they are, the suggested values make a step at most 4% slower than the tuned ones,
except for the solid values of the curvilinear CPU build, which cost about 9%. The solid
values tend to be too high on the CPU, so go lower there if you tune.

- **Gravity:** the cost is that of one product with the Poisson matrix. `xgasi` does many per
  step, on every element, so the true weights of all types lie closer together the more
  iterations the solver needs.
- **Heat** has no key of its own in `mesh.yaml`, because it runs on top of the other
  materials. Its cost is printed for information, for one product with the stiffness matrix.
- Runge-Kutta, the power-law and nonlinear fluids and porous elements are not covered.

## Tuning for your own mesh

For most runs `xscan_weights` is enough. Tuning in full runs pays off for long runs on the CPU,
above all with a solid in a curvilinear PML.

The PML factor usually matters most, then the weight of the solid if the mesh also has fluid.

1. Shorten the run to a few hundred steps (`simulation` section of `config.yaml`) and turn
   off snapshots. Use the number of ranks and nodes of the real run.
2. Start from the PML factor of `xscan_weights` and also try about 0.75 and 0.5 times that
   value. For each one, run `xmesh3D` and every later step, then the solver.
3. Compare the `time elapsed` of the solver. Run each value two or three times, and ignore
   differences below 2%.
4. Keep the best PML factor and do the same with the weight of the solid.
5. Check in the log of `xmesh3D` that the line `partition weights: ...` shows your values.

Only ratios count: `{fluid: 10, solid: 12}` and `{fluid: 5, solid: 6}` describe the same costs.
A mesh of one material has only the PML factor to tune.

On Trillium, `benchmarks/cpu_compare/slurm_scan.sh` (CPU) and `slurm_gpu_scan.sh` (GPU) run
such a scan on the benchmark mesh, see
[its README](../benchmarks/cpu_compare/README.md).

## One weight per element

If the costs do not follow the material and the PML, give an imported mesh
(`external: true`) one weight per element:

```yaml
partition:
  use_external_weights: true
```

`xmesh3D` then reads `MESH/external_weights.dat` and ignores the other keys, so the numbers
in the file must already include the PML and the coupling. The first line is the number of
elements, followed by one line `weight element_index` per element, in element order:

```python
# cost: one positive number per element, in the order of external_mesh.dat
with open("MESH/external_weights.dat", "w") as f:
    f.write(f"{len(cost)}\n")
    for i, c in enumerate(cost):
        f.write(f"{c:.6g} {i}\n")
```

Any scale works. As a start, use 10 for a fluid and 12 for a solid element, times the PML
factor above in the PML, times 1.2 for both elements at a fluid-solid face.
[mesh.md](mesh.md#external_weightsdat-optional) has the full rules of the format.
