# SPECFEM3D_GLOBE `point_force` benchmark

`xgasi` on GPU against the reference seismograms SPECFEM3D_GLOBE ships with its
`EXAMPLES/point_force`: a 9.39e13 N force at Barringer Crater, IASP91, gravity,
rotation and attenuation, 208 s of record at ten stations.

The run uses SPECFEM's own mesh and parameters, so the comparison is between
the two solvers and not between two discretisations:

| | SPECFEM3D_GLOBE | here |
|---|---|---|
| mesh | NEX 32, 6 chunks, doubling layers, central cube, 27-node elements | the same 56224 elements, exported |
| model | `1D_iasp91`, shear attenuation, 3 SLS over 139-7816 s | the same, `tools/wsem/iasp91_profile.py` |
| time | DT 0.13 s, 1600 steps, from -24.42 s | the same |
| gravity | Cowling approximation | full: the perturbed potential is solved every step |
| exterior | none | 4 vacuum layers and one infinite-element layer, 30720 elements |

The last two rows are the theory difference (`docs/theory/Elasto_Gravity.pdf`)
and are the only intended ones. One unintended one remains: in the inner-core
elements that touch the central cube SPECFEM evaluates IASP91 at a radius
clamped to 950 km, which a radial profile cannot express; the model there
differs by up to 1%.

## Running it

The mesh is 27-node, so every stage needs a quadratic build, kept apart from
`bin/` and `build_gpu/bin`:

```bash
cmake -S . -B build_quad     -DWSEM_USE_LINEAR_ELEMENT=OFF -DEXECUTABLE_OUTPUT_PATH=$PWD/build_quad/bin
cmake -S . -B build_gpu_quad -DWSEM_USE_LINEAR_ELEMENT=OFF -DWSEM_ENABLE_GPU=ON -DWSEM_CUDA_ARCH=90 \
      -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DEXECUTABLE_OUTPUT_PATH=$PWD/build_gpu_quad/bin
```

1. Mesh. The exported `MESH/` is tracked, so this step is only needed to
   rebuild it (the model files and the `REF_SEIS` link below are still needed).
   Build SPECFEM3D_GLOBE's `xmeshfem3D`, run it on the unmodified
   `EXAMPLES/point_force/DATA` (6 ranks), then from this directory:

   ```bash
   python3 ../../tools/wsem/specfem_globe_mesh.py --databases <run>/DATABASES_MPI \
       --out MESH --order 2 --inf-inner-radius 12742 --vacuum-elements 4 \
       --vacuum-grading equal
   python3 ../../tools/wsem/iasp91_profile.py DATA/iasp91.dat
   python3 ../../tools/wsem/iasp91_profile.py DATA/iasp91_elastic.dat --elastic
   ln -s <specfem3d_globe>/EXAMPLES/point_force/REF_SEIS REF_SEIS
   ```

   The tracked mesh, and the numbers below, have the equally thick vacuum layers of
   `--vacuum-grading equal`. Leave the option out for a more accurate gravity gradient
   in the crust.

   `DATA/FORCESOLUTION` and `DATA/STATIONS` are SPECFEM's files, unchanged;
   `prepare.py` turns them into this code's deck and documents each convention.

2. Run, from the repository root (omit `--partition` overrides for a short pilot):

   ```bash
   sbatch benchmarks/slurm_point_force_gpu.sh "nograv"            # 1 s of solver time
   sbatch benchmarks/slurm_point_force_gpu.sh "full" 1600 1.0e-3  # 51 s of solver time on 4 GPUs
   sbatch benchmarks/slurm_point_force_gpu.sh "full" 1600 1.0e-6  # 10 min
   ```

3. Compare: `python3 benchmark.py full nograv`.

## Result

`benchmark.png`; misfit is `||ours - ref|| / ||ref||` over the whole record.

| station | distance | misfit E / N / Z, gravity + rotation | same, both off |
|---|---|---|---|
| DB.X0 | 0.0 | 0.002 / 0.000 / 0.000 | 0.025 / 0.005 / 0.002 |
| DB.WINSLOW | 0.3 | 0.001 / 0.000 / 0.000 | 0.023 / 0.005 / 0.003 |
| DB.FLAGST | 0.5 | 0.001 / 0.000 / 0.000 | 0.031 / 0.010 / 0.007 |
| DB.PHOENIX | 1.8 | 0.001 / 0.001 / 0.001 | 0.047 / 0.029 / 0.033 |
| IU.TUC | 2.7 | 0.001 / 0.002 / 0.001 | 0.042 / 0.072 / 0.025 |
| IU.ANMO | 3.7 | 0.001 / 0.001 / 0.002 | 0.062 / 0.019 / 0.027 |
| II.PFO | 4.7 | 0.001 / 0.001 / 0.002 | 0.075 / 0.016 / 0.023 |
| IU.RSSD | 10.6 | 0.003 / 0.001 / 0.005 | 0.077 / 0.030 / 0.057 |
| IU.COR | 13.4 | 0.037 / 0.003 / 0.004 | 0.327 / 0.041 / 0.041 |
| IU.HRV | 31.4 | 7.7 / 72 / 21 | 0.025 / 0.229 / 0.083 |

With gravity and rotation on, every trace out to 13 degrees agrees with SPECFEM
to 0.5% or better, with no time shift, except the weakest one (IU.COR east,
3.7%, a component four times smaller than the other two there). The run without
them is 5 to 50 times further away, so the gravity terms are being tested, not
just carried along.

IU.HRV is the exception and is not a like-for-like comparison. No wave reaches
it in 208 s; SPECFEM records 1e-11 m of numerical precursor there, while this
code records a smooth, monotonic 1e-10 m that starts with the source. Gravity
off, the two agree. The perturbed potential responds instantaneously everywhere,
which the Cowling approximation cannot do, so a signal of this kind is expected
from the full theory. It is 3e-7 of the displacement at the source. It is not
solver tolerance: over the whole record the trace changes by 2.8% of its peak
between a potential solved to 1e-6 and to 1e-3 (misfit 8.2 / 75 / 21 at 1e-6),
and the other stations by 3e-5 or less. Its size has not been checked against an
independent full-gravity solution.

## Notes

- **Potential tolerance.** Solving the perturbed potential to 1e-6 every step
  costs 0.36 s per step; to 1e-3, 0.031 s (the mechanical step alone is 0.5 ms).
  Over the full record the two differ by 3e-5 of peak or less at every station
  but IU.HRV (2.8%), so the table above holds for either. The reference field is always solved to 1e-6.
- **Geometry matters.** The same mesh with 8-node elements has an outer core
  1.5% too small and facets tens of km off the core-mantle boundary, because
  the doubling leaves only 8 elements per chunk side there. With 27 nodes the
  volumes are exact to 1e-6.
- **This benchmark found a doubled term.** The coupled step added the
  gravity-prestress divergence twice, once as rho[(s.g)I - s(x)g] and once as
  Gamma_p,S of Eq. (51); under hydrostatic balance they are the same tensor.
  Before the fix the gravity correction was twice SPECFEM's (0.44-0.50 of it
  was present in the reference at six of seven stations); after, 0.86-0.99
  at those six and 1.27 at the source point.
