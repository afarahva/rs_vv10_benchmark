# rs_vv10_benchmark

Benchmark of range-separated VV10 for periodic systems against the plain lattice sum.
The method is implemented in PySCF in
[pull request 3735](https://github.com/pyscf/pyscf/pull/3735).

The VV10 kernel decays as R⁻⁶, so a lattice sum needs a cutoff of more than 100 bohr.
Range separation sums the R⁻⁶ tail in reciprocal space and the rest in real space,
where a cutoff of 14 bohr is enough.

<p align="center">
  <img src="figures/time_vs_error.png" width="440"
       alt="Time of one VV10 evaluation against the error of the energy, for diamond">
</p>

*Diamond, 32 cores. The number at each point is the real-space cutoff of the sum in bohr.*

Time of one VV10 evaluation at an accuracy of 10⁻⁶ Ha per atom, on 32 cores:

| System | Lattice sum | Range-separated | Speedup |
|---|---|---|---|
| Diamond | 83 s (118 bohr) | 0.31 s (14 bohr) | 268× |
| Graphite | 110 s (107 bohr) | 0.57 s (14 bohr) | 193× |
| Lithium | 88 s (124 bohr) | 0.29 s (14 bohr) | 305× |

A whole SCF is 13 to 40 times faster with B97M-V, and 1.5 to 4.5 times faster with
ωB97X-V, where exact exchange takes most of the time. SCF energies and orbital energies
change by about 10⁻⁶ Ha. For an isolated molecule in a large box the lattice sum is
already fast, and range separation does not help.

## Contents

- `scripts/`: the benchmark programs. `run_benchmark.sh` lists every run.
- `results/`: their output. Start with the `*_summary.txt` files.
- `data/`: the numbers behind the summaries and the figure.

## Quick start

```bash
gcc -O3 -march=native -fopenmp -shared -fPIC scripts/pair_sums.c -o scripts/libpair_sums.so -lm
gcc -O3 -march=native -fopenmp -shared -fPIC scripts/timed_sums.c -o scripts/libtimed_sums.so -lm
python scripts/time_split.py data/diamond.npz --split-cutoffs 10,14,20 --plain-cutoffs 14,20,40 --reference 30 --repeat 1
```

This needs NumPy, SciPy and a C compiler with OpenMP. The SCF scripts also need PySCF
with the pull request above.
