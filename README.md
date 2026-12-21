# rs_vv10_benchmark

This repo contains benchmark data for range-separated summation VV10 for periodic systems
in PySCF. The method is implemented in
[pull request 3735](https://github.com/pyscf/pyscf/pull/3735), and the theory behind it
is described in [theory.pdf](theory/theory.pdf).

The VV10 kernel decays as R⁻⁶, so a normal lattice summation is extremely slow and needs a
large cutoff of about 60 Å for microhartree errors. Range separation sums the R⁻⁶ tail in
reciprocal space and the rest in real space, where a cutoff of 7.4 Å (14 bohr) is enough.

<p align="center">
  <img src="figures/time_vs_error.png" width="440"
       alt="Time of one VV10 evaluation against the error of the energy, for diamond">
</p>

*Diamond, 32 cores. The numbers in parentheses are the real-space cutoffs in Å.*

Time of one VV10 evaluation at an accuracy of 10⁻⁶ Ha per atom, on 32 cores:

| System | Lattice sum | Range-separated | Speedup |
|---|---|---|---|
| Diamond | 83 s (62.4 Å) | 0.31 s (7.4 Å) | 268× |
| Graphite | 110 s (56.6 Å) | 0.57 s (7.4 Å) | 193× |
| Lithium | 88 s (65.6 Å) | 0.29 s (7.4 Å) | 305× |

Using B97M-V, an entire SCF run is 13 to 40 times faster with range-separated VV10 versus
plain VV10. SCF energies and orbital energies agree to within 10⁻⁶ Ha. For an isolated
molecule in a large box the lattice sum is already fast, and range separation does not
help.

## Contents

- `scripts/`: the benchmark programs. `run_benchmark.sh` lists every run.
- `results/`: their output. Start with the `*_summary.txt` files.
- `data/`: the numbers behind the summaries and the figure.
- [`theory/theory.pdf`](theory/theory.pdf): the math behind the method.

## Quick start

```bash
gcc -O3 -march=native -fopenmp -shared -fPIC scripts/pair_sums.c -o scripts/libpair_sums.so -lm
gcc -O3 -march=native -fopenmp -shared -fPIC scripts/timed_sums.c -o scripts/libtimed_sums.so -lm
python scripts/time_split.py data/diamond.npz --split-cutoffs 10,14,20 --plain-cutoffs 14,20,40 --reference 30 --repeat 1
```

This needs NumPy, SciPy and a C compiler with OpenMP. The SCF scripts also need PySCF
with the pull request above.
