# Range-separated VV10 for periodic systems: a benchmark

VV10 is the nonlocal correlation term of density functionals such as ωB97X-V, ωB97M-V and
B97M-V. In a periodic system it is expensive, because every point of the density
interacts with every other point and with all of their periodic images, and this lattice
sum converges slowly.

This repository holds the scripts and results of a benchmark of a faster way to evaluate
the term, called range-separated VV10 here, against the plain lattice sum. The method is
implemented in PySCF in [pull request 3735](https://github.com/pyscf/pyscf/pull/3735).

## Main results

1. With range separation, a real-space cutoff of 14 bohr gives the VV10 energy to within
   10⁻⁶ Ha per atom. The plain lattice sum needs a cutoff of more than 100 bohr for the
   same accuracy.
2. At equal accuracy, one evaluation of the VV10 energy and potential is roughly 200 to
   300 times faster.
3. A whole self-consistent calculation is between 1.5 and 40 times faster. The gain
   depends on how much of the time the rest of the calculation takes.
4. Converged calculations are not affected: energies and orbital energies agree with a
   tightly converged reference to about 10⁻⁶ Ha, and the SCF takes as many cycles as
   before.
5. For an isolated molecule in a large box there is nothing to gain. The plain sum is
   already fast there.

<p align="center">
  <img src="figures/time_vs_error.png" width="460"
       alt="Time of one VV10 evaluation against the error of the energy, for diamond">
</p>

*Time of one evaluation of the VV10 energy and potential for diamond, on 32 cores, against
the error it leaves in the energy. Each point is one real-space cutoff. To reach
10⁻⁶ Ha per atom, the lattice sum needs a cutoff of 118 bohr and 83 seconds. The
range-separated sum is more accurate than that with a cutoff of 14 bohr, in 0.3 seconds.*

## Why the lattice sum is slow

The VV10 energy is a double integral over the density $n$,

```math
E_\mathrm{nl} = \beta N + \frac{1}{2} \iint n(\mathbf{r}) \, \Phi(\mathbf{r}, \mathbf{r}') \, n(\mathbf{r}') \, \mathrm{d}\mathbf{r} \, \mathrm{d}\mathbf{r}' ,
\qquad
\Phi(\mathbf{r}, \mathbf{r}') = -\frac{3}{2} \, \frac{1}{g \, g' \, (g + g')} ,
\qquad
g = \omega_0(\mathbf{r}) \, R^2 + \kappa(\mathbf{r}) .
```

Here $R$ is the distance between the two points, and $\omega_0$ and $\kappa$ are
functions of the density and its gradient at each point. At large distance the kernel
$\Phi$ falls off as $R^{-6}$, like the van der Waals interaction it describes.

In a crystal the second integral runs over all of space. If the sum over grid points is
cut off at a distance $R_c$, the part that is left out decreases only as $R_c^{-3}$,
while the number of pairs inside the cutoff grows as $R_c^{3}$. Ten times more accuracy
therefore costs ten times more time. In the three solids of this benchmark an accuracy
of 10⁻⁶ Ha per atom needs a cutoff of 107 to 124 bohr.

## The range-separated sum

The kernel is written as the sum of two parts. The first is a simple model that has the
same $R^{-6}$ tail as the kernel,

```math
\Phi_\mathrm{LR}(\mathbf{r}, \mathbf{r}') = -\frac{3}{2} \, \frac{1}{\omega_0 \, \omega_0' \, (\omega_0 + \omega_0')} \, \frac{1}{(R^2 + c^2)^3} .
```

The second part is what remains, $\Phi - \Phi_\mathrm{LR}$. Each part is summed where it
is cheap to do so.

The model is summed over the whole lattice in reciprocal space, with fast Fourier
transforms. This is possible because its dependence on the two points can be separated by
an integral over a frequency $\xi$,

```math
\frac{1}{\omega_0 \, \omega_0' \, (\omega_0 + \omega_0')} = \frac{2}{\pi} \int_0^\infty \frac{\mathrm{d}\xi}{(\omega_0^2 + \xi^2) \, (\omega_0'^2 + \xi^2)} ,
```

so that each frequency of a numerical quadrature costs a few Fourier transforms. The
benchmark uses 64 frequencies.

The remainder is summed in real space over the pairs of grid points that are closer than
the cutoff. Because the model takes the long-range tail with it, the remainder decays
much faster than the kernel, and a short cutoff is enough.

The length $c$ plays a similar role to the splitting parameter of an Ewald sum: it is a
parameter of the method and not of the functional. No single value suits all systems, so
it is computed from the density in every evaluation, in such a way that the leading term
of the remainder cancels on average. With this choice the error decreases as $R_c^{-7}$.
Because $c$ depends on the density, its derivative has to be included in the potential.
Without it the orbital energies are 15 to 150 times less accurate.

## Results

### 1. A cutoff of 14 bohr is enough

The table gives the real-space cutoff from which on the error of the VV10 energy stays
below a tolerance. The reference is a lattice sum carried out to 300 bohr.

| System | Lattice sum, 10⁻⁶ Ha/atom | Range-separated, 10⁻⁶ Ha/atom | Lattice sum, 10⁻⁷ Ha/atom | Range-separated, 10⁻⁷ Ha/atom |
|---|---|---|---|---|
| Diamond | 117.5 bohr | 11.5 bohr | 253 bohr | 16.5 bohr |
| Graphite | 106.5 bohr | 13.5 bohr | 229 bohr | 19.5 bohr |
| Lithium (bcc) | 123.2 bohr | 13.0 bohr | 266 bohr | 18.8 bohr |

The cutoffs are the same, to within half a bohr, for a PBE density and for an ωB97X-V
density. The potential converges like the energy: at 14 bohr the occupied orbital
energies are within about 10⁻⁶ Ha of their converged values, and the empty ones within
10⁻⁵ Ha.

### 2. One evaluation is roughly 200 to 300 times faster

These are the times of one evaluation of the VV10 energy and potential on 32 cores, with
the cutoff that each method needs for 10⁻⁶ Ha per atom.

| System | Lattice sum | Range-separated, 14 bohr | Speedup |
|---|---|---|---|
| Diamond | 82.6 s (118 bohr) | 0.31 s | 268 |
| Graphite | 109.7 s (107 bohr) | 0.57 s | 193 |
| Lithium (bcc) | 88.3 s (124 bohr) | 0.29 s | 305 |

At 10⁻⁷ Ha per atom the speedup is 700 to 1200, because the lattice sum then needs
230 to 266 bohr and the range-separated sum 20 bohr. At the same cutoff the
range-separated sum costs 1.5 times as much as the lattice sum. The Fourier transforms
take one or two hundredths of a second.

### 3. A whole SCF is 1.5 to 40 times faster

How much an SCF calculation gains depends on what else it has to do. B97M-V has no exact
exchange, so the VV10 term dominates when it is done by lattice sum. ωB97X-V is a hybrid,
and in a metal with many k-points the exact exchange takes most of the time either way.

| System | Functional | SCF with lattice sum | SCF with range separation | Speedup |
|---|---|---|---|---|
| Diamond, 4×4×4 k-points | B97M-V | 1273 s | 32 s | 40 |
| Diamond, 4×4×4 k-points | ωB97X-V | 1784 s | 394 s | 4.5 |
| Lithium, 6×6×6 k-points | B97M-V | 651 s | 50 s | 13 |
| Lithium, 6×6×6 k-points | ωB97X-V | 2290 s | 1514 s | 1.5 |

With range separation the VV10 term takes between 0.2 % and 16 % of the SCF time in
these four calculations. With the lattice sum it takes between 34 % and 98 %.

### 4. Converged results do not change

Self-consistent ωB97X-V calculations with a cutoff of 14 bohr were compared with the same
calculations at 40 bohr. Every calculation starts from the default initial guess.

| System | Total energy per atom | Largest change of an occupied orbital energy |
|---|---|---|
| Water dimer | 3 × 10⁻¹² Ha | 8 × 10⁻¹² Ha |
| Diamond | 2.4 × 10⁻⁷ Ha | 1.7 × 10⁻⁷ Ha |
| Graphite | 7.8 × 10⁻⁷ Ha | 1.2 × 10⁻⁶ Ha |
| Lithium (bcc) | 5.5 × 10⁻⁷ Ha | 3.0 × 10⁻⁷ Ha |

The number of SCF cycles is the same as for the reference, or differs by one. For
comparison, a plain lattice sum with the same 14 bohr cutoff is off by 4 to 5 × 10⁻⁴ Ha
per atom in the solids. The binding energy of the water dimer changes by
10⁻⁶ kcal/mol.

### 5. Isolated molecules do not benefit

For a water dimer in a box of 20 Å the periodic images are far away, and a lattice sum
with a cutoff of 10 bohr is already accurate to 5 × 10⁻⁸ Ha per atom. It takes 0.4 s. The
range-separated sum takes 3.4 s, because its Fourier transforms run over the whole,
mostly empty box. An SCF of the dimer takes 214 s instead of 176 s. For such systems the
plain sum is the better choice.

## Good to know when using the method

- A cutoff of 14 bohr is a good default. A cutoff of 20 bohr gives 10⁻⁷ Ha per atom for
  about 2.5 times the cost of the VV10 term.
- The grid on which the VV10 term is evaluated matters more than the cutoff. The cost
  grows with the square of the number of grid points, so a coarser grid than that of the
  density saves a lot of time. The benchmark uses a spacing of about 0.3 bohr. In diamond
  this grid and the full grid of the cell differ by 1.6 × 10⁻⁵ Ha per atom in the VV10
  energy, which is more than the error of the cutoff. The grid should be converged for
  the system at hand.

## How the benchmark was done

| System | Atoms per cell | k-points | Notes |
|---|---|---|---|
| Diamond | 2 | 4×4×4 | |
| Graphite | 4 | 6×6×2 | Fermi smearing |
| Lithium (bcc) | 1 | 8×8×8 with PBE, 6×6×6 with the hybrid | Fermi smearing |
| Water dimer | 6 | Γ point | cubic box of 20 Å, six O–O distances from 2.5 to 8 Å |

All calculations use PySCF with the GTH-DZVP basis set, GTH-PBE pseudopotentials and the
VV10 parameters of ωB97X-V (b = 6.0, C = 0.01). The benchmark has three steps.

First, energy and potential are computed for a fixed density and compared with a
reference: a lattice sum up to 300 bohr (80 bohr for water), plus an estimate of the
pairs beyond. In the solids this reference changes by less than 10⁻¹⁰ Ha when the range
is halved.

Second, full ωB97X-V SCF calculations are run with the range-separated VV10 term. The
VV10 energy of every reference SCF was checked against an independent lattice sum on the
same density; they agree to 3 × 10⁻⁹ Ha or better.

Third, single evaluations and whole SCF calculations are timed on one node with 32 cores
(Intel Xeon Gold 6226R).

The SCF calculations of graphite stop with an orbital gradient of 1.45 × 10⁻⁶, just above
the convergence threshold of 10⁻⁶, while the energy is stable to 10⁻¹² Ha. This has
nothing to do with VV10: stock PySCF with plain PBE does the same for this cell and basis
set (`scripts/check_gradient_floor.py`, `results/scf/floor_pbe.txt`).

When the benchmark was run, PySCF had no periodic VV10. The scripts therefore carry their
own implementation (`pair_sums.c`, `timed_sums.c`) and, for the SCF calculations, put it
in place of PySCF's rVV10 routine while they run. The version that is now in the pull
request was written from these routines, and `scripts/check_pyscf_vv10.py` shows that it
gives the same energy density and potential to 13 digits.

## What is in the repository

| Folder | Contents |
|---|---|
| `scripts/` | The benchmark programs. Each one starts with a description of what it does and how to run it. |
| `results/` | The printed output of every run. The five files `results/*_summary.txt` collect the numbers of all systems. |
| `data/` | The numbers behind the summaries and the figure, and the PBE densities of the three solids. |
| `figures/` | The figure above. |

The most important scripts:

| Script | What it does |
|---|---|
| `make_density.py` | Sets up a system and writes its density on a grid |
| `split_benchmark.py` | Energy at a fixed density against the cutoff, for both methods |
| `potential_benchmark.py` | The same for the potential and the orbital energies |
| `scf_split.py` | SCF calculations with the range-separated VV10 term at several cutoffs |
| `time_split.py` | Time of one evaluation, for both methods |
| `scf_time.py` | Time of whole SCF calculations, for both methods |
| `run_benchmark.sh` | The commands and settings of every run, stage by stage |

Some large intermediate files are not included: the densities with their orbital
densities, and the potentials on the grid. The scripts write them again when they are
run.

## Running the scripts

The scripts need Python with NumPy and SciPy and a C compiler with OpenMP. Making
densities and running SCF calculations needs PySCF with the functionals of pull request
3735. The figure needs matplotlib and the berkelplot style files.

Build the two small C libraries first:

```bash
gcc -O3 -march=native -fopenmp -shared -fPIC scripts/pair_sums.c -o scripts/libpair_sums.so -lm
gcc -O3 -march=native -fopenmp -shared -fPIC scripts/timed_sums.c -o scripts/libtimed_sums.so -lm
```

A short example that needs no PySCF times both methods on the diamond density that comes
with the repository. It takes about a minute on a laptop. The last two columns of its
table, the errors of the orbital energies, print `nan`, because the small density files
of the repository do not hold the orbital densities:

```bash
python scripts/time_split.py data/diamond.npz --split-cutoffs 10,14,20 --plain-cutoffs 14,20,40 --reference 30 --repeat 1
```

The whole benchmark takes several days of computer time. `scripts/run_benchmark.sh` lists
its commands in order and runs one stage at a time:

```bash
bash scripts/run_benchmark.sh energy
```

The summaries and the figure can be made again from the files in `data/`:

```bash
python scripts/summarize_time.py data/time/*_time.npz
python scripts/plot_results.py
```
