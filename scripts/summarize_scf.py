"""Cross-system summary of the wB97X-V SCF runs with the VV10 term from the split.

Reads the files written by scf_split.py (data/scf/<name>_scf.npz) and the plain-sum
checks that split_benchmark.py ran on the density of each reference SCF
(results/scf/<name>.check.txt), and prints
  1. the reference SCF of every system and its pair energy against the independent
     plain real-space sum on the same density;
  2. for every variant of the split, the difference from the reference in the total
     energy per atom and in the occupied and empty orbital energies;
  3. the error of the water dimer interaction energy E(2.91 A) - E(8.0 A);
  4. the two VV10 grids of diamond.

Run from the top folder of the repository:
    python scripts/summarize_scf.py > results/scf_summary.txt
"""
import os
import sys
from optparse import OptionParser

import numpy as np

# columns of the 'rows' array written by scf_split.py
(CUTOFF, CYCLES, C2, ENERGY, PAIR, OCCUPIED, EMPTY, GAP, DENSITY, VV10_TIME, TIME,
 CONVERGED) = range(12)

# The graphite sets are the runs with up to 100 SCF cycles; those with 35 cycles
# (graphite, graphite_s0.01) gave the same numbers
NAMES = ['water-2.91', 'water-8.0', 'diamond', 'diamond_fullmesh', 'graphite_c100',
         'graphite_s0.01_c100', 'lithium']
HARTREE_TO_KCAL = 627.509474


def plain_sum_reference(filename):
    """Pair energy of the plain real-space sum, read from the output of
    split_benchmark.py."""
    with open(filename) as handle:
        for line in handle:
            if line.strip().startswith('reference '):
                return float(line.split()[1])
    return np.nan


def find_row(data, mode, cutoff):
    """Row of one variant (mode at a cutoff), or None if the system did not run it."""
    for i in range(len(data['modes'])):
        if str(data['modes'][i]) == mode and data['rows'][i, CUTOFF] == cutoff:
            return data['rows'][i]
    return None


def main():
    parser = OptionParser(usage='%prog [options]')
    parser.add_option('--data', default='data/scf', help='folder of the npz files [%default]')
    parser.add_option('--results', default='results/scf',
                      help='folder of the plain-sum checks [%default]')
    options, args = parser.parse_args()

    runs = {}
    for name in NAMES:
        filename = os.path.join(options.data, name + '_scf.npz')
        if os.path.exists(filename):
            runs[name] = np.load(filename, allow_pickle=True)
    names = []
    for name in NAMES:
        if name in runs:
            names.append(name)

    print('wB97X-V SCF with the VV10 term from the split (b = 6.0, C = 0.01); every SCF from')
    print("PySCF's default initial guess. Reference: derivative of c^2 included, large cutoff.")

    print('\n1. Reference SCF, and its pair energy against the plain real-space sum (Ha per cell)')
    print('%-20s %6s %6s %9s %7s %16s %16s %9s'
          % ('system', 'cutoff', 'cycles', 'converged', 'c^2', 'pair energy', 'plain sum', 'diff'))
    for name in names:
        data = runs[name]
        plain = plain_sum_reference(os.path.join(options.results, name + '.check.txt'))
        pair = float(data['reference_pair_energy'])
        print('%-20s %6.0f %6d %9s %7.3f %16.12f %16.12f %9.1e'
              % (name, float(data['reference_cutoff']), int(data['reference_cycles']),
                 bool(data['reference_converged']), float(data['reference_c2']), pair, plain,
                 pair - plain))

    variants = [('derivative', 10.0), ('derivative', 14.0), ('derivative', 20.0),
                ('frozen', 14.0), ('fixed', 14.0), ('plain', 14.0)]
    quantities = [('total energy per atom', ENERGY),
                  ('largest change of an occupied orbital energy', OCCUPIED),
                  ('largest change of an empty orbital energy', EMPTY),
                  ('SCF cycles', CYCLES)]
    print('\n2. Difference from the reference (Ha); - : not run')
    for title, column in quantities:
        print('\n   %s' % title)
        header = '   %-10s %6s' % ('mode', 'cutoff')
        for name in names:
            header += ' %20s' % name
        print(header)
        for mode, cutoff in variants:
            line = '   %-10s %6.0f' % (mode, cutoff)
            for name in names:
                row = find_row(runs[name], mode, cutoff)
                if row is None:
                    line += ' %20s' % '-'
                elif column == CYCLES:
                    flag = ''
                    if row[CONVERGED] == 0:
                        flag = '!'
                    line += ' %20s' % ('%d%s' % (row[CYCLES], flag))
                else:
                    line += ' %20.1e' % row[column]
            print(line)
    print('   ! stopped at the cycle limit before reaching the gradient threshold')

    if 'water-2.91' in runs and 'water-8.0' in runs:
        near = runs['water-2.91']
        far = runs['water-8.0']
        natoms = int(near['natoms'])
        reference = float(near['reference_energy']) - float(far['reference_energy'])
        print('\n3. Water dimer interaction energy E(2.91 A) - E(8.0 A): reference %.10f Ha '
              '= %.4f kcal/mol' % (reference, reference * HARTREE_TO_KCAL))
        print('   %-10s %6s %12s %16s' % ('mode', 'cutoff', 'error (Ha)', 'error (kcal/mol)'))
        for mode, cutoff in variants:
            near_row = find_row(near, mode, cutoff)
            far_row = find_row(far, mode, cutoff)
            if near_row is None or far_row is None:
                continue
            error = (near_row[ENERGY] - far_row[ENERGY]) * natoms
            print('   %-10s %6.0f %12.1e %16.1e' % (mode, cutoff, error, error * HARTREE_TO_KCAL))

    if 'diamond' in runs and 'diamond_fullmesh' in runs:
        coarse = runs['diamond']
        fine = runs['diamond_fullmesh']
        natoms = int(coarse['natoms'])
        print('\n4. Diamond: grid of the VV10 term (reference SCFs, Ha)')
        print('   %-12s %18s %18s' % ('grid', 'total energy', 'pair energy'))
        for data in (coarse, fine):
            mesh = 'x'.join([str(n) for n in data['nlc_mesh']])
            print('   %-12s %18.10f %18.12f'
                  % (mesh, float(data['reference_energy']),
                     float(data['reference_pair_energy'])))
        energy_change = float(coarse['reference_energy']) - float(fine['reference_energy'])
        pair_change = float(coarse['reference_pair_energy']) - float(fine['reference_pair_energy'])
        print('   coarse - fine: total energy %.1e Ha per atom, pair energy %.1e Ha per atom'
              % (energy_change / natoms, pair_change / natoms))
    return 0


if __name__ == '__main__':
    sys.exit(main())
