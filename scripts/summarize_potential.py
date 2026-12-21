"""Summary of the VV10 potential benchmark over several systems and functionals.

Reads the files written by potential_benchmark.py. They are expected in one
directory per functional, data/<functional>/<system>_potential.npz, and the
directory name is used as the label of the functional.

    python summarize_potential.py data/pbe/*_potential.npz data/wb97x-rv/*_potential.npz
"""
import os
from optparse import OptionParser

import numpy as np

from split_benchmark import cutoff_for_tolerance

FIXED_CUTOFFS = (10., 12., 14., 16., 20., 25., 30.)
ENERGY_TOLERANCE = 1e-6
ORBITAL_TOLERANCES = (1e-5, 1e-6)
OCCUPIED_THRESHOLD = 1e-3


def load(filename):
    """Errors of one system with one functional."""
    data = np.load(filename)
    result = {}
    result['functional'] = os.path.basename(os.path.dirname(os.path.abspath(filename)))
    result['system'] = str(data['system'])
    result['natoms'] = int(data['natoms'])
    result['edges'] = data['edges']
    result['labels'] = [str(label) for label in data['labels']]
    result['c2_derived'] = float(data['c2_values'][-1])
    result['reference_energy'] = float(data['reference_energy'])
    result['stability'] = data['stability']
    result['energy_error'] = data['energy_error'] / result['natoms']
    orbital_error = data['orbital_error']
    result['orbital_spread'] = orbital_error.max(axis=1) - orbital_error.min(axis=1)
    result['norbitals'] = orbital_error.shape[1]

    # Orbitals that hold electrons (partly filled ones of a metal included) and empty ones
    occupied = data['orbital_occupation'] > OCCUPIED_THRESHOLD
    result['noccupied'] = int(occupied.sum())
    result['occupied_largest'] = abs(orbital_error[:, occupied]).max(axis=1)
    result['empty_largest'] = abs(orbital_error[:, ~occupied]).max(axis=1)
    return result


def cutoff_text(edges, errors, tolerance):
    cutoff = cutoff_for_tolerance(edges, errors, tolerance)
    if cutoff is None:
        return '>%.0f' % edges[-1]
    return '%.1f' % cutoff


def print_cutoff_table(title, results, key, tolerance):
    """Cutoff every method needs for one tolerance, one row per system and functional."""
    labels = results[0]['labels']
    print('\n' + title)
    header = '   %-12s %-10s' % ('system', 'functional')
    for label in labels:
        header += ' %8s' % label
    print(header)
    for result in results:
        line = '   %-12s %-10s' % (result['system'], result['functional'])
        for method in range(len(labels)):
            line += ' %8s' % cutoff_text(result['edges'], result[key][method], tolerance)
        print(line)


def print_worst_table(title, results, key, methods):
    """Largest error over all systems of each functional at a few fixed cutoffs."""
    print('\n' + title)
    header = '   %-10s %-8s' % ('functional', 'method')
    for cutoff in FIXED_CUTOFFS:
        header += ' %9.0f' % cutoff
    print(header + '   worst system at 14 bohr')

    functionals = []
    for result in results:
        if result['functional'] not in functionals:
            functionals.append(result['functional'])

    for functional in functionals:
        for label in methods:
            line = '   %-10s %-8s' % (functional, label)
            worst_system = ''
            for cutoff in FIXED_CUTOFFS:
                worst = 0.
                for result in results:
                    if result['functional'] != functional:
                        continue
                    method = result['labels'].index(label)
                    index = int(round(cutoff / result['edges'][0])) - 1
                    error = abs(result[key][method][index])
                    if error > worst:
                        worst = error
                        if cutoff == 14.:
                            worst_system = result['system']
                line += ' %9.1e' % worst
            print(line + '   ' + worst_system)


def main():
    parser = OptionParser(usage=__doc__)
    options, args = parser.parse_args()
    if len(args) == 0:
        parser.error('give the files written by potential_benchmark.py')

    results = []
    for filename in args:
        results.append(load(filename))

    print('Columns: plain = truncated real-space sum; c2=... = split with that fixed c^2;\n'
          'frozen = split with the density-derived c^2 held fixed in the derivative;\n'
          '+dc2 = the same with the derivative of c^2 included in the potential.')

    print('\n1. Reference and density-derived c^2')
    print('   %-12s %-10s %9s %18s %10s %10s %10s %6s %6s'
          % ('system', 'functional', 'c2', 'pair energy (Ha)', 'dE', 'dvrho', 'dorbital',
             'nocc', 'nempty'))
    for result in results:
        worst = abs(result['stability']).max(axis=0)
        print('   %-12s %-10s %9.3f %18.12f %10.1e %10.1e %10.1e %6d %6d'
              % (result['system'], result['functional'], result['c2_derived'],
                 result['reference_energy'], worst[0], worst[1], worst[2],
                 result['noccupied'], result['norbitals'] - result['noccupied']))
    print('   dE, dvrho, dorbital: largest change of the reference energy per cell, of vrho\n'
          '   at a grid point and of an orbital energy when the range of the plain sum is\n'
          '   reduced to 80% and 60% (Ha)\n'
          '   nocc, nempty: orbitals with and without electrons, summed over the k-points')

    print_cutoff_table('2. Cutoff (bohr) from which on the error of the pair energy stays '
                       'below %.0e Ha per atom' % ENERGY_TOLERANCE,
                       results, 'energy_error', ENERGY_TOLERANCE)
    section = 3
    groups = (('occupied_largest', 'the largest error of an occupied orbital energy'),
              ('empty_largest', 'the largest error of an empty orbital energy'),
              ('orbital_spread', 'the largest error of a difference of two orbital energies'))
    for key, description in groups:
        for tolerance in ORBITAL_TOLERANCES:
            print_cutoff_table('%d. Cutoff (bohr) from which on %s\n   stays below %.0e Ha'
                               % (section, description, tolerance), results, key, tolerance)
            section += 1

    methods = ['c2=15', 'c2=30', 'frozen', '+dc2']
    print_worst_table('%d. Largest error of the pair energy over all systems (Ha per atom) at '
                      'a real-space cutoff (bohr)' % section, results, 'energy_error', methods)
    section += 1
    print_worst_table('%d. Largest error of an occupied orbital energy over all systems (Ha) '
                      'at a real-space cutoff (bohr)' % section, results, 'occupied_largest',
                      methods)
    section += 1
    print_worst_table('%d. Largest error of an empty orbital energy over all systems (Ha) at '
                      'a real-space cutoff (bohr)' % section, results, 'empty_largest', methods)


if __name__ == '__main__':
    main()
