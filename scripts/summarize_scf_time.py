"""Summary of the whole-SCF timings of scf_time.py.

Reads the files data/scf_time/<system>_<functional>.npz and prints, for every system
and functional, the SCF calculations that were timed: the number of cycles, the time
of the whole SCF, the part of it spent in the VV10 term, and the error of the energy.
The last column is the time of the SCF with the plain real-space sum divided by the
time of the SCF with the split at --split-cutoff.

Run from the top folder of the repository:
    python scripts/summarize_scf_time.py data/scf_time/*.npz > results/scf_time_summary.txt
"""
from optparse import OptionParser

import numpy as np

# What the periodic rVV10 functionals of PySCF become once their kernel is VV10
FUNCTIONAL_NAMES = {'wb97x-rv': 'wB97X-V', 'b97m-rv': 'B97M-V'}


def load(filename):
    """One file of scf_time.py as a dictionary with one entry per SCF."""
    data = np.load(filename)
    result = {}
    result['system'] = str(data['system'])
    result['functional'] = FUNCTIONAL_NAMES.get(str(data['xc']), str(data['xc']))
    result['natoms'] = int(data['natoms'])
    result['kmesh'] = [int(k) for k in data['kmesh']]
    result['workers'] = int(data['workers'])
    result['reference_energy'] = float(data['reference_energy'])
    runs = []
    for row in data['rows']:
        run = {}
        if row[0] == 1.:
            run['method'] = 'split'
        else:
            run['method'] = 'plain'
        run['cutoff'] = row[1]
        run['cycles'] = int(row[2])
        run['converged'] = bool(row[3])
        run['time'] = row[4]
        run['vv10_time'] = row[5]
        run['energy_error'] = (row[7] - result['reference_energy']) / result['natoms']
        runs.append(run)
    result['runs'] = runs
    return result


def main():
    parser = OptionParser(usage=__doc__)
    parser.add_option('--split-cutoff', type='float', default=14.,
                      help='cutoff of the split that the plain sum is compared with, in bohr '
                           '[%default]')
    options, args = parser.parse_args()
    if len(args) == 0:
        parser.error('give the files written by scf_time.py')

    results = []
    for filename in sorted(args):
        results.append(load(filename))

    print('Whole SCF calculations with the VV10 term from the split and from the plain '
          'real-space sum;')
    print('times in seconds on %d threads, density-fitting integrals not included'
          % results[0]['workers'])
    print('\n%-11s %-8s %-9s %-6s %6s %6s %9s %9s %9s %6s %9s %8s'
          % ('system', 'xc', 'k-points', 'method', 'cutoff', 'cycles', 'SCF', 'VV10', 'rest',
             'VV10 %', 'E/atom', 'speedup'))
    for result in results:
        kmesh_text = 'x'.join('%d' % k for k in result['kmesh'])
        split_time = None
        for run in result['runs']:
            if run['method'] == 'split' and run['cutoff'] == options.split_cutoff:
                split_time = run['time']
        for run in result['runs']:
            cycles_text = '%d' % run['cycles']
            if not run['converged']:
                cycles_text += '!'
            speedup_text = ''
            if run['method'] == 'plain' and split_time is not None:
                speedup_text = '%.1f' % (run['time'] / split_time)
            print('%-11s %-8s %-9s %-6s %6.0f %6s %9.1f %9.1f %9.1f %6.1f %9.1e %8s'
                  % (result['system'], result['functional'], kmesh_text, run['method'],
                     run['cutoff'], cycles_text, run['time'], run['vv10_time'],
                     run['time'] - run['vv10_time'], 100. * run['vv10_time'] / run['time'],
                     run['energy_error'], speedup_text))
        print()
    print('cutoff: real-space cutoff in bohr; cycles: ! not converged')
    print('VV10: all evaluations of the VV10 term in the SCF; rest: everything else')
    print('E/atom: SCF energy minus the reference, in Ha per atom. The reference is the SCF '
          'with the')
    print('   split at 40 bohr (for wB97X-V the one of scf_split.py)')
    print('speedup: time of the SCF with the plain sum over the time with the split at '
          '%.0f bohr' % options.split_cutoff)


if __name__ == '__main__':
    main()
