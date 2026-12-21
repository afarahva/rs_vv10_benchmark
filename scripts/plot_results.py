"""The figure of the README: time of one evaluation of the VV10 term against the error
it leaves in the energy, for the plain lattice sum and for the range-separated sum.

Reads data/time/<system>_time.npz, written by time_split.py, and writes
figures/time_vs_error.png. The figure uses the berkelplot style, so the berkelplot
package has to be on the PYTHONPATH.

Run from the top folder of the repository:
    python scripts/plot_results.py
    python scripts/plot_results.py --system graphite
"""
import os
from optparse import OptionParser

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.style.use(['berkelplot.berkelplot', 'berkelplot.onecolumn', 'berkelplot.times'])

BOHR_IN_ANGSTROM = 0.529177210903


def main():
    parser = OptionParser(usage=__doc__)
    parser.add_option('--system', default='diamond',
                      help='diamond, graphite or lithium [%default]')
    parser.add_option('--data', default='data/time',
                      help='folder of the files of time_split.py [%default]')
    parser.add_option('--output', default='figures/time_vs_error.png',
                      help='file of the figure [%default]')
    options, args = parser.parse_args()

    # Columns of a row: 1 for the split or 0 for the plain sum, cutoff, pairs inside the
    # cutoff, pairs evaluated, time, three parts of the time, error of the energy per
    # atom, errors of the occupied and of the empty orbital energies
    rows = np.load(os.path.join(options.data, options.system + '_time.npz'))['rows']
    is_split = rows[:, 0] == 1.
    cutoffs = rows[:, 1]
    times = rows[:, 4]
    errors = abs(rows[:, 8])

    figure, axis = plt.subplots(1, 1)
    axis.loglog(errors[~is_split], times[~is_split], 'o-', label='Lattice sum')
    axis.loglog(errors[is_split], times[is_split], 's-', label='Range-separated')

    # Every point carries its own real-space cutoff, in angstrom. The legend says what
    # the numbers in parentheses are, in a row without a line of its own.
    for index in range(len(cutoffs)):
        axis.annotate('(%.1f)' % (cutoffs[index] * BOHR_IN_ANGSTROM),
                      (errors[index], times[index]),
                      textcoords='offset points', xytext=(4, 3), ha='left')
    axis.plot([], [], ' ', label=r'(Cutoff \AA)')

    axis.set_xlabel('Error of the VV10 energy (Ha/atom)')
    axis.set_ylabel('Wall time (s) of VV10 evaluation')
    axis.set_xlim(1e-8, 5e-3)
    axis.set_ylim(0.05, 3000.)
    axis.legend(loc='upper right')

    os.makedirs(os.path.dirname(options.output), exist_ok=True)
    figure.savefig(options.output)
    print('wrote', options.output)


if __name__ == '__main__':
    main()
