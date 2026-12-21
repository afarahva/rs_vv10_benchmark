"""Summary of the VV10 timings over several systems: the split against the plain
real-space sum at equal accuracy.

Reads the files written by time_split.py. For each system and each cutoff of the
split in --split-cutoffs it picks, among the cutoffs at which the plain sum was
timed, the shortest one whose energy error meets the paired tolerance of
--tolerances, and prints both evaluations side by side with the ratio of their times.

    python summarize_time.py data/time/*_time.npz
"""
from optparse import OptionParser

import numpy as np

# Columns of the rows written by time_split.py
IS_SPLIT, CUTOFF, PAIRS, EVALUATED, TIME, REAL, RECIPROCAL, ONE_CELL, ENERGY, OCCUPIED, EMPTY = \
    range(11)


def load(filename):
    """Timings of one system, the split and the plain sum apart."""
    data = np.load(filename)
    rows = data['rows']
    result = {}
    result['system'] = str(data['system'])
    result['npoints'] = int(data['npoints'])
    result['workers'] = int(data['workers'])
    result['nfreq'] = int(data['nfreq'])
    result['reference_cutoff'] = float(data['reference_cutoff'])
    result['split'] = rows[rows[:, IS_SPLIT] == 1.]
    result['plain'] = rows[rows[:, IS_SPLIT] == 0.]
    return result


def row_at_cutoff(rows, cutoff):
    for row in rows:
        if abs(row[CUTOFF] - cutoff) < 1e-6:
            return row
    return None


def row_meeting_tolerance(rows, tolerance):
    """The row of the shortest cutoff whose energy error is no larger than the
    tolerance. The cutoffs were chosen to land on the tolerance, so an error up to a
    tenth above it counts. None if no row gets there."""
    best = None
    for row in rows:
        if abs(row[ENERGY]) > 1.1 * tolerance:
            continue
        if best is None or row[CUTOFF] < best[CUTOFF]:
            best = row
    return best


def main():
    parser = OptionParser(usage=__doc__)
    parser.add_option('--split-cutoffs', default='14,20',
                      help='cutoffs of the split to compare, in bohr [%default]')
    parser.add_option('--tolerances', default='1e-6,1e-7',
                      help='energy error per atom (Ha) the plain sum is matched to, one for '
                           'each cutoff of the split [%default]')
    options, args = parser.parse_args()
    if len(args) == 0:
        parser.error('give the files written by time_split.py')

    cutoffs = [float(value) for value in options.split_cutoffs.split(',')]
    tolerances = [float(value) for value in options.tolerances.split(',')]
    results = []
    for filename in args:
        results.append(load(filename))
    first = results[0]
    print('One evaluation of the VV10 energy and potential: time in seconds on %d threads, '
          'errors in Ha\nagainst the split at %.0f bohr; %d frequencies in the split'
          % (first['workers'], first['reference_cutoff'], first['nfreq']))

    print('\n1. Split and plain sum at equal accuracy')
    print('   %-11s %7s | %6s %8s %8s %8s | %6s %9s %8s %8s | %7s'
          % ('system', 'points', 'cutoff', 'time', 'E/atom', 'occupied', 'cutoff', 'time',
             'E/atom', 'occupied', 'ratio'))
    for cutoff, tolerance in zip(cutoffs, tolerances):
        for result in results:
            split = row_at_cutoff(result['split'], cutoff)
            if split is None or len(result['plain']) == 0:
                continue
            plain = row_meeting_tolerance(result['plain'], tolerance)
            if plain is None:
                continue
            print('   %-11s %7d | %6.0f %8.2f %8.1e %8.1e | %6.0f %9.2f %8.1e %8.1e | %7.1f'
                  % (result['system'], result['npoints'], split[CUTOFF], split[TIME],
                     abs(split[ENERGY]), split[OCCUPIED], plain[CUTOFF], plain[TIME],
                     abs(plain[ENERGY]), plain[OCCUPIED], plain[TIME] / split[TIME]))
        print('   ' + '-' * 108)
    print('   left: split; right: plain sum at the shortest timed cutoff whose energy error meets '
          'the tolerance\n   (%s Ha per atom for the split at %s bohr); ratio: plain time '
          'over split time' % (options.tolerances, options.split_cutoffs))
    print('   E/atom: error of the pair energy per atom; occupied: largest first-order error '
          'of an\n   occupied orbital energy')

    print('\n2. Parts of the time of the split, and the plain sum at the same cutoff')
    print('   %-11s %6s %8s %8s %8s %8s %8s %8s %10s'
          % ('system', 'cutoff', 'split', 'real', 'recip.', 'one cell', 'plain', 'ratio',
             'pairs/s'))
    for result in results:
        for cutoff in cutoffs:
            split = row_at_cutoff(result['split'], cutoff)
            plain = row_at_cutoff(result['plain'], cutoff)
            if split is None or plain is None:
                continue
            print('   %-11s %6.0f %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f %10.1e'
                  % (result['system'], cutoff, split[TIME], split[REAL], split[RECIPROCAL],
                     split[ONE_CELL], plain[TIME], split[TIME] / plain[TIME],
                     plain[EVALUATED] / plain[REAL]))
    print('   real: real-space sums; recip.: model over the whole lattice; one cell: sums for '
          'c^2 and\n   its derivative; ratio: split over plain; pairs/s: pairs the plain sum '
          'evaluates per second')

    print('\n3. Plain sum: time against cutoff')
    for result in results:
        line = '   %-11s' % result['system']
        for row in result['plain']:
            line += '  %.0f: %.1f' % (row[CUTOFF], row[TIME])
        print(line)
    print('   cutoff in bohr: time in seconds')


if __name__ == '__main__':
    main()
