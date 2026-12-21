"""Summary of the VV10 split benchmark over several systems.

Reads the files written by split_benchmark.py and prints, for every system, the
reference and how well it is converged, the real-space cutoff the split needs for a
given error per atom, and, for the water dimers, the error of the interaction energy.

    python summarize.py data/*_sums.npz
"""
from optparse import OptionParser

import numpy as np

TOLERANCES = (1e-5, 1e-6, 1e-7)
WATER_CUTOFFS = (8., 10., 12., 16., 20., 30.)


def cutoff_for_tolerance(radii, errors, tolerance):
    """Smallest radius from which on |error| stays below the tolerance."""
    answer = None
    for index in range(len(radii) - 1, -1, -1):
        if abs(errors[index]) >= tolerance:
            break
        answer = radii[index]
    return answer


def load(filename):
    """Sums of one system and the errors derived from them."""
    data = np.load(filename)
    result = {}
    result['system'] = str(data['system'])
    result['natoms'] = int(data['natoms'])
    result['edges'] = data['edges']
    result['c2_values'] = data['c2_values']
    result['reference'] = float(data['reference'])
    result['check_radii'] = data['check_radii']
    result['tail_energies'] = data['tail_energies']

    nbins = result['edges'].size
    model_nbins = int(data['model_nbins'])
    plain = 0.5 * np.cumsum(data['hist_full'][:nbins])
    model = 0.5 * np.cumsum(data['hist_model'][:, :model_nbins], axis=1)
    split = data['reciprocal'][:, None] + plain[None, :model_nbins] - model
    result['plain'] = plain
    result['split'] = split
    result['plain_error'] = plain - result['reference']
    result['split_error'] = split - result['reference']
    result['model_edges'] = result['edges'][:model_nbins]
    return result


def format_cutoff(cutoff, limit):
    if cutoff is None:
        return '%9s' % ('>%.0f' % limit)
    return '%9.1f' % cutoff


def main():
    parser = OptionParser(usage=__doc__)
    options, args = parser.parse_args()
    if len(args) == 0:
        parser.error('give the files written by split_benchmark.py')

    results = []
    for filename in args:
        results.append(load(filename))

    print('1. Reference: plain real-space sum (Ha per cell)')
    print('   %-12s %5s %18s %12s %12s %12s' % ('system', 'atoms', 'reference', 'range (bohr)',
                                                'uncorrected', 'stability'))
    for result in results:
        edges = result['edges']
        corrected = []
        for radius, tail in zip(result['check_radii'], result['tail_energies']):
            index = int(round(radius / (edges[1] - edges[0]))) - 1
            corrected.append(result['plain'][index] + tail)
        corrected = np.array(corrected)
        print('   %-12s %5d %18.12f %12.0f %12.1e %12.1e'
              % (result['system'], result['natoms'], result['reference'], edges[-1],
                 result['plain_error'][-1], abs(corrected - result['reference']).max()))
    print('   uncorrected: the sum up to the range minus the reference')
    print('   stability: largest change of the reference when the range is reduced by up to half')

    print('\n2. Real-space cutoff (bohr) from which on the error per atom stays below a tolerance')
    nfixed = results[0]['c2_values'].size - 1
    header = '   %-12s %8s %9s' % ('system', 'Ha/atom', 'plain')
    for m in range(nfixed):
        header += ' %9s' % ('c2=%.0f' % results[0]['c2_values'][m])
    header += ' %9s %9s' % ('optimal', '(c2)')
    print(header)
    for result in results:
        for tolerance in TOLERANCES:
            line = '   %-12s %8.0e' % (result['system'], tolerance)
            cutoff = cutoff_for_tolerance(result['edges'], result['plain_error'] / result['natoms'],
                                          tolerance)
            line += ' ' + format_cutoff(cutoff, result['edges'][-1])
            for m in range(nfixed + 1):
                cutoff = cutoff_for_tolerance(result['model_edges'],
                                              result['split_error'][m] / result['natoms'],
                                              tolerance)
                line += ' ' + format_cutoff(cutoff, result['model_edges'][-1])
            line += ' %9.2f' % result['c2_values'][-1]
            print(line)

    waters = []
    for result in results:
        if result['system'].startswith('water-'):
            waters.append((float(result['system'].split('-')[1]), result))
    if len(waters) < 2:
        return
    waters.sort(key=lambda item: item[0])
    far_distance, far = waters[-1]

    print('\n3. Water dimer: nonlocal part of the interaction energy, E(d) - E(%.1f A), and its'
          % far_distance)
    print('   error (Ha) at several real-space cutoffs (bohr)')
    labels = []
    for m in range(nfixed):
        labels.append('c2=%.0f' % results[0]['c2_values'][m])
    labels.append('optimal c2')
    for m, label in enumerate(labels):
        print('   %s' % label)
        header = '   %8s %14s' % ('d (A)', 'reference')
        for cutoff in WATER_CUTOFFS:
            header += ' %9.0f' % cutoff
        print(header)
        for distance, result in waters[:-1]:
            interaction = result['reference'] - far['reference']
            line = '   %8.2f %14.3e' % (distance, interaction)
            width = result['edges'][1] - result['edges'][0]
            for cutoff in WATER_CUTOFFS:
                index = int(round(cutoff / width)) - 1
                error = result['split_error'][m, index] - far['split_error'][m, index]
                line += ' %9.1e' % error
            print(line)


if __name__ == '__main__':
    main()
