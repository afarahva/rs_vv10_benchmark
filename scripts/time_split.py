"""Periodic VV10: how long does one evaluation take with the long-range / short-range
split, and how long with a plain real-space lattice sum?

One evaluation is what an SCF cycle needs: the pair energy and the potential (vrho,
vgamma) at every grid point, for a given density. The script times it

  * with the split (density-derived c^2, its derivative included in the potential)
    at every cutoff of --split-cutoffs, and
  * with the plain real-space sum at every cutoff of --plain-cutoffs,

and prints next to each time the error it buys: the pair energy and, to first order,
the orbital energies against a reference, the split at the large cutoff --reference.
The cutoff the plain sum needs to match the split is far larger, so the comparison of
interest is between rows of equal error, not of equal cutoff.

Both methods use the same real-space routine, point_sums_within of timed_sums.c. It
sorts the grid points into blocks of neighbours and skips the lattice cells and the
blocks that are out of range, so that at a short cutoff it does not visit many pairs
in vain. The split adds to it

  * the sums of the model inside the cutoff (same routine, same pairs),
  * the sums of the model over the whole lattice (FFTs, --nfreq frequencies),
  * the sums over the pairs of one cell that give c^2 and its derivative.

The times of these parts are printed separately. The input is a file written by
make_density.py; without orbital densities in it only the energy error is printed.

    gcc -O3 -march=native -fopenmp -shared -fPIC pair_sums.c -o libpair_sums.so -lm
    gcc -O3 -march=native -fopenmp -shared -fPIC timed_sums.c -o libtimed_sums.so -lm
    python time_split.py diamond.npz --split-cutoffs 10,14,20 --plain-cutoffs 14,40,118
    python time_split.py diamond.npz --check
"""
import ctypes
import os
import time
from optparse import OptionParser

import numpy as np
import scipy.fft

import potential_benchmark
from split_benchmark import pointer

OCCUPIED_THRESHOLD = 1e-3


def sort_into_blocks(grid, block_length):
    """Grid points sorted into blocks of neighbours, each about block_length across.

    A block is a box of the uniform grid. Returns the order of the points, where each
    block starts in that order, and the sphere (centre, radius) around each block."""
    mesh = grid['mesh']
    lattice = grid['lattice']
    flat_index = np.nonzero(grid['mask'])[0]
    index_1, index_2, index_3 = np.unravel_index(flat_index, mesh)
    indices = [index_1, index_2, index_3]

    # Grid steps per block along each lattice vector
    block_id = np.zeros(flat_index.size, dtype=np.int64)
    for axis in range(3):
        spacing = np.linalg.norm(lattice[axis]) / mesh[axis]
        steps = max(1, int(round(block_length / spacing)))
        nblocks_axis = (mesh[axis] + steps - 1) // steps
        block_id = block_id * nblocks_axis + indices[axis] // steps

    order = np.argsort(block_id, kind='stable')
    sorted_id = block_id[order]
    first = np.nonzero(np.diff(sorted_id))[0] + 1
    block_start = np.concatenate([[0], first, [flat_index.size]]).astype(np.int32)
    nblocks = block_start.size - 1

    coords = np.column_stack([grid['x'], grid['y'], grid['z']])[order]
    block_centre = np.zeros((nblocks, 3))
    block_radius = np.zeros(nblocks)
    for block in range(nblocks):
        points = coords[block_start[block]:block_start[block + 1]]
        block_centre[block] = 0.5 * (points.min(axis=0) + points.max(axis=0))
        block_radius[block] = np.linalg.norm(points - block_centre[block], axis=1).max()

    blocks = {}
    blocks['order'] = order
    blocks['start'] = np.ascontiguousarray(block_start)
    blocks['centre'] = np.ascontiguousarray(block_centre)
    blocks['radius'] = np.ascontiguousarray(block_radius)
    for key in ('x', 'y', 'z', 'q', 'w0', 'kappa'):
        blocks[key] = np.ascontiguousarray(grid[key][order])
    return blocks


def sums_within(libtimed, grid, blocks, cutoff, c_squared, with_model):
    """Kernel sums full[i, 0..2] and model sums model[i, 0..2] of point_sums_within in
    timed_sums.c, and the numbers of pairs inside the cutoff and evaluated."""
    npoints = grid['n'].size
    shifts = potential_benchmark.all_lattice_shifts(grid['lattice'],
                                                    cutoff + 2. * grid['radius'])
    sorted_full = np.zeros((npoints, 3))
    sorted_model = np.zeros((npoints, 3))
    npairs = np.zeros(2)
    libtimed.point_sums_within(pointer(sorted_full), pointer(sorted_model), pointer(npairs),
                               pointer(blocks['x']), pointer(blocks['y']), pointer(blocks['z']),
                               pointer(blocks['q']), pointer(blocks['w0']),
                               pointer(blocks['kappa']), ctypes.c_int(npoints),
                               pointer(blocks['start']), pointer(blocks['centre']),
                               pointer(blocks['radius']),
                               ctypes.c_int(blocks['radius'].size), pointer(shifts),
                               ctypes.c_int(shifts.shape[0]), ctypes.c_double(cutoff),
                               ctypes.c_double(c_squared), ctypes.c_int(int(with_model)),
                               pointer(grid['centre']), ctypes.c_double(grid['radius']))
    # Back to the order of the grid
    full = np.zeros((npoints, 3))
    model = np.zeros((npoints, 3))
    full[blocks['order']] = sorted_full
    model[blocks['order']] = sorted_model
    return full, model, npairs


def reciprocal_sums(grid, c_squared, nfreq, workers):
    """Sums of the model over the whole lattice at every point, in reciprocal space:
    model_reciprocal of potential_benchmark.py with real, threaded FFTs."""
    lattice = grid['lattice']
    mesh = grid['mesh']
    mask = grid['mask']
    n = grid['n']
    w0 = grid['w0']
    c = np.sqrt(c_squared)

    # |G| on the half grid of a real transform
    reciprocal = 2. * np.pi * np.linalg.inv(lattice).T
    m1 = np.fft.fftfreq(mesh[0], 1. / mesh[0])
    m2 = np.fft.fftfreq(mesh[1], 1. / mesh[1])
    m3 = np.fft.rfftfreq(mesh[2], 1. / mesh[2])
    g1, g2, g3 = np.meshgrid(m1, m2, m3, indexing='ij')
    integers = np.column_stack([g1.ravel(), g2.ravel(), g3.ravel()])
    gnorm = np.linalg.norm(np.dot(integers, reciprocal), axis=1).reshape(g1.shape)
    damping = np.exp(-c * gnorm)
    kernel_cube = np.pi**2 * (1. + c * gnorm) * damping / (4. * c**3)
    kernel_fourth = np.pi**2 * (3. + 3. * c * gnorm + (c * gnorm)**2) * damping / (24. * c**5)

    # Gauss-Legendre points mapped from (-1, 1) to (0, inf)
    x, wx = np.polynomial.legendre.leggauss(nfreq)
    scale = np.median(w0)
    frequencies = scale * (1. + x) / (1. - x)
    frequency_weights = wx * 2. * scale / (1. - x)**2

    a = np.zeros(n.size)
    b = np.zeros(n.size)
    d = np.zeros(n.size)
    one_point = np.zeros(int(np.prod(mesh)))
    for frequency, weight in zip(frequencies, frequency_weights):
        denominator = w0**2 + frequency**2
        one_point[mask] = n / denominator
        transform = scipy.fft.rfftn(one_point.reshape(mesh), workers=workers)
        field_cube = scipy.fft.irfftn(transform * kernel_cube, s=mesh, workers=workers)
        field_fourth = scipy.fft.irfftn(transform * kernel_fourth, s=mesh, workers=workers)
        field_cube = field_cube.ravel()[mask]
        field_fourth = field_fourth.ravel()[mask]
        a += weight * field_cube / denominator
        b += weight * field_cube * 2. * w0 / denominator**2
        d += weight * field_fourth / denominator
    factor = 2. / np.pi
    return factor * a, factor * b, factor * d


def evaluate(libraries, grid, blocks, method, cutoff, nfreq, workers):
    """Pair energy per cell and potential (vrho without beta, vgamma) of one method at
    one cutoff, with the time each part took."""
    libpair, libtimed = libraries
    q = grid['q']
    derivatives = (grid['dw0_dn'], grid['dw0_dgamma'], grid['dkappa_dn'])
    times = {'moments': 0., 'real': 0., 'reciprocal': 0.}
    start = time.time()

    if method == 'plain':
        sums, model, npairs = sums_within(libtimed, grid, blocks, cutoff, 1., False)
        times['real'] = time.time() - start
        c_squared = np.nan
    else:
        # c^2 and what its derivative needs, from the pairs of one cell
        moments = potential_benchmark.point_moments(libpair, grid)
        c_squared = np.dot(q, moments[:, 1]) / (3. * np.dot(q, moments[:, 0]))
        c2_rho, c2_gamma = potential_benchmark.damping_derivative(moments, q, c_squared,
                                                                  *derivatives)
        times['moments'] = time.time() - start

        lap = time.time()
        sums, model, npairs = sums_within(libtimed, grid, blocks, cutoff, c_squared, True)
        times['real'] = time.time() - lap

        lap = time.time()
        a, b, d = reciprocal_sums(grid, c_squared, nfreq, workers)
        times['reciprocal'] = time.time() - lap

        # Kernel minus model inside the cutoff, plus the model over the whole lattice
        sums[:, 0] += a - model[:, 0]
        sums[:, 2] += b - model[:, 1]
        slope = 2.25 * np.dot(q, d - model[:, 2])

    vrho, vgamma = potential_benchmark.potential_from_sums(sums[:, 0:1], sums[:, 1:2],
                                                           sums[:, 2:3], *derivatives)
    vrho = vrho[:, 0]
    vgamma = vgamma[:, 0]
    if method == 'split':
        vrho = vrho + slope * c2_rho
        vgamma = vgamma + slope * c2_gamma

    result = {}
    result['method'] = method
    result['cutoff'] = cutoff
    result['c2'] = c_squared
    result['energy_density'] = -0.75 * sums[:, 0]
    result['energy'] = np.dot(q, result['energy_density'])
    result['vrho'] = vrho
    result['vgamma'] = vgamma
    result['pairs_inside'] = npairs[0]
    result['pairs_visited'] = npairs[1]
    result['time'] = time.time() - start
    result['time_moments'] = times['moments']
    result['time_real'] = times['real']
    result['time_reciprocal'] = times['reciprocal']
    return result


def fastest(libraries, grid, blocks, method, cutoff, nfreq, workers, repeat, short):
    """evaluate, repeated when it is short, keeping the fastest run."""
    best = evaluate(libraries, grid, blocks, method, cutoff, nfreq, workers)
    if best['time'] < short:
        for run in range(repeat - 1):
            result = evaluate(libraries, grid, blocks, method, cutoff, nfreq, workers)
            if result['time'] < best['time']:
                best = result
    return best


def check(libraries, grid, blocks, cutoff, nfreq, workers):
    """point_sums_within and reciprocal_sums against the routines of the accuracy
    benchmarks, which they replace here."""
    libpair, libtimed = libraries
    moments = potential_benchmark.point_moments(libpair, grid)
    c_squared = np.dot(grid['q'], moments[:, 1]) / (3. * np.dot(grid['q'], moments[:, 0]))

    shifts = potential_benchmark.all_lattice_shifts(grid['lattice'],
                                                    cutoff + 2. * grid['radius'])
    old_full, old_model = potential_benchmark.binned_point_sums(
        libpair, grid, shifts, np.array([c_squared]), cutoff, 1, 1)
    full, model, npairs = sums_within(libtimed, grid, blocks, cutoff, c_squared, True)
    plain, unused, plain_pairs = sums_within(libtimed, grid, blocks, cutoff, 1., False)

    print('\nCheck at %.2f bohr, c^2 = %.3f bohr^2; largest relative difference over the '
          'grid points' % (cutoff, c_squared))
    names = ['F', 'U', 'W']
    for t in range(3):
        scale = abs(old_full[:, t, 0]).max()
        print('   kernel sum %s: with model sums %.1e, without %.1e'
              % (names[t], abs(full[:, t] - old_full[:, t, 0]).max() / scale,
                 abs(plain[:, t] - old_full[:, t, 0]).max() / scale))
    names = ['a', 'b', 'd']
    for t in range(3):
        scale = abs(old_model[:, 0, t, 0]).max()
        print('   model sum %s:  %.1e'
              % (names[t], abs(model[:, t] - old_model[:, 0, t, 0]).max() / scale))
    print('   pairs inside the cutoff %.0f, evaluated %.0f (%.2f times as many)'
          % (npairs[0], npairs[1], npairs[1] / npairs[0]))

    old = potential_benchmark.model_reciprocal(grid['lattice'], grid['mesh'], grid['mask'],
                                               grid['n'], grid['w0'], c_squared, nfreq)
    new = reciprocal_sums(grid, c_squared, nfreq, workers)
    for t in range(3):
        print('   reciprocal sum %s: %.1e'
              % (names[t], abs(new[t] - old[t]).max() / abs(old[t]).max()))


def main():
    parser = OptionParser(usage=__doc__)
    parser.add_option('--split-cutoffs', default='10,14,20',
                      help='real-space cutoffs of the split in bohr [%default]')
    parser.add_option('--plain-cutoffs', default='14,20,30,40',
                      help='cutoffs of the plain real-space sum in bohr [%default]')
    parser.add_option('--reference', type='float', default=40.,
                      help='cutoff of the split that serves as the reference, in bohr '
                           '[%default]')
    parser.add_option('--nfreq', type='int', default=64,
                      help='frequencies of the reciprocal-space sum [%default]')
    parser.add_option('--block-length', type='float', default=1.5,
                      help='size of the blocks of neighbouring grid points in bohr [%default]')
    parser.add_option('--repeat', type='int', default=3,
                      help='runs of an evaluation shorter than --short; the fastest counts '
                           '[%default]')
    parser.add_option('--short', type='float', default=20.,
                      help='evaluations shorter than this many seconds are repeated [%default]')
    parser.add_option('--workers', type='int', default=None,
                      help='threads of the FFTs [OMP_NUM_THREADS, or all cores]')
    parser.add_option('--b', type='float', default=6.0, help='VV10 b [%default]')
    parser.add_option('--C', type='float', default=0.01, help='VV10 C [%default]')
    parser.add_option('--check', action='store_true', default=False,
                      help='only compare the fast routines with those of the accuracy '
                           'benchmarks, at 9.37 bohr')
    parser.add_option('--output', default=None, help='file for the results [<input>_time.npz]')
    options, args = parser.parse_args()
    if len(args) != 1:
        parser.error('give the density file written by make_density.py')

    here = os.path.dirname(os.path.abspath(__file__))
    libpair = ctypes.CDLL(os.path.join(here, 'libpair_sums.so'))
    libtimed = ctypes.CDLL(os.path.join(here, 'libtimed_sums.so'))
    libraries = (libpair, libtimed)

    workers = options.workers
    if workers is None:
        workers = int(os.environ.get('OMP_NUM_THREADS', os.cpu_count()))

    grid = potential_benchmark.load_grid(args[0], (options.b, options.C))
    natoms = grid['natoms']
    npoints = grid['n'].size
    start = time.time()
    blocks = sort_into_blocks(grid, options.block_length)
    block_time = time.time() - start
    print('%s: %d atoms, cell volume %.2f bohr^3, %d of %d grid points with density above %.0e'
          % (grid['system'], natoms, grid['volume'], npoints, np.prod(grid['mesh']),
             potential_benchmark.DENSITY_THRESHOLD))
    print('VV10 b = %.2f, C = %.4f; %d blocks of grid points (sorted in %.2f s); %d threads; '
          '%d frequencies' % (options.b, options.C, blocks['radius'].size, block_time, workers,
                              options.nfreq), flush=True)

    if options.check:
        check(libraries, grid, blocks, 9.37, options.nfreq, workers)
        return

    reference = evaluate(libraries, grid, blocks, 'split', options.reference, options.nfreq,
                         workers)
    print('reference: split at %.0f bohr, pair energy %.12f Ha per cell, c^2 = %.3f bohr^2, '
          '%.1f s' % (options.reference, reference['energy'], reference['c2'],
                      reference['time']), flush=True)

    runs = []
    for text in options.split_cutoffs.split(','):
        if text != '':
            runs.append(('split', float(text)))
    for text in options.plain_cutoffs.split(','):
        if text != '':
            runs.append(('plain', float(text)))

    with_orbitals = 'orbital_density' in grid
    if with_orbitals:
        occupied = grid['orbital_occupation'] > OCCUPIED_THRESHOLD

    print('\nTime of one evaluation of the energy and the potential (s), and its error '
          'against the reference (Ha)')
    print('%-6s %6s %9s %9s %8s %8s %8s %8s %10s %10s %10s'
          % ('method', 'cutoff', 'pairs', 'evaluated', 'time', 'real', 'recip.', 'one cell',
             'E/atom', 'occupied', 'empty'))
    rows = []
    for method, cutoff in runs:
        result = fastest(libraries, grid, blocks, method, cutoff, options.nfreq, workers,
                         options.repeat, options.short)
        energy_error = (result['energy'] - reference['energy']) / natoms
        occupied_error = np.nan
        empty_error = np.nan
        if with_orbitals:
            # First order: the error of the potential in each orbital
            dvrho = result['vrho'] - reference['vrho']
            dvgamma = result['vgamma'] - reference['vgamma']
            orbital = (np.dot(grid['orbital_density'], dvrho)
                       + np.dot(grid['orbital_gamma'], dvgamma))
            occupied_error = abs(orbital[occupied]).max()
            empty_error = abs(orbital[~occupied]).max()
        print('%-6s %6.1f %9.2e %9.2e %8.2f %8.2f %8.2f %8.2f %10.1e %10.1e %10.1e'
              % (method, cutoff, result['pairs_inside'], result['pairs_visited'],
                 result['time'], result['time_real'], result['time_reciprocal'],
                 result['time_moments'], energy_error, occupied_error, empty_error),
              flush=True)
        rows.append([float(method == 'split'), cutoff, result['pairs_inside'],
                     result['pairs_visited'], result['time'], result['time_real'],
                     result['time_reciprocal'], result['time_moments'], energy_error,
                     occupied_error, empty_error])
    print('pairs: closer than the cutoff; evaluated: pairs the real-space routine computed')
    print('real: real-space sums; recip.: model over the whole lattice; one cell: sums for '
          'c^2 and its derivative')
    print('E/atom: pair energy per atom; occupied, empty: largest first-order error of an '
          'orbital energy')

    output = options.output
    if output is None:
        output = os.path.splitext(args[0])[0] + '_time.npz'
    np.savez(output, system=grid['system'], natoms=natoms, npoints=npoints,
             volume=grid['volume'], mesh=np.array(grid['mesh']), rows=np.array(rows),
             reference_cutoff=options.reference, reference_energy=reference['energy'],
             reference_time=reference['time'], reference_c2=reference['c2'],
             nfreq=options.nfreq, workers=workers, block_length=options.block_length,
             nlc_pars=np.array([options.b, options.C]))
    print('\nwrote', output)


if __name__ == '__main__':
    main()
