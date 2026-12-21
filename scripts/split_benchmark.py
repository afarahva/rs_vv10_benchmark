"""Periodic VV10: which real-space cutoff does the long-range / short-range split need?

The VV10 pair energy of a periodic system is

    E = 1/2 sum_ij sum_L q_i q_j Phi(|r_j + L - r_i|),   Phi = -3/2 / [g g' (g + g')],

with g = w0 R^2 + kappa and q the density times the grid weight. The split writes
Phi = (Phi - Phi_LR) + Phi_LR with the model

    Phi_LR = -3/2 / [w0 w0' (w0 + w0') (R^2 + c^2)^3].

Phi_LR is summed over the whole lattice in reciprocal space and Phi - Phi_LR in real
space up to a cutoff. This script measures the error of that as a function of the
cutoff, against a plain real-space lattice sum of Phi:

  1. every pair up to --rmax is evaluated once and sorted by its distance, for Phi
     and (up to --model-rmax) for Phi_LR with several c^2, which gives both sums at
     every cutoff;
  2. the reference is the plain sum up to --rmax plus the contribution of the pairs
     beyond it, for which the far lattice is replaced by a continuum;
  3. the reciprocal-space sum of Phi_LR is checked against its real-space sum.

The input is a file written by make_density.py.

    gcc -O3 -march=native -fopenmp -shared -fPIC pair_sums.c -o libpair_sums.so -lm
    python split_benchmark.py diamond.npz --rmax 200
"""
import ctypes
import os
import time
from optparse import OptionParser

import numpy as np

DENSITY_THRESHOLD = 1e-8
TAIL_NODES = 16
CHECK_FRACTIONS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CUTOFFS = (4., 6., 8., 10., 12., 14., 16., 18., 20., 25., 30., 35., 40., 50., 60., 80.)
TOLERANCES = (1e-5, 1e-6, 1e-7, 1e-8)


def pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)


def vv10_local(n, gamma, nlc_pars):
    """w0 and kappa of VV10 on the grid."""
    b, c = nlc_pars
    w0 = np.sqrt(c * gamma**2 / n**4 + 4. * np.pi / 3. * n)
    kappa = b * 1.5 * np.pi * (9. * np.pi)**(-1. / 6.) * n**(1. / 6.)
    return w0, kappa


def grid_coordinates(lattice, mesh):
    """Points (i/n1) a1 + (j/n2) a2 + (k/n3) a3, the last index running fastest."""
    f1 = np.arange(mesh[0]) / mesh[0]
    f2 = np.arange(mesh[1]) / mesh[1]
    f3 = np.arange(mesh[2]) / mesh[2]
    g1, g2, g3 = np.meshgrid(f1, f2, f3, indexing='ij')
    fractional = np.column_stack([g1.ravel(), g2.ravel(), g3.ravel()])
    return np.dot(fractional, lattice)


def lattice_shifts(lattice, reach):
    """Lattice vectors shorter than reach. Only one of L and -L is returned; it
    counts twice, the zero vector once."""
    reciprocal = 2. * np.pi * np.linalg.inv(lattice).T
    ranges = []
    for axis in range(3):
        nmax = int(np.ceil(reach * np.linalg.norm(reciprocal[axis]) / (2. * np.pi)))
        ranges.append(np.arange(-nmax, nmax + 1))
    n1, n2, n3 = np.meshgrid(ranges[0], ranges[1], ranges[2], indexing='ij')
    n1 = n1.ravel()
    n2 = n2.ravel()
    n3 = n3.ravel()

    positive = (n1 > 0) | ((n1 == 0) & (n2 > 0)) | ((n1 == 0) & (n2 == 0) & (n3 > 0))
    zero = (n1 == 0) & (n2 == 0) & (n3 == 0)
    keep = positive | zero
    indices = np.column_stack([n1[keep], n2[keep], n3[keep]])
    shifts = np.dot(indices, lattice)
    factors = np.where(zero[keep], 1., 2.)

    in_reach = np.linalg.norm(shifts, axis=1) < reach
    return np.ascontiguousarray(shifts[in_reach]), np.ascontiguousarray(factors[in_reach])


def unit_interval_quadrature(npoints):
    """Gauss-Legendre points and weights on (0, 1)."""
    x, w = np.polynomial.legendre.leggauss(npoints)
    return np.ascontiguousarray(0.5 * (x + 1.)), np.ascontiguousarray(0.5 * w)


def model_tail(moment0, c_squared, radius, nodes, node_weights):
    """sum_ij q_i q_j times the integral of Phi_LR over R > radius."""
    u = nodes / radius
    integrand = u**2 / (1. + c_squared * u**2)**3
    return moment0 * 4. * np.pi * np.dot(node_weights, integrand) / radius


def long_range_reciprocal(lattice, mesh, mask, n, w0, c_squared, nfreq):
    """1/2 sum_ij sum_L q_i q_j Phi_LR over the whole lattice, in reciprocal space.

    1/[w0 w0' (w0 + w0')] = (2/pi) int_0^inf dxi 1/(w0^2 + xi^2) 1/(w0'^2 + xi^2), and the
    Fourier transform of 1/(R^2 + c^2)^3 is pi^2 (1 + c G) exp(-c G) / (4 c^3).
    """
    c = np.sqrt(c_squared)
    volume = abs(np.linalg.det(lattice))
    dv = volume / np.prod(mesh)

    reciprocal = 2. * np.pi * np.linalg.inv(lattice).T
    m1 = np.fft.fftfreq(mesh[0], 1. / mesh[0])
    m2 = np.fft.fftfreq(mesh[1], 1. / mesh[1])
    m3 = np.fft.fftfreq(mesh[2], 1. / mesh[2])
    g1, g2, g3 = np.meshgrid(m1, m2, m3, indexing='ij')
    integers = np.column_stack([g1.ravel(), g2.ravel(), g3.ravel()])
    gnorm = np.linalg.norm(np.dot(integers, reciprocal), axis=1)
    kernel = np.pi**2 * (1. + c * gnorm) * np.exp(-c * gnorm) / (4. * c**3)

    # Gauss-Legendre points mapped from (-1, 1) to (0, inf)
    x, wx = np.polynomial.legendre.leggauss(nfreq)
    scale = np.median(w0)
    frequencies = scale * (1. + x) / (1. - x)
    frequency_weights = wx * 2. * scale / (1. - x)**2

    energy = 0.
    for frequency, weight in zip(frequencies, frequency_weights):
        one_point = np.zeros(np.prod(mesh))
        one_point[mask] = n / (w0**2 + frequency**2)
        transform = np.fft.fftn(one_point.reshape(mesh)).ravel() * dv
        energy += weight * np.dot(abs(transform)**2, kernel) / volume
    return 0.5 * (-3. / np.pi) * energy


def cutoff_for_tolerance(radii, errors, tolerance):
    """Smallest radius from which on |error| stays below the tolerance."""
    answer = None
    for index in range(len(radii) - 1, -1, -1):
        if abs(errors[index]) >= tolerance:
            break
        answer = radii[index]
    return answer


def main():
    parser = OptionParser(usage=__doc__)
    parser.add_option('--rmax', type='float', default=200.,
                      help='range of the plain real-space sum in bohr [%default]')
    parser.add_option('--model-rmax', type='float', default=80.,
                      help='range of the real-space sum of the model in bohr [%default]')
    parser.add_option('--bin-width', type='float', default=0.25,
                      help='resolution of the pair distances in bohr [%default]')
    parser.add_option('--c2', default='5,10,15,20,30',
                      help='values of c^2 in bohr^2; the optimal value is added [%default]')
    parser.add_option('--nfreq', type='int', default=64,
                      help='frequencies of the reciprocal-space sum [%default]')
    parser.add_option('--b', type='float', default=6.0, help='VV10 b [%default]')
    parser.add_option('--C', type='float', default=0.01, help='VV10 C [%default]')
    parser.add_option('--library', default=None, help='path of libpair_sums.so')
    parser.add_option('--output', default=None, help='file for the sums [<input>_sums.npz]')
    options, args = parser.parse_args()
    if len(args) != 1:
        parser.error('give the density file written by make_density.py')

    library = options.library
    if library is None:
        library = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libpair_sums.so')
    libpair = ctypes.CDLL(library)

    data = np.load(args[0])
    system = str(data['system'])
    lattice = data['lattice']
    mesh = [int(m) for m in data['mesh']]
    natoms = int(data['natoms'])
    volume = abs(np.linalg.det(lattice))
    dv = volume / np.prod(mesh)

    mask = data['density'] >= DENSITY_THRESHOLD
    n = np.ascontiguousarray(data['density'][mask])
    gamma = data['gamma'][mask]
    w0, kappa = vv10_local(n, gamma, (options.b, options.C))
    w0 = np.ascontiguousarray(w0)
    kappa = np.ascontiguousarray(kappa)
    q = np.ascontiguousarray(n * dv)
    coords = grid_coordinates(lattice, mesh)[mask]
    x = np.ascontiguousarray(coords[:, 0])
    y = np.ascontiguousarray(coords[:, 1])
    z = np.ascontiguousarray(coords[:, 2])
    npoints = n.size

    centre = np.ascontiguousarray(0.5 * (coords.min(axis=0) + coords.max(axis=0)))
    radius = np.linalg.norm(coords - centre, axis=1).max()

    nbins = int(round(options.rmax / options.bin_width))
    rmax = nbins * options.bin_width
    edges = options.bin_width * np.arange(1, nbins + 1)
    model_nbins = int(round(min(options.model_rmax, rmax) / options.bin_width))
    model_rmax = model_nbins * options.bin_width

    print('%s: %d atoms, cell volume %.2f bohr^3, %d of %d grid points with density above %.0e'
          % (system, natoms, volume, npoints, np.prod(mesh), DENSITY_THRESHOLD))
    print('VV10 b = %.2f, C = %.4f; pairs up to %.1f bohr (model: %.1f bohr) in bins of '
          '%.2f bohr' % (options.b, options.C, rmax, model_rmax, options.bin_width))

    # Pairs beyond a radius in the continuum approximation, and the moments of the tail
    nodes, node_weights = unit_interval_quadrature(TAIL_NODES)
    check_radii = []
    for fraction in CHECK_FRACTIONS:
        check_radii.append(options.bin_width * round(fraction * rmax / options.bin_width))
    check_radii = np.array(check_radii)
    tails = np.zeros(check_radii.size)
    moments = np.zeros(2)
    start = time.time()
    libpair.continuum_tails(pointer(tails), pointer(moments), pointer(q), pointer(w0),
                            pointer(kappa), ctypes.c_int(npoints), pointer(check_radii),
                            ctypes.c_int(check_radii.size), pointer(nodes),
                            pointer(node_weights), ctypes.c_int(TAIL_NODES))
    time_tails = time.time() - start
    tail_energies = tails / (2. * volume)

    # The R^-8 term of Phi - Phi_LR cancels on average for this c^2
    c2_optimal = moments[1] / (3. * moments[0])
    c2_values = [float(value) for value in options.c2.split(',')]
    c2_values.append(c2_optimal)
    c2_values = np.array(c2_values)
    nc2 = c2_values.size
    weight = q / q.sum()
    ratio = kappa / w0
    print('kappa/w0 (bohr^2): density-weighted mean %.2f, 10th-90th percentile %.2f - %.2f'
          % (np.dot(ratio, weight), np.percentile(ratio, 10), np.percentile(ratio, 90)))
    print('optimal c^2 = %.3f bohr^2   (tails: %.1f s)' % (c2_optimal, time_tails))

    shifts, shift_factors = lattice_shifts(lattice, rmax + 2. * radius)
    hist_full = np.zeros(nbins + 1)
    hist_model = np.zeros((nc2, nbins + 1))
    start = time.time()
    libpair.binned_pair_sums(pointer(hist_full), pointer(hist_model),
                             pointer(x), pointer(y), pointer(z),
                             pointer(q), pointer(w0), pointer(kappa), ctypes.c_int(npoints),
                             pointer(shifts), pointer(shift_factors),
                             ctypes.c_int(shifts.shape[0]),
                             pointer(c2_values), ctypes.c_int(nc2),
                             ctypes.c_double(options.bin_width), ctypes.c_int(nbins),
                             ctypes.c_int(model_nbins), pointer(centre), ctypes.c_double(radius))
    time_pairs = time.time() - start
    print('pair sums over %d lattice vectors: %.1f s' % (shifts.shape[0], time_pairs))

    # Energies of the pairs closer than each bin edge
    plain = 0.5 * np.cumsum(hist_full[:nbins])
    model = 0.5 * np.cumsum(hist_model[:, :model_nbins], axis=1)

    print('\n1. Reference: plain real-space sum (Ha per cell)')
    print('   %10s %20s %20s' % ('R (bohr)', 'sum up to R', 'with pairs beyond R'))
    corrected = []
    for radius_check, tail_energy in zip(check_radii, tail_energies):
        index = int(round(radius_check / options.bin_width)) - 1
        corrected.append(plain[index] + tail_energy)
        print('   %10.2f %20.12f %20.12f' % (radius_check, plain[index], corrected[-1]))
    corrected = np.array(corrected)
    reference = corrected[-1]
    print('   reference %.12f Ha; the corrected values differ from it by at most %.1e Ha'
          % (reference, abs(corrected - reference).max()))
    print('   plain sum at %.0f bohr without the correction: off by %.1e Ha'
          % (rmax, plain[-1] - reference))

    print('\n2. Long-range model: reciprocal-space sum against its real-space sum up to %.0f '
          'bohr\n   plus the pairs beyond (Ha per cell)' % model_rmax)
    print('   %10s %20s %20s %12s %12s' % ('c^2', 'reciprocal', 'real space', 'difference',
                                           '2x freq.'))
    reciprocal = np.zeros(nc2)
    for m in range(nc2):
        reciprocal[m] = long_range_reciprocal(lattice, mesh, mask, n, w0, c2_values[m],
                                              options.nfreq)
        doubled = long_range_reciprocal(lattice, mesh, mask, n, w0, c2_values[m],
                                        2 * options.nfreq)
        tail = model_tail(moments[0], c2_values[m], model_rmax, nodes, node_weights)
        tail = tail / (2. * volume)
        real_space = model[m, -1] + tail
        print('   %10.3f %20.12f %20.12f %12.1e %12.1e'
              % (c2_values[m], reciprocal[m], real_space, reciprocal[m] - real_space,
                 doubled - reciprocal[m]))

    # split[m, k]: reciprocal-space model plus the real-space remainder up to edge k
    split = reciprocal[:, None] + plain[None, :model_nbins] - model
    plain_error = plain - reference
    split_error = split - reference

    print('\n3. Error against the reference (Ha per cell) as a function of the real-space cutoff')
    header = '   %8s %11s' % ('cutoff', 'plain')
    for m in range(nc2):
        header += ' %11s' % ('c2=%.2f' % c2_values[m])
    print(header)
    for cutoff in CUTOFFS:
        if cutoff > model_rmax:
            continue
        index = int(round(cutoff / options.bin_width)) - 1
        line = '   %8.1f %11.1e' % (cutoff, plain_error[index])
        for m in range(nc2):
            line += ' %11.1e' % split_error[m, index]
        print(line)

    print('\n4. Cutoff (bohr) from which on the error stays below a tolerance per atom')
    print(header.replace('cutoff', 'Ha/atom'))
    for tolerance in TOLERANCES:
        line = '   %8.0e' % tolerance
        columns = [plain_error]
        for m in range(nc2):
            columns.append(split_error[m])
        for errors in columns:
            cutoff = cutoff_for_tolerance(edges[:errors.size], errors / natoms, tolerance)
            if cutoff is None:
                line += ' %11s' % ('>%.0f' % edges[errors.size - 1])
            else:
                line += ' %11.2f' % cutoff
        print(line)

    output = options.output
    if output is None:
        output = os.path.splitext(args[0])[0] + '_sums.npz'
    np.savez(output, system=system, natoms=natoms, volume=volume, edges=edges,
             hist_full=hist_full, hist_model=hist_model, model_nbins=model_nbins,
             c2_values=c2_values,
             reciprocal=reciprocal, reference=reference, check_radii=check_radii,
             tail_energies=tail_energies, moments=moments,
             nlc_pars=np.array([options.b, options.C]))
    print('\nwrote', output)


if __name__ == '__main__':
    main()
