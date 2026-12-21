"""Periodic VV10: how accurate is the potential of the long-range / short-range split?

split_benchmark.py measures the error of the split energy as a function of the
real-space cutoff. This script does the same for the potential, the derivative of
the energy with respect to the density n and to gamma = |grad n|^2 at every grid
point. The potential of VV10 needs three sums over the pairs at each point i,

    F_i = sum_j q_j / [g_i g_j (g_i + g_j)]
    U_i = sum_j q_j / [g_i g_j (g_i + g_j)] [1/g_i + 1/(g_i + g_j)]
    W_i = the same as U_i with an extra factor R^2,

with g = w0 R^2 + kappa and q the density times the grid weight:

    vrho   = beta - 3/2 F + 3/2 (U n dkappa/dn + W n dw0/dn)
    vgamma = 3/2 W n dw0/dgamma

  1. the three sums are evaluated for every pair up to --rmax and sorted by the pair
     distance, and likewise (up to --model-rmax) the sums of the long-range model
     Phi_LR = -3/2 / [w0 w0' (w0 + w0') (R^2 + c^2)^3], so that the potential of the
     plain sum and of the split is known at every cutoff;
  2. the reference is the plain sum up to --rmax plus the pairs beyond it, for which
     the far lattice is replaced by a continuum;
  3. the model's sums over the whole lattice come from reciprocal space and are
     checked against real space.

The damping parameter c^2 is either a fixed number or derived from the density (the
value for which the leading term of Phi - Phi_LR cancels on average). The derived
value is tested twice: held fixed when the energy is differentiated ("frozen"), and
differentiated along with the rest ("+dc2").

The error of the potential is reported through the orbital energies: to first order
an error dv of the potential shifts the energy of an orbital by <orbital|dv|orbital>.
The orbital densities come from make_density.py.

    gcc -O3 -march=native -fopenmp -shared -fPIC pair_sums.c -o libpair_sums.so -lm
    python potential_benchmark.py diamond.npz --rmax 150
"""
import ctypes
import os
import time
from optparse import OptionParser

import numpy as np

from split_benchmark import DENSITY_THRESHOLD, TAIL_NODES, pointer
from split_benchmark import grid_coordinates, lattice_shifts, unit_interval_quadrature
from split_benchmark import cutoff_for_tolerance

CHECK_FRACTIONS = (0.6, 0.8, 1.0)
CUTOFFS = (6., 8., 10., 12., 14., 16., 18., 20., 25., 30., 40., 50., 60., 80.)
ENERGY_TOLERANCES = (1e-6, 1e-7)
ORBITAL_TOLERANCES = (1e-5, 1e-6, 1e-7)


def vv10_local(n, gamma, nlc_pars):
    """w0 and kappa of VV10 on the grid, and n dw0/dn, n dw0/dgamma, n dkappa/dn."""
    b, c = nlc_pars
    gradient_term = c * gamma**2 / n**4
    w0 = np.sqrt(gradient_term + 4. * np.pi / 3. * n)
    kappa = b * 1.5 * np.pi * (9. * np.pi)**(-1. / 6.) * n**(1. / 6.)
    dw0_dn = (2. * np.pi / 3. * n - 2. * gradient_term) / w0
    dw0_dgamma = c * gamma / (n**3 * w0)
    dkappa_dn = kappa / 6.
    return w0, kappa, dw0_dn, dw0_dgamma, dkappa_dn


def all_lattice_shifts(lattice, reach):
    """Lattice vectors shorter than reach, L and -L both."""
    half, factors = lattice_shifts(lattice, reach)
    nonzero = half[factors == 2.]
    return np.ascontiguousarray(np.vstack([half, -nonzero]))


def potential_from_sums(f, u, w, dw0_dn, dw0_dgamma, dkappa_dn):
    """vrho (without beta) and vgamma from the three sums. The sums have one row per
    grid point and one column per cutoff."""
    vrho = -1.5 * f + 1.5 * (u * dkappa_dn[:, None] + w * dw0_dn[:, None])
    vgamma = 1.5 * w * dw0_dgamma[:, None]
    return vrho, vgamma


def model_reciprocal(lattice, mesh, mask, n, w0, c_squared, nfreq):
    """Sums of the model over the whole lattice at every point, in reciprocal space:

        a_i = sum_j p_ij / (R^2 + c^2)^3
        b_i = sum_j p_ij [1/w0_i + 1/(w0_i + w0_j)] / (R^2 + c^2)^3
        d_i = sum_j p_ij / (R^2 + c^2)^4

    with p_ij = q_j / [w0_i w0_j (w0_i + w0_j)]
              = (2/pi) int_0^inf dxi q_j / [(w0_i^2 + xi^2) (w0_j^2 + xi^2)].
    b_i is minus the derivative of a_i with respect to w0_i. The Fourier transforms
    of 1/(R^2 + c^2)^3 and 1/(R^2 + c^2)^4 are pi^2 (1 + c G) exp(-c G) / (4 c^3) and
    pi^2 (3 + 3 c G + c^2 G^2) exp(-c G) / (24 c^5).
    """
    c = np.sqrt(c_squared)
    reciprocal = 2. * np.pi * np.linalg.inv(lattice).T
    m1 = np.fft.fftfreq(mesh[0], 1. / mesh[0])
    m2 = np.fft.fftfreq(mesh[1], 1. / mesh[1])
    m3 = np.fft.fftfreq(mesh[2], 1. / mesh[2])
    g1, g2, g3 = np.meshgrid(m1, m2, m3, indexing='ij')
    integers = np.column_stack([g1.ravel(), g2.ravel(), g3.ravel()])
    gnorm = np.linalg.norm(np.dot(integers, reciprocal), axis=1).reshape(mesh)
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
    for frequency, weight in zip(frequencies, frequency_weights):
        denominator = w0**2 + frequency**2
        one_point = np.zeros(np.prod(mesh))
        one_point[mask] = n / denominator
        transform = np.fft.fftn(one_point.reshape(mesh))
        # sum_j q_j / (w0_j^2 + xi^2) times the lattice sum of the kernel, at every point
        field_cube = np.fft.ifftn(transform * kernel_cube).real.ravel()[mask]
        field_fourth = np.fft.ifftn(transform * kernel_fourth).real.ravel()[mask]
        a += weight * field_cube / denominator
        b += weight * field_cube * 2. * w0 / denominator**2
        d += weight * field_fourth / denominator
    factor = 2. / np.pi
    return factor * a, factor * b, factor * d


def damping_derivative(moments, q, c_squared, dw0_dn, dw0_dgamma, dkappa_dn):
    """Derivative of the density-derived c^2 with respect to the density (to be added
    to vrho) and to gamma (to vgamma) at every grid point, per unit of dE/dc^2.

    c^2 = N / (3 D) with D = sum_ij q_i q_j p'_ij and N = sum_ij q_i q_j p'_ij h_ij,
    p'_ij = 1 / [w0_i w0_j (w0_i + w0_j)]; see point_moments in pair_sums.c.
    """
    m0 = moments[:, 0]
    m1 = moments[:, 1]
    m2 = moments[:, 2]
    m3 = moments[:, 3]
    m4 = moments[:, 4]
    denominator = 3. * np.dot(q, m0)
    direct = 2. * m1 - 6. * c_squared * m0
    through_w0 = -2. * (m3 + m4) + 6. * c_squared * m2
    through_kappa = 2. * m2
    c2_rho = (direct + through_w0 * dw0_dn + through_kappa * dkappa_dn) / denominator
    c2_gamma = through_w0 * dw0_dgamma / denominator
    return c2_rho, c2_gamma


def split_sums(full, model, reciprocal):
    """The three sums of the split at every cutoff: the kernel up to the cutoff, minus
    the model up to the cutoff, plus the model over the whole lattice. The model has
    no kappa, so the second sum is that of the kernel alone.
    full[i, t, k] and model[i, t, k] belong to one c^2, reciprocal[i, t] likewise."""
    ncutoffs = model.shape[2]
    sums = full[:, :, :ncutoffs].copy()
    sums[:, 0] += reciprocal[:, 0][:, None] - model[:, 0]
    sums[:, 2] += reciprocal[:, 1][:, None] - model[:, 1]
    return sums


def split_energy_slope(q, model, reciprocal):
    """dE/dc^2 of the split energy per cell at every cutoff."""
    remainder = reciprocal[:, 2][:, None] - model[:, 2]
    return 2.25 * np.dot(q, remainder)


def grid_from_density(lattice, mesh, density, gamma, nlc_pars):
    """Grid points with a density above the threshold and what VV10 needs on them.
    density and gamma are given on the whole uniform grid of the cell."""
    grid = {}
    grid['lattice'] = lattice
    grid['mesh'] = [int(m) for m in mesh]
    grid['volume'] = abs(np.linalg.det(lattice))
    grid['dv'] = grid['volume'] / np.prod(grid['mesh'])

    mask = density >= DENSITY_THRESHOLD
    n = np.ascontiguousarray(density[mask])
    masked_gamma = np.ascontiguousarray(gamma[mask])
    w0, kappa, dw0_dn, dw0_dgamma, dkappa_dn = vv10_local(n, masked_gamma, nlc_pars)
    grid['mask'] = mask
    grid['n'] = n
    grid['gamma'] = masked_gamma
    grid['w0'] = np.ascontiguousarray(w0)
    grid['kappa'] = np.ascontiguousarray(kappa)
    grid['dw0_dn'] = dw0_dn
    grid['dw0_dgamma'] = dw0_dgamma
    grid['dkappa_dn'] = dkappa_dn
    grid['q'] = np.ascontiguousarray(n * grid['dv'])

    coords = grid_coordinates(lattice, grid['mesh'])[mask]
    grid['x'] = np.ascontiguousarray(coords[:, 0])
    grid['y'] = np.ascontiguousarray(coords[:, 1])
    grid['z'] = np.ascontiguousarray(coords[:, 2])
    grid['centre'] = np.ascontiguousarray(0.5 * (coords.min(axis=0) + coords.max(axis=0)))
    grid['radius'] = np.linalg.norm(coords - grid['centre'], axis=1).max()
    return grid


def load_grid(filename, nlc_pars):
    """The grid of grid_from_density for a file of make_density.py, with the orbital
    densities if the file has them."""
    data = np.load(filename)
    grid = grid_from_density(data['lattice'], data['mesh'], data['density'], data['gamma'],
                             nlc_pars)
    grid['system'] = str(data['system'])
    grid['natoms'] = int(data['natoms'])
    mask = grid['mask']

    # Orbital densities times the grid weight, for <orbital|dv|orbital>
    if 'orbital_density' in data:
        grid['orbital_density'] = data['orbital_density'][:, mask].astype(float) * grid['dv']
        grid['orbital_gamma'] = data['orbital_gamma'][:, mask].astype(float) * grid['dv']
        grid['orbital_energy'] = data['orbital_energy']
        grid['orbital_occupation'] = data['orbital_occupation']
    return grid


def point_moments(libpair, grid):
    """The five sums of point_moments in pair_sums.c, one row per grid point."""
    npoints = grid['n'].size
    moments = np.zeros((npoints, 5))
    libpair.point_moments(pointer(moments), pointer(grid['q']), pointer(grid['w0']),
                          pointer(grid['kappa']), ctypes.c_int(npoints))
    return moments


def binned_point_sums(libpair, grid, shifts, c2_values, bin_width, nbins, model_nbins):
    """Sums of binned_point_sums in pair_sums.c, added up along the pair distance:
    full[i, t, k] and model[i, m, t, k] hold the pairs closer than (k + 1) bin_width."""
    npoints = grid['n'].size
    nc2 = c2_values.size
    full = np.zeros((npoints, 3, nbins + 1))
    model = np.zeros((npoints, nc2, 3, model_nbins + 1))
    libpair.binned_point_sums(pointer(full), pointer(model),
                              pointer(grid['x']), pointer(grid['y']), pointer(grid['z']),
                              pointer(grid['q']), pointer(grid['w0']), pointer(grid['kappa']),
                              ctypes.c_int(npoints), pointer(shifts),
                              ctypes.c_int(shifts.shape[0]),
                              pointer(c2_values), ctypes.c_int(nc2),
                              ctypes.c_double(bin_width), ctypes.c_int(nbins),
                              ctypes.c_int(model_nbins), pointer(grid['centre']),
                              ctypes.c_double(grid['radius']))
    np.cumsum(full, axis=2, out=full)
    np.cumsum(model, axis=3, out=model)
    return full[:, :, :nbins], model[:, :, :, :model_nbins]


def point_tails(libpair, grid, radii, nodes, node_weights):
    """Pairs beyond each radius in the continuum approximation: tails[i, t, r]."""
    npoints = grid['n'].size
    radii = np.ascontiguousarray(radii, dtype=float)
    tails = np.zeros((npoints, 3, radii.size))
    libpair.point_tails(pointer(tails), pointer(grid['q']), pointer(grid['w0']),
                        pointer(grid['kappa']), ctypes.c_int(npoints), pointer(radii),
                        ctypes.c_int(radii.size), pointer(nodes), pointer(node_weights),
                        ctypes.c_int(nodes.size))
    return tails / grid['volume']


def model_tail_factors(c_squared, radius, nodes, node_weights):
    """Integrals of 1/(R^2 + c^2)^3 and 1/(R^2 + c^2)^4 over R > radius."""
    u = nodes / radius
    cube = 4. * np.pi * np.dot(node_weights, u**2 / (1. + c_squared * u**2)**3) / radius
    fourth = 4. * np.pi * np.dot(node_weights, u**4 / (1. + c_squared * u**2)**4) / radius
    return cube, fourth


def print_table(title, cutoffs, edges, labels, columns, scale=1.):
    """One row per cutoff, one column per method."""
    print('\n' + title)
    header = '   %8s' % 'cutoff'
    for label in labels:
        header += ' %11s' % label
    print(header)
    for cutoff in cutoffs:
        if cutoff > edges[-1]:
            continue
        index = int(round(cutoff / edges[0])) - 1
        line = '   %8.1f' % cutoff
        for column in columns:
            line += ' %11.1e' % (column[index] * scale)
        print(line)


def print_cutoffs(title, tolerances, edges, labels, columns, scale=1.):
    """Smallest cutoff from which on each column stays below each tolerance."""
    print('\n' + title)
    header = '   %8s' % 'tol.'
    for label in labels:
        header += ' %11s' % label
    print(header)
    for tolerance in tolerances:
        line = '   %8.0e' % tolerance
        for column in columns:
            cutoff = cutoff_for_tolerance(edges, column * scale, tolerance)
            if cutoff is None:
                line += ' %11s' % ('>%.0f' % edges[-1])
            else:
                line += ' %11.1f' % cutoff
        print(line)


def main():
    parser = OptionParser(usage=__doc__)
    parser.add_option('--rmax', type='float', default=150.,
                      help='range of the plain real-space sum in bohr [%default]')
    parser.add_option('--model-rmax', type='float', default=80.,
                      help='range of the real-space sum of the model in bohr [%default]')
    parser.add_option('--bin-width', type='float', default=0.5,
                      help='resolution of the pair distances in bohr [%default]')
    parser.add_option('--c2', default='15,30',
                      help='fixed values of c^2 in bohr^2; the density-derived value '
                           'is added [%default]')
    parser.add_option('--nfreq', type='int', default=64,
                      help='frequencies of the reciprocal-space sum [%default]')
    parser.add_option('--b', type='float', default=6.0, help='VV10 b [%default]')
    parser.add_option('--C', type='float', default=0.01, help='VV10 C [%default]')
    parser.add_option('--library', default=None, help='path of libpair_sums.so')
    parser.add_option('--output', default=None,
                      help='file for the errors [<input>_potential.npz]')
    options, args = parser.parse_args()
    if len(args) != 1:
        parser.error('give the density file written by make_density.py')

    library = options.library
    if library is None:
        library = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libpair_sums.so')
    libpair = ctypes.CDLL(library)

    grid = load_grid(args[0], (options.b, options.C))
    if 'orbital_density' not in grid:
        parser.error('the density file has no orbital densities; rerun make_density.py')
    q = grid['q']
    volume = grid['volume']
    natoms = grid['natoms']
    npoints = q.size
    norbitals = grid['orbital_density'].shape[0]
    derivatives = (grid['dw0_dn'], grid['dw0_dgamma'], grid['dkappa_dn'])

    bin_width = options.bin_width
    nbins = int(round(options.rmax / bin_width))
    rmax = nbins * bin_width
    model_nbins = int(round(min(options.model_rmax, rmax) / bin_width))
    model_rmax = model_nbins * bin_width
    edges = bin_width * np.arange(1, model_nbins + 1)

    print('%s: %d atoms, cell volume %.2f bohr^3, %d of %d grid points with density above %.0e'
          % (grid['system'], natoms, volume, npoints, np.prod(grid['mesh']), DENSITY_THRESHOLD))
    print('VV10 b = %.2f, C = %.4f; pairs up to %.1f bohr (model: %.1f bohr) in bins of '
          '%.2f bohr; %d orbitals' % (options.b, options.C, rmax, model_rmax, bin_width,
                                      norbitals))

    # Density-derived c^2: the R^-8 term of Phi - Phi_LR cancels on average
    moments = point_moments(libpair, grid)
    c2_derived = np.dot(q, moments[:, 1]) / (3. * np.dot(q, moments[:, 0]))
    c2_values = [float(value) for value in options.c2.split(',')]
    c2_values.append(c2_derived)
    c2_values = np.array(c2_values)
    nc2 = c2_values.size
    derived = nc2 - 1
    c2_rho, c2_gamma = damping_derivative(moments, q, c2_derived, *derivatives)
    print('density-derived c^2 = %.3f bohr^2' % c2_derived)

    shifts = all_lattice_shifts(grid['lattice'], rmax + 2. * grid['radius'])
    start = time.time()
    full, model = binned_point_sums(libpair, grid, shifts, c2_values, bin_width, nbins,
                                    model_nbins)
    print('pair sums over %d lattice vectors: %.1f s' % (shifts.shape[0], time.time() - start))

    nodes, node_weights = unit_interval_quadrature(TAIL_NODES)
    check_radii = []
    for fraction in CHECK_FRACTIONS:
        check_radii.append(bin_width * round(fraction * rmax / bin_width))
    check_radii = np.array(check_radii)
    start = time.time()
    tails = point_tails(libpair, grid, check_radii, nodes, node_weights)
    print('continuum tails: %.1f s' % (time.time() - start))

    # 1. Reference: plain sum to rmax plus the pairs beyond it
    corrected = []
    for r, radius in enumerate(check_radii):
        index = int(round(radius / bin_width)) - 1
        corrected.append(full[:, :, index] + tails[:, :, r])
    reference = corrected[-1]
    reference_energy = np.dot(q, -0.75 * reference[:, 0])
    uncorrected_energy = np.dot(q, -0.75 * full[:, 0, nbins - 1])

    print('\n1. Reference: plain real-space sum plus the pairs beyond its range')
    print('   pair energy %.12f Ha per cell (sum up to %.0f bohr alone: off by %.1e)'
          % (reference_energy, rmax, uncorrected_energy - reference_energy))
    print('   change when the range is reduced:')
    print('   %10s %14s %16s %16s' % ('R (bohr)', 'energy (Ha)', 'max |dvrho| (Ha)',
                                      'max orbital (Ha)'))
    stability = []
    for r, radius in enumerate(check_radii[:-1]):
        difference = corrected[r] - reference
        vrho, vgamma = potential_from_sums(difference[:, 0:1], difference[:, 1:2],
                                           difference[:, 2:3], *derivatives)
        orbital = np.dot(grid['orbital_density'], vrho) + np.dot(grid['orbital_gamma'], vgamma)
        energy_change = np.dot(q, -0.75 * difference[:, 0])
        stability.append([energy_change, abs(vrho).max(), abs(orbital).max()])
        print('   %10.1f %14.1e %16.1e %16.1e' % (radius, energy_change, abs(vrho).max(),
                                                  abs(orbital).max()))
    stability = np.array(stability)

    # 2. Model over the whole lattice: reciprocal space against real space
    print('\n2. Long-range model over the whole lattice: reciprocal space against the '
          'real-space sum\n   up to %.0f bohr plus the pairs beyond; largest difference '
          'over the grid points (Ha)' % model_rmax)
    print('   %10s %12s %12s %14s %14s' % ('c^2', 'vrho', 'vgamma*gamma', '2x freq. vrho',
                                           'orbital'))
    reciprocal = np.zeros((nc2, npoints, 3))
    for m in range(nc2):
        a, b, d = model_reciprocal(grid['lattice'], grid['mesh'], grid['mask'], grid['n'],
                                   grid['w0'], c2_values[m], options.nfreq)
        reciprocal[m, :, 0] = a
        reciprocal[m, :, 1] = b
        reciprocal[m, :, 2] = d
        a2, b2, d2 = model_reciprocal(grid['lattice'], grid['mesh'], grid['mask'], grid['n'],
                                      grid['w0'], c2_values[m], 2 * options.nfreq)

        cube, fourth = model_tail_factors(c2_values[m], model_rmax, nodes, node_weights)
        real_a = model[:, m, 0, -1] + moments[:, 0] * cube / volume
        real_b = model[:, m, 1, -1] + moments[:, 2] * cube / volume
        zero = np.zeros((npoints, 1))
        vrho, vgamma = potential_from_sums((a - real_a)[:, None], zero,
                                           (b - real_b)[:, None], *derivatives)
        vrho2, vgamma2 = potential_from_sums((a2 - a)[:, None], zero, (b2 - b)[:, None],
                                             *derivatives)
        orbital = np.dot(grid['orbital_density'], vrho) + np.dot(grid['orbital_gamma'], vgamma)
        print('   %10.3f %12.1e %12.1e %14.1e %14.1e'
              % (c2_values[m], abs(vrho).max(), abs(vgamma[:, 0] * grid['gamma']).max(),
                 abs(vrho2).max(), abs(orbital).max()))

    # Errors of the three sums at every cutoff, for the plain sum and each split
    labels = ['plain']
    sum_errors = []
    sum_errors.append(full[:, :, :model_nbins] - reference[:, :, None])
    for m in range(nc2):
        if m == derived:
            labels.append('frozen')
        else:
            labels.append('c2=%g' % c2_values[m])
        split = split_sums(full, model[:, m], reciprocal[m])
        sum_errors.append(split - reference[:, :, None])
    labels.append('+dc2')

    # dE/dc^2 of the split with the derived c^2 at every cutoff
    energy_slope = split_energy_slope(q, model[:, derived], reciprocal[derived])

    nmethods = len(labels)
    energy_error = np.zeros((nmethods, model_nbins))
    orbital_error = np.zeros((nmethods, norbitals, model_nbins))
    vrho_rms = np.zeros((nmethods, model_nbins))
    weight = q / q.sum()
    for method in range(nmethods):
        with_derivative = (method == nmethods - 1)
        if with_derivative:
            errors = sum_errors[-1]
        else:
            errors = sum_errors[method]
        vrho, vgamma = potential_from_sums(errors[:, 0], errors[:, 1], errors[:, 2],
                                           *derivatives)
        if with_derivative:
            vrho = vrho + c2_rho[:, None] * energy_slope[None, :]
            vgamma = vgamma + c2_gamma[:, None] * energy_slope[None, :]
        energy_error[method] = np.dot(q, -0.75 * errors[:, 0])
        orbital_error[method] = (np.dot(grid['orbital_density'], vrho)
                                 + np.dot(grid['orbital_gamma'], vgamma))
        vrho_rms[method] = np.sqrt(np.dot(weight, vrho**2))

    largest = abs(orbital_error).max(axis=1)
    spread = orbital_error.max(axis=1) - orbital_error.min(axis=1)

    print('\n   Columns: plain = truncated real-space sum; c2=... = split with that c^2;\n'
          '   frozen = split with the density-derived c^2 = %.3f held fixed;\n'
          '   +dc2 = the same with the derivative of c^2 included in the potential'
          % c2_derived)
    print_table('3. Error of the pair energy (Ha per atom) against the real-space cutoff (bohr)',
                CUTOFFS, edges, labels, energy_error, 1. / natoms)
    print_table('4. Largest error of an orbital energy (Ha), first order in the error of '
                'the potential', CUTOFFS, edges, labels, largest)
    print_table('5. Largest error of a difference of two orbital energies (Ha)',
                CUTOFFS, edges, labels, spread)
    print_table('6. Density-weighted rms error of vrho (Ha)', CUTOFFS, edges, labels, vrho_rms)

    print_cutoffs('7. Cutoff (bohr) from which on the error of the pair energy per atom '
                  'stays below a tolerance (Ha)', ENERGY_TOLERANCES, edges, labels,
                  energy_error, 1. / natoms)
    print_cutoffs('8. Cutoff (bohr) from which on the largest error of an orbital energy '
                  'stays below a tolerance (Ha)', ORBITAL_TOLERANCES, edges, labels, largest)
    print_cutoffs('9. Cutoff (bohr) from which on the largest error of a difference of '
                  'orbital energies\n   stays below a tolerance (Ha)', ORBITAL_TOLERANCES,
                  edges, labels, spread)

    output = options.output
    if output is None:
        output = os.path.splitext(args[0])[0] + '_potential.npz'
    np.savez(output, system=grid['system'], natoms=natoms, volume=volume, edges=edges,
             labels=np.array(labels), c2_values=c2_values, energy_error=energy_error,
             orbital_error=orbital_error, vrho_rms=vrho_rms, energy_slope=energy_slope,
             reference_energy=reference_energy, check_radii=check_radii, stability=stability,
             orbital_energy=grid['orbital_energy'],
             orbital_occupation=grid['orbital_occupation'],
             nlc_pars=np.array([options.b, options.C]))
    print('\nwrote', output)


if __name__ == '__main__':
    main()
