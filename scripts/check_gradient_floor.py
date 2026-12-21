"""Where does the SCF gradient of smeared graphite stop falling?

The wB97X-V graphite runs of scf_split.py reach a stable energy, but the orbital
gradient that PySCF tests for convergence stays at 1.45e-6, above the threshold of
1e-6. This script runs stock PySCF on the same cell (the VV10 routine is not
replaced) until the gradient stops falling, and then takes the gradient apart:

  1. the gradient norm of every SCF cycle;
  2. the norm by pair of orbitals: both occupied, one occupied and one empty, both
     empty. With smearing PySCF counts every off-diagonal element of the Fock matrix
     in the orbital basis; without smearing only the occupied-empty pairs;
  3. the orbitals that carry it, with the length of their coefficient vectors, which
     is large for combinations of basis functions that are nearly linearly dependent;
  4. how far each part of the Fock matrix is from Hermitian, and the gradient that is
     left when the final Fock matrix is diagonalized once more.

    python check_gradient_floor.py --xc pbe
    python check_gradient_floor.py --xc wb97x-rv --sigma 0.01 --max-cycle 35
"""
from optparse import OptionParser

import numpy as np
import scipy.linalg
from pyscf.pbc import gto as pbcgto
from pyscf.pbc import dft as pbcdft
from pyscf.pbc import df as pbcdf
from pyscf.pbc import scf as pbcscf

import make_density

# An orbital with a smaller occupation counts as empty
OCCUPATION_THRESHOLD = 1e-6


def lower_triangle_squares(matrix):
    """|element|^2 of the strict lower triangle, zero elsewhere."""
    return np.tril(abs(matrix)**2, -1)


def main():
    parser = OptionParser(usage=__doc__)
    parser.add_option('--xc', default='pbe', help='functional [%default]')
    parser.add_option('--sigma', type='float', default=0.005,
                      help='width of the Fermi smearing in Ha [%default]')
    parser.add_option('--kmesh', default='6,6,2', help='k-point mesh [%default]')
    parser.add_option('--basis', default='gth-dzvp', help='basis set [%default]')
    parser.add_option('--max-cycle', type='int', default=80,
                      help='largest number of SCF cycles [%default]')
    parser.add_option('--conv-tol-grad', type='float', default=1e-9,
                      help='gradient threshold, far below the floor so that the SCF runs '
                           'into it [%default]')
    options, args = parser.parse_args()

    lattice, atoms, kmesh, sigma, pair_mesh = make_density.system_setup('graphite')
    kmesh = [int(value) for value in options.kmesh.split(',')]
    cell = pbcgto.M(atom=atoms, a=lattice, basis=options.basis, pseudo='gth-pbe',
                    ke_cutoff=100., verbose=4)
    kpts = cell.make_kpts(kmesh)
    nkpts = len(kpts)

    mf = pbcdft.KRKS(cell, kpts, xc=options.xc)
    mf.with_df = pbcdf.GDF(cell, kpts)
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = options.conv_tol_grad
    mf.max_cycle = options.max_cycle
    mf = pbcscf.addons.smearing_(mf, sigma=options.sigma, method='fermi')
    history = []

    def record_cycle(envs):
        history.append((envs['e_tot'], envs['norm_gorb']))
    mf.callback = record_cycle
    mf.kernel()

    print('\ngraphite, stock PySCF, %s, k-points %s, smearing %g Ha, converged %s'
          % (options.xc, kmesh, options.sigma, mf.converged))
    print('\n1. SCF history')
    print('   %5s %20s %10s' % ('cycle', 'energy (Ha)', 'gradient'))
    for cycle in range(len(history)):
        energy, gradient = history[cycle]
        print('   %5d %20.12f %10.2e' % (cycle + 1, energy, gradient))

    # The Fock matrix of the final density, as the SCF builds it for its last test
    dm = mf.make_rdm1()
    hcore = np.asarray(mf.get_hcore())
    veff = np.asarray(mf.get_veff(cell, dm))
    fock = hcore + veff
    overlap = np.asarray(mf.get_ovlp())
    nmo = fock.shape[-1]

    total = 0.
    both_occupied = 0.
    both_empty = 0.
    by_orbital = np.zeros(nmo)
    energy_sum = np.zeros(nmo)
    longest = np.zeros(nmo)
    rediagonalized = 0.
    hermitian_part = 0.
    smallest_overlap = np.inf
    for k in range(nkpts):
        c = mf.mo_coeff[k]
        squares = lower_triangle_squares(np.dot(c.conj().T, np.dot(fock[k], c)))
        occupied = mf.mo_occ[k] > OCCUPATION_THRESHOLD
        total += squares.sum()
        both_occupied += squares[np.ix_(occupied, occupied)].sum()
        both_empty += squares[np.ix_(~occupied, ~occupied)].sum()
        # Every element belongs to two orbitals
        by_orbital += squares.sum(axis=0) + squares.sum(axis=1)
        energy_sum += mf.mo_energy[k]
        length = (abs(c)**2).sum(axis=0)
        longest = np.maximum(longest, length)

        # The same Fock matrix diagonalized again: what round-off alone leaves
        e, c_again = scipy.linalg.eigh(fock[k], overlap[k])
        again = lower_triangle_squares(np.dot(c_again.conj().T, np.dot(fock[k], c_again)))
        rediagonalized += again.sum()
        # The diagonalization reads one triangle only; the gradient uses both
        symmetric = 0.5 * (fock[k] + fock[k].conj().T)
        hermitian_part += lower_triangle_squares(
            np.dot(c.conj().T, np.dot(symmetric, c))).sum()
        smallest_overlap = min(smallest_overlap, np.linalg.eigvalsh(overlap[k])[0])
    mixed = total - both_occupied - both_empty

    print('\n2. Gradient of the final density by pair of orbitals (%d k-points, %d orbitals each)'
          % (nkpts, nmo))
    print('   all pairs, as PySCF counts them with smearing   %10.2e' % np.sqrt(total))
    print('   both occupied                                   %10.2e' % np.sqrt(both_occupied))
    print('   one occupied, one empty                         %10.2e' % np.sqrt(mixed))
    print('   both empty                                      %10.2e' % np.sqrt(both_empty))
    print('   occupied: occupation above %g' % OCCUPATION_THRESHOLD)

    print('\n3. Orbitals, by their share of the squared gradient')
    print('   %7s %14s %10s %22s' % ('orbital', 'mean energy', 'share', 'longest coefficients'))
    order = np.argsort(by_orbital)[::-1]
    for p in order[:12]:
        print('   %7d %14.6f %10.3f %22.2e'
              % (p, energy_sum[p] / nkpts, by_orbital[p] / (2. * total), longest[p]))
    print('   share: of the squared gradient, every element counted for both its orbitals')
    print('   longest coefficients: largest sum of |coefficient|^2 over the k-points')
    print('   smallest eigenvalue of the overlap matrix %.1e' % smallest_overlap)

    print('\n4. Hermiticity and round-off')
    for label, matrices in (('core Hamiltonian', hcore), ('Coulomb, exchange, xc', veff)):
        deviation = 0.
        for k in range(nkpts):
            difference = abs(matrices[k] - matrices[k].conj().T).max()
            deviation = max(deviation, difference)
        print('   %-24s largest |M - M^H| element %10.2e' % (label, deviation))
    print('   gradient with the Hermitian part of the Fock matrix     %10.2e'
          % np.sqrt(hermitian_part))
    print('   gradient after diagonalizing the Fock matrix once more  %10.2e'
          % np.sqrt(rediagonalized))


if __name__ == '__main__':
    main()
