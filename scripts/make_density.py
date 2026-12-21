"""Density of one benchmark system on a uniform grid, for split_benchmark.py and
potential_benchmark.py.

Systems: diamond, graphite, lithium (bcc), and a water dimer in a cubic box
(water-D, with D the O-O distance in angstrom, e.g. water-2.91). The script runs
a periodic calculation with GTH pseudopotentials, evaluates the density and its
gradient on a uniform grid of about 0.3 bohr spacing and writes them to
<system>.npz, together with the density of every orbital up to a few empty ones
(for the first-order orbital energies in potential_benchmark.py).

The functional is PBE by default. Any other one (e.g. wb97x-rv, which needs the
rVV10 functionals of pull request 3735 of PySCF) is started from the converged PBE
density.

    python make_density.py --system diamond
    python make_density.py --system water-4.5 --xc wb97x-rv --output water-4.5.npz
"""
import time
from optparse import OptionParser

import numpy as np
from pyscf.pbc import gto as pbcgto
from pyscf.pbc import dft as pbcdft
from pyscf.pbc import scf as pbcscf

BLOCK_SIZE = 20000

# S22 water dimer (angstrom); the O-O distance is 2.910
WATER_1 = [['O', (-1.551007, -0.114520, 0.000000)],
           ['H', (-1.934259, 0.762503, 0.000000)],
           ['H', (-0.599677, 0.040712, 0.000000)]]
WATER_2 = [['O', (1.350625, 0.111469, 0.000000)],
           ['H', (1.680398, -0.373741, -0.758561)],
           ['H', (1.680398, -0.373741, 0.758561)]]
WATER_BOX = 20.0


def water_dimer(distance):
    """Atoms of the dimer with the second molecule moved along the O-O axis to
    the given O-O distance, centred in the box."""
    oxygen_1 = np.array(WATER_1[0][1])
    oxygen_2 = np.array(WATER_2[0][1])
    axis = oxygen_2 - oxygen_1
    reference_distance = np.linalg.norm(axis)
    axis = axis / reference_distance
    displacement = (distance - reference_distance) * axis

    atoms = []
    for symbol, position in WATER_1:
        atoms.append([symbol, np.array(position)])
    for symbol, position in WATER_2:
        atoms.append([symbol, np.array(position) + displacement])

    midpoint = 0.5 * (atoms[0][1] + atoms[3][1])
    box_centre = np.full(3, 0.5 * WATER_BOX)
    for atom in atoms:
        atom[1] = atom[1] - midpoint + box_centre
    return atoms


def system_setup(name):
    """Lattice vectors (angstrom), atoms, k-point mesh, smearing width (Ha) and
    grid for the pair sums."""
    if name == 'diamond':
        a = 3.567
        lattice = 0.5 * a * np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]])
        atoms = [['C', (0., 0., 0.)], ['C', (0.25 * a, 0.25 * a, 0.25 * a)]]
        return lattice, atoms, [4, 4, 4], None, [16, 16, 16]

    if name == 'graphite':
        a = 2.461
        c = 6.708
        lattice = np.array([[a, 0., 0.], [-0.5 * a, 0.5 * np.sqrt(3.) * a, 0.], [0., 0., c]])
        fractional = [(0., 0., 0.25), (0., 0., 0.75),
                      (1. / 3., 2. / 3., 0.25), (2. / 3., 1. / 3., 0.75)]
        atoms = []
        for position in fractional:
            atoms.append(['C', np.dot(position, lattice)])
        return lattice, atoms, [6, 6, 2], 0.005, [16, 16, 40]

    if name == 'lithium':
        a = 3.51
        lattice = 0.5 * a * np.array([[-1., 1., 1.], [1., -1., 1.], [1., 1., -1.]])
        atoms = [['Li', (0., 0., 0.)]]
        return lattice, atoms, [8, 8, 8], 0.01, [18, 18, 18]

    if name.startswith('water-'):
        distance = float(name.split('-')[1])
        lattice = np.eye(3) * WATER_BOX
        return lattice, water_dimer(distance), [1, 1, 1], None, [128, 128, 128]

    raise ValueError('unknown system %s' % name)


def run_scf(cell, kpts, xc, sigma, dm0, density_fitting):
    """Converged k-point calculation; raises if it does not converge."""
    mf = pbcdft.KRKS(cell, kpts, xc=xc)
    mf.max_cycle = 100
    if density_fitting == 'gdf':
        mf = mf.density_fit()
    if sigma is not None:
        mf = pbcscf.addons.smearing_(mf, sigma=sigma, method='fermi')
    start = time.time()
    mf.kernel(dm0)
    print('SCF with %s: %.1f s' % (xc, time.time() - start))
    if not mf.converged:
        raise RuntimeError('SCF with %s did not converge' % xc)
    return mf


def densities_on_grid(cell, mf, kpts, coords, nbands):
    """Density and its gradient, rho[4, ngrids], from the SCF density matrix, and for
    the lowest nbands orbitals of every k-point the orbital density and
    2 grad(n).grad(orbital density), the change of gamma the orbital brings."""
    ni = mf._numint
    dm = mf.make_rdm1()
    nkpts = len(kpts)
    ngrids = coords.shape[0]
    rho = np.empty((4, ngrids))
    orbital_density = np.empty((nkpts * nbands, ngrids), dtype=np.float32)
    orbital_gamma = np.empty((nkpts * nbands, ngrids), dtype=np.float32)

    for start in range(0, ngrids, BLOCK_SIZE):
        stop = min(start + BLOCK_SIZE, ngrids)
        ao = ni.eval_ao(cell, coords[start:stop], kpts, deriv=1)
        block = ni.eval_rho(cell, ao, dm, xctype='GGA', hermi=1)
        rho[:, start:stop] = block

        for k in range(nkpts):
            coefficients = mf.mo_coeff[k][:, :nbands]
            values = np.dot(ao[k][0], coefficients)
            mixed = np.zeros(values.shape)
            for axis in range(3):
                gradient = np.dot(ao[k][axis + 1], coefficients)
                # d|psi|^2/dx = 2 Re(conj(psi) dpsi/dx)
                orbital_gradient = 2. * (values.conj() * gradient).real
                mixed += block[axis + 1][:, None] * orbital_gradient
            first = k * nbands
            orbital_density[first:first + nbands, start:stop] = (abs(values)**2).T
            orbital_gamma[first:first + nbands, start:stop] = 2. * mixed.T
    return rho, orbital_density, orbital_gamma


def main():
    parser = OptionParser(usage=__doc__)
    parser.add_option('--system', default='diamond',
                      help='diamond, graphite, lithium or water-D [%default]')
    parser.add_option('--xc', default='pbe', help='functional [%default]')
    parser.add_option('--output', default=None, help='output file [<system>.npz]')
    parser.add_option('--ke-cutoff', type='float', default=100.,
                      help='plane-wave cutoff of the SCF calculation in Ha [%default]')
    parser.add_option('--basis', default='gth-dzvp', help='basis set [%default]')
    parser.add_option('--df', default='fft',
                      help='Coulomb and exchange integrals of a functional other than '
                           'PBE: fft (plane waves) or gdf (Gaussian density fitting) '
                           '[%default]')
    parser.add_option('--kmesh', default=None,
                      help='k-point mesh, e.g. 6,6,6 [the default of the system]')
    parser.add_option('--pair-mesh', default=None,
                      help='grid for the pair sums, e.g. 16,16,16 [the default of the system]')
    parser.add_option('--nvirt', type='int', default=4,
                      help='empty orbitals per k-point to write [%default]')
    options, args = parser.parse_args()

    lattice, atoms, kmesh, sigma, pair_mesh = system_setup(options.system)
    if options.kmesh is not None:
        kmesh = [int(value) for value in options.kmesh.split(',')]
    if options.pair_mesh is not None:
        pair_mesh = [int(value) for value in options.pair_mesh.split(',')]
    cell = pbcgto.M(atom=atoms, a=lattice, basis=options.basis, pseudo='gth-pbe',
                    ke_cutoff=options.ke_cutoff, verbose=4)

    # The k-point code is used for the Gamma point as well: the single-k-point code
    # would hold the electron repulsion integrals of a small cell in memory, which
    # is not possible on the dense grid of the water box
    kpts = cell.make_kpts(kmesh)
    mf = run_scf(cell, kpts, 'pbe', sigma, None, 'fft')
    if options.xc.lower() != 'pbe':
        mf = run_scf(cell, kpts, options.xc, sigma, mf.make_rdm1(), options.df)

    # Every orbital with a noticeable occupation, and a few empty ones
    nkpts = len(kpts)
    noccupied = 0
    for k in range(nkpts):
        noccupied = max(noccupied, int((mf.mo_occ[k] > 1e-3).sum()))
    nbands = min(noccupied + options.nvirt, cell.nao_nr())

    coords = cell.get_uniform_grids(pair_mesh)
    rho, orbital_density, orbital_gamma = densities_on_grid(cell, mf, kpts, coords, nbands)
    gamma = rho[1]**2 + rho[2]**2 + rho[3]**2
    grid_volume = cell.vol / coords.shape[0]

    orbital_energy = np.empty(nkpts * nbands)
    orbital_occupation = np.empty(nkpts * nbands)
    for k in range(nkpts):
        first = k * nbands
        orbital_energy[first:first + nbands] = mf.mo_energy[k][:nbands]
        orbital_occupation[first:first + nbands] = mf.mo_occ[k][:nbands]

    print('%s with %s: %d atoms, cell volume %.2f bohr^3, k-points %s, grid %s'
          % (options.system, options.xc, cell.natm, cell.vol, kmesh, pair_mesh))
    print('electrons on the grid: %.6f (expected %d)'
          % (rho[0].sum() * grid_volume, cell.nelectron))
    summed = np.dot(orbital_occupation / nkpts, orbital_density)
    print('%d orbitals per k-point; their occupied sum differs from the density by at '
          'most %.1e' % (nbands, abs(summed - rho[0]).max()))

    output = options.output
    if output is None:
        output = options.system + '.npz'
    np.savez(output, system=options.system, xc=options.xc, lattice=cell.lattice_vectors(),
             mesh=np.array(pair_mesh), kmesh=np.array(kmesh), density=rho[0], gamma=gamma,
             natoms=cell.natm, scf_energy=mf.e_tot, orbital_density=orbital_density,
             orbital_gamma=orbital_gamma, orbital_energy=orbital_energy,
             orbital_occupation=orbital_occupation, nbands=nbands)
    print('wrote', output)


if __name__ == '__main__':
    main()
