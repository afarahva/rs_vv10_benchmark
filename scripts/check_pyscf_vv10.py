"""Does the periodic VV10 of PySCF reproduce the routines of this benchmark?

The range-separated VV10 that was benchmarked here went into PySCF as
pyscf.pbc.dft.vv10.vv10nlc (pull request 3735). This script evaluates the VV10 energy
density and potential of one density file with the routines of this repository
(time_split.py) and with PySCF, and prints the largest differences and both times.

    python scripts/check_pyscf_vv10.py data/diamond.npz
"""
import ctypes
import os
import time
from optparse import OptionParser

import numpy as np
from pyscf import lib
from pyscf.pbc import gto as pbcgto
from pyscf.pbc.dft import vv10

import potential_benchmark
import time_split


def main():
    parser = OptionParser(usage=__doc__)
    parser.add_option('--cutoff', type='float', default=14.,
                      help='real-space cutoff in bohr [%default]')
    parser.add_option('--b', type='float', default=6.0, help='VV10 b [%default]')
    parser.add_option('--C', type='float', default=0.01, help='VV10 C [%default]')
    options, args = parser.parse_args()
    if len(args) != 1:
        parser.error('give a density file written by make_density.py')
    nlc_pars = (options.b, options.C)
    workers = lib.num_threads()

    data = np.load(args[0])
    lattice = data['lattice']
    mesh = [int(m) for m in data['mesh']]
    density = data['density']
    gamma = data['gamma']
    print('%s: grid %s, %d threads, cutoff %.1f bohr'
          % (data['system'], mesh, workers, options.cutoff))

    # The routines of this repository
    here = os.path.dirname(os.path.abspath(__file__))
    libpair = ctypes.CDLL(os.path.join(here, 'libpair_sums.so'))
    libtimed = ctypes.CDLL(os.path.join(here, 'libtimed_sums.so'))
    grid = potential_benchmark.grid_from_density(lattice, mesh, density, gamma, nlc_pars)
    blocks = time_split.sort_into_blocks(grid, 1.5)
    ours = time_split.evaluate((libpair, libtimed), grid, blocks, 'split', options.cutoff, 64,
                               workers)
    print('this repository: %.2f s' % ours['time'])

    # PySCF. Only the lattice vectors of the cell matter here. The density file holds
    # |grad n|^2 and not the gradient, so all of it is put into one component.
    cell = pbcgto.Cell()
    cell.a = lattice
    cell.unit = 'B'
    cell.atom = 'He 0 0 0'
    cell.basis = 'gth-szv'
    cell.pseudo = 'gth-pbe'
    cell.verbose = 0
    cell.build()
    rho = np.zeros((4, density.size))
    rho[0] = density
    rho[1] = np.sqrt(gamma)
    vv10.R_CUT = options.cutoff
    start = time.time()
    exc, vxc = vv10.vv10nlc(rho, cell, mesh, nlc_pars)
    print('PySCF:           %.2f s' % (time.time() - start))

    # PySCF adds the constant beta of VV10 to the energy density and to vrho
    mask = grid['mask']
    beta = (3. / nlc_pars[0]**2)**0.75 / 32.
    pairs = [('energy density', ours['energy_density'], exc[mask] - beta),
             ('vrho', ours['vrho'], vxc[0, mask] - beta),
             ('vgamma', ours['vgamma'], vxc[1, mask])]
    for name, reference, value in pairs:
        difference = abs(value - reference).max()
        print('%-15s largest difference %.1e, relative to the largest value %.1e'
              % (name, difference, difference / abs(reference).max()))


if __name__ == '__main__':
    main()
