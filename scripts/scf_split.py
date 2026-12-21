"""wB97X-V for a periodic system: SCF with the VV10 term from the long-range /
short-range split.

When this benchmark was run, PySCF had no periodic VV10. This script replaces, while
it runs, the rVV10 routine behind the periodic functional wB97X-rV (rvv10nlc, added to
PySCF by pull request 3735) by the VV10 split of split_benchmark.py and
potential_benchmark.py, which turns xc = 'wb97x-rv' into wB97X-V. No file of PySCF is
changed.

For one system (see make_density.py for the systems) the script runs

  1. a reference SCF with a large real-space cutoff (--reference),
  2. one SCF for every entry of --variants, each "<mode>:<cutoff in bohr>",

and prints how the total energy, the orbital energies and the density of each
variant differ from the reference. The modes are

    derivative   density-derived c^2, with its derivative in the potential
    frozen       density-derived c^2, recomputed in every SCF cycle, but treated as a
                 constant when the potential is formed
    fixed        the constant c^2 given by --c2
    plain        real-space sum truncated at the cutoff, without the long-range model

Every SCF starts from scratch, with PySCF's default initial guess, and is converged
to the same thresholds, so that the differences between them come from the VV10 term
alone and the numbers of SCF cycles can be compared. The metals are run at a finite
electronic temperature (Fermi smearing, see make_density.py); --sigma sets the width
for any system, should an SCF not converge otherwise. The density of the
reference is written in the format of make_density.py, so that split_benchmark.py
can check its pair energy against a plain real-space sum.

The functional wB97X-rV carries its own b = 6.2; the replacement uses the VV10
parameters of wB97X-V, b = 6.0 and C = 0.01 (--b, --C), whatever it is passed.

When the SCF calculations together take longer than one job may, each can be run as
a job of its own: --only runs a single SCF and stores it in the directory --cache,
and a last run with the same --cache finds them there and prints the comparison.

    gcc -O3 -march=native -fopenmp -shared -fPIC pair_sums.c -o libpair_sums.so -lm
    python scf_split.py --system diamond --variants derivative:14,frozen:14

    python scf_split.py --system graphite --cache cache --only derivative:40
    python scf_split.py --system graphite --cache cache --only derivative:14
    python scf_split.py --system graphite --cache cache --variants derivative:14
"""
import ctypes
import os
import time
from optparse import OptionParser

import numpy as np
from pyscf.pbc import gto as pbcgto
from pyscf.pbc import dft as pbcdft
from pyscf.pbc import df as pbcdf
from pyscf.pbc import scf as pbcscf

# The rVV10 routine of periodic PySCF: in pyscf.pbc.dft.vv10 since periodic VV10 was
# added to PySCF, in pyscf.pbc.dft.rvv10 in the build this benchmark was run with
try:
    from pyscf.pbc.dft import vv10 as nlc_module
except ImportError:
    from pyscf.pbc.dft import rvv10 as nlc_module

import make_density
import potential_benchmark

# How the VV10 term is evaluated; set before each SCF
SETTINGS = {'mode': 'derivative', 'cutoff': 40., 'c2': 15., 'nfreq': 64, 'library': None,
            'nlc_pars': (6.0, 0.01)}
# What the most recent evaluation found
RECORD = {}


def split_vv10nlc(rho, cell, mesh, nlc_pars, verbose=None):
    """VV10 energy per particle and potential (vrho, vgamma) on a uniform grid, from
    the split. Arguments and return values are those of PySCF's rvv10nlc."""
    start = time.time()
    libpair = SETTINGS['library']
    mode = SETTINGS['mode']
    cutoff = SETTINGS['cutoff']
    # The caller passes the rVV10 parameters of wB97X-rV; VV10 has its own
    nlc_pars = SETTINGS['nlc_pars']

    ngrids = rho.shape[1]
    exc = np.zeros(ngrids)
    vxc = np.zeros((2, ngrids))
    gamma = rho[1]**2 + rho[2]**2 + rho[3]**2
    grid = potential_benchmark.grid_from_density(cell.lattice_vectors(), mesh, rho[0], gamma,
                                                 nlc_pars)
    q = grid['q']
    mask = grid['mask']
    derivatives = (grid['dw0_dn'], grid['dw0_dgamma'], grid['dkappa_dn'])
    beta = (3. / nlc_pars[0]**2)**0.75 / 32.

    if mode in ('derivative', 'frozen'):
        moments = potential_benchmark.point_moments(libpair, grid)
        c_squared = np.dot(q, moments[:, 1]) / (3. * np.dot(q, moments[:, 0]))
    else:
        c_squared = SETTINGS['c2']

    # Kernel and model sums over the pairs closer than the cutoff: a single bin
    shifts = potential_benchmark.all_lattice_shifts(grid['lattice'],
                                                    cutoff + 2. * grid['radius'])
    full, model = potential_benchmark.binned_point_sums(libpair, grid, shifts,
                                                        np.array([c_squared]), cutoff, 1, 1)
    if mode == 'plain':
        sums = full
        c_squared = np.nan
    else:
        a, b, d = potential_benchmark.model_reciprocal(grid['lattice'], grid['mesh'], mask,
                                                       grid['n'], grid['w0'], c_squared,
                                                       SETTINGS['nfreq'])
        reciprocal = np.column_stack([a, b, d])
        sums = potential_benchmark.split_sums(full, model[:, 0], reciprocal)

    vrho, vgamma = potential_benchmark.potential_from_sums(sums[:, 0], sums[:, 1], sums[:, 2],
                                                           *derivatives)
    vrho = vrho[:, 0]
    vgamma = vgamma[:, 0]
    if mode == 'derivative':
        # c^2 changes with the density: dE/dc^2 times dc^2/dn and dc^2/dgamma
        slope = potential_benchmark.split_energy_slope(q, model[:, 0], reciprocal)[0]
        c2_rho, c2_gamma = potential_benchmark.damping_derivative(moments, q, c_squared,
                                                                  *derivatives)
        vrho = vrho + slope * c2_rho
        vgamma = vgamma + slope * c2_gamma

    pair_energy_density = -0.75 * sums[:, 0, 0]
    exc[mask] = beta + pair_energy_density
    vxc[0, mask] = beta + vrho
    vxc[1, mask] = vgamma

    RECORD['c2'] = c_squared
    RECORD['pair_energy'] = np.dot(q, pair_energy_density)
    RECORD['density'] = rho[0].copy()
    RECORD['gamma'] = gamma
    RECORD['ncalls'] = RECORD.get('ncalls', 0) + 1
    RECORD['time'] = RECORD.get('time', 0.) + time.time() - start
    return exc, vxc


def run_scf(cell, kpts, sigma, with_df, nlc_mesh, thresholds, mode, cutoff):
    """One wB97X-V SCF from the default initial guess, with the VV10 term evaluated
    as (mode, cutoff)."""
    SETTINGS['mode'] = mode
    SETTINGS['cutoff'] = cutoff
    RECORD.clear()

    mf = pbcdft.KRKS(cell, kpts, xc='wb97x-rv')
    mf.nlcgrids.mesh = nlc_mesh
    mf.conv_tol = thresholds[0]
    mf.conv_tol_grad = thresholds[1]
    mf.max_cycle = thresholds[2]
    if with_df is not None:
        mf.with_df = with_df
    if sigma is not None:
        mf = pbcscf.addons.smearing_(mf, sigma=sigma, method='fermi')
    cycles = [0]

    def count_cycle(envs):
        cycles[0] += 1
    mf.callback = count_cycle

    start = time.time()
    mf.kernel()
    elapsed = time.time() - start

    result = {}
    result['mode'] = mode
    result['cutoff'] = cutoff
    result['converged'] = bool(mf.converged)
    result['cycles'] = cycles[0]
    result['time'] = elapsed
    result['vv10_time'] = RECORD['time'] / RECORD['ncalls']
    result['e_tot'] = mf.e_tot
    result['c2'] = RECORD['c2']
    result['pair_energy'] = RECORD['pair_energy']
    result['density'] = RECORD['density']
    result['gamma'] = RECORD['gamma']
    result['mo_energy'] = np.array(mf.mo_energy)
    result['mo_occ'] = np.array(mf.mo_occ)
    print('%s at %.0f bohr: E = %.10f Ha, %d cycles, %.0f s (VV10 %.1f s per call), '
          'converged %s' % (mode, cutoff, mf.e_tot, cycles[0], elapsed, result['vv10_time'],
                            mf.converged), flush=True)
    return result


def cached_scf(cache, cell, kpts, sigma, with_df, nlc_mesh, thresholds, mode, cutoff):
    """run_scf, unless the directory cache already holds the result of this SCF. The
    cache does not record the other options, so it needs one directory for each set
    of them."""
    if cache is None:
        return run_scf(cell, kpts, sigma, with_df, nlc_mesh, thresholds, mode, cutoff)

    path = os.path.join(cache, '%s_%g.npz' % (mode, cutoff))
    if os.path.exists(path):
        data = np.load(path)
        result = {}
        for key in data.files:
            value = data[key]
            # Numbers, flags and names come back as arrays without dimensions
            if value.ndim == 0:
                value = value.item()
            result[key] = value
        print('%s at %.0f bohr: E = %.10f Ha, %d cycles, %.0f s, converged %s (read from %s)'
              % (mode, cutoff, result['e_tot'], result['cycles'], result['time'],
                 result['converged'], path), flush=True)
        return result

    result = run_scf(cell, kpts, sigma, with_df, nlc_mesh, thresholds, mode, cutoff)
    # Written under another name first, so that no run finds half a file
    unfinished = path + '.tmp.npz'
    np.savez(unfinished, **result)
    os.replace(unfinished, path)
    return result


def main():
    parser = OptionParser(usage=__doc__)
    parser.add_option('--system', default='diamond',
                      help='diamond, graphite, lithium or water-D [%default]')
    parser.add_option('--reference', type='float', default=40.,
                      help='real-space cutoff of the reference SCF in bohr [%default]')
    parser.add_option('--variants',
                      default='derivative:10,derivative:14,derivative:20,frozen:14,fixed:14,'
                              'plain:14',
                      help='SCF calculations to compare with the reference [%default]')
    parser.add_option('--b', type='float', default=6.0, help='VV10 b [%default]')
    parser.add_option('--C', type='float', default=0.01, help='VV10 C [%default]')
    parser.add_option('--c2', type='float', default=15.,
                      help='c^2 of the mode "fixed" in bohr^2 [%default]')
    parser.add_option('--nfreq', type='int', default=64,
                      help='frequencies of the reciprocal-space sum [%default]')
    parser.add_option('--nlc-mesh', default='pair',
                      help='grid of the VV10 term: pair (the grid of the benchmarks, about '
                           '0.3 bohr) or full (the grid of the cell) [%default]')
    parser.add_option('--df', default='gdf',
                      help='Coulomb and exchange integrals: gdf (Gaussian density fitting) '
                           'or fft (plane waves) [%default]')
    parser.add_option('--kmesh', default=None,
                      help='k-point mesh, e.g. 6,6,6 [the default of the system]')
    parser.add_option('--ke-cutoff', type='float', default=100.,
                      help='plane-wave cutoff in Ha [%default]')
    parser.add_option('--basis', default='gth-dzvp', help='basis set [%default]')
    parser.add_option('--conv-tol', type='float', default=1e-10,
                      help='convergence threshold of the SCF energy in Ha [%default]')
    parser.add_option('--conv-tol-grad', type='float', default=1e-6,
                      help='convergence threshold of the SCF orbital gradient [%default]')
    parser.add_option('--sigma', type='float', default=None,
                      help='width of the Fermi smearing in Ha [the default of the system: '
                           'none for diamond and water]')
    parser.add_option('--max-cycle', type='int', default=50,
                      help='largest number of SCF cycles [%default]')
    parser.add_option('--nvirt', type='int', default=4,
                      help='empty orbitals per k-point to compare [%default]')
    parser.add_option('--cache', default=None,
                      help='directory that keeps every finished SCF; an SCF found there is '
                           'not run again. One directory for each set of options [none]')
    parser.add_option('--only', default=None,
                      help='run this one SCF, "<mode>:<cutoff in bohr>", store it in --cache '
                           'and stop; the reference is derivative:<--reference>')
    parser.add_option('--output', default=None, help='file for the results [<system>_scf.npz]')
    parser.add_option('--density-output', default=None,
                      help='file for the density of the reference [<system>_scf_density.npz]')
    options, args = parser.parse_args()
    if options.only is not None and options.cache is None:
        parser.error('--only needs --cache, the directory for its result')
    if options.cache is not None:
        os.makedirs(options.cache, exist_ok=True)

    here = os.path.dirname(os.path.abspath(__file__))
    SETTINGS['library'] = ctypes.CDLL(os.path.join(here, 'libpair_sums.so'))
    SETTINGS['c2'] = options.c2
    SETTINGS['nfreq'] = options.nfreq
    SETTINGS['nlc_pars'] = (options.b, options.C)

    lattice, atoms, kmesh, sigma, pair_mesh = make_density.system_setup(options.system)
    if options.kmesh is not None:
        kmesh = [int(value) for value in options.kmesh.split(',')]
    if options.sigma is not None:
        sigma = options.sigma
    cell = pbcgto.M(atom=atoms, a=lattice, basis=options.basis, pseudo='gth-pbe',
                    ke_cutoff=options.ke_cutoff, verbose=4)
    kpts = cell.make_kpts(kmesh)
    if options.nlc_mesh == 'pair':
        nlc_mesh = pair_mesh
    else:
        nlc_mesh = [int(m) for m in cell.mesh]
    grid_volume = cell.vol / np.prod(nlc_mesh)
    print('%s: k-points %s, grid of the cell %s, grid of the VV10 term %s, VV10 b = %.2f, '
          'C = %.4f, smearing %s'
          % (options.system, kmesh, [int(m) for m in cell.mesh], nlc_mesh, options.b,
             options.C, sigma), flush=True)

    # From here on PySCF's wB97X-rV is wB97X-V with the VV10 term from the split
    nlc_module.rvv10nlc = split_vv10nlc

    # One set of density-fitting integrals for all the SCF calculations
    with_df = None
    if options.df == 'gdf':
        with_df = pbcdf.GDF(cell, kpts)

    thresholds = (options.conv_tol, options.conv_tol_grad, options.max_cycle)
    if options.only is not None:
        # One SCF of a set that is run as separate jobs and compared by a later run
        mode, cutoff = options.only.split(':')
        cached_scf(options.cache, cell, kpts, sigma, with_df, nlc_mesh, thresholds, mode,
                   float(cutoff))
        return

    reference = cached_scf(options.cache, cell, kpts, sigma, with_df, nlc_mesh, thresholds,
                           'derivative', options.reference)

    results = []
    for entry in options.variants.split(','):
        mode, cutoff = entry.split(':')
        result = cached_scf(options.cache, cell, kpts, sigma, with_df, nlc_mesh, thresholds,
                            mode, float(cutoff))
        results.append(result)

    # Orbitals that hold electrons in the reference, and the lowest empty ones
    noccupied = int((reference['mo_occ'] > 1e-3).sum(axis=1).max())
    nbands = min(noccupied + options.nvirt, cell.nao_nr())
    occupied = reference['mo_occ'][:, :nbands] > 1e-3
    reference_energies = reference['mo_energy'][:, :nbands]
    insulator = sigma is None
    if insulator:
        nfilled = cell.nelectron // 2
        reference_gap = (reference['mo_energy'][:, nfilled].min()
                         - reference['mo_energy'][:, nfilled - 1].max())

    print('\n%s, wB97X-V with the VV10 term from the split (b = %.2f, C = %.4f)'
          % (options.system, options.b, options.C))
    print('reference: derivative of c^2 included, cutoff %.0f bohr, E = %.10f Ha, '
          'pair energy %.12f Ha,\n   c^2 = %.3f bohr^2, %d cycles, VV10 %.1f s per call, '
          'SCF %.0f s, converged %s'
          % (reference['cutoff'], reference['e_tot'], reference['pair_energy'],
             reference['c2'], reference['cycles'], reference['vv10_time'], reference['time'],
             reference['converged']))
    if insulator:
        print('   band gap %.6f Ha' % reference_gap)
    print('\nDifference from the reference (Ha; energy per atom; density in electrons per cell)')
    print('%-11s %6s %6s %7s %10s %10s %10s %10s %10s %10s %8s'
          % ('mode', 'cutoff', 'cycles', 'c^2', 'energy', 'pair', 'occupied', 'empty', 'gap',
             'density', 'VV10 (s)'))
    rows = []
    for result in results:
        energy = (result['e_tot'] - reference['e_tot']) / cell.natm
        pair = (result['pair_energy'] - reference['pair_energy']) / cell.natm
        shift = result['mo_energy'][:, :nbands] - reference_energies
        occupied_shift = abs(shift[occupied]).max()
        empty_shift = abs(shift[~occupied]).max()
        density = abs(result['density'] - reference['density']).sum() * grid_volume
        if insulator:
            gap = (result['mo_energy'][:, nfilled].min()
                   - result['mo_energy'][:, nfilled - 1].max()) - reference_gap
            gap_text = '%10.1e' % gap
        else:
            gap = np.nan
            gap_text = '%10s' % '-'
        cycles_text = '%d' % result['cycles']
        if not result['converged']:
            cycles_text += '!'
        print('%-11s %6.0f %6s %7.3f %10.1e %10.1e %10.1e %10.1e %s %10.1e %8.1f'
              % (result['mode'], result['cutoff'], cycles_text, result['c2'], energy, pair,
                 occupied_shift, empty_shift, gap_text, density, result['vv10_time']))
        rows.append([result['cutoff'], result['cycles'], result['c2'], energy, pair,
                     occupied_shift, empty_shift, gap, density, result['vv10_time'],
                     result['time'], float(result['converged'])])
    print("every SCF starts from PySCF's default initial guess; cycles: ! not converged")
    print('occupied, empty: largest change of an orbital energy; %d orbitals per k-point'
          % nbands)

    output = options.output
    if output is None:
        output = options.system + '_scf.npz'
    modes = []
    for result in results:
        modes.append(result['mode'])
    np.savez(output, system=options.system, natoms=cell.natm, kmesh=np.array(kmesh),
             nlc_mesh=np.array(nlc_mesh), modes=np.array(modes), rows=np.array(rows),
             reference_cutoff=reference['cutoff'], reference_energy=reference['e_tot'],
             reference_pair_energy=reference['pair_energy'], reference_c2=reference['c2'],
             reference_cycles=reference['cycles'], reference_time=reference['time'],
             reference_converged=reference['converged'],
             nlc_pars=np.array([options.b, options.C]),
             reference_vv10_time=reference['vv10_time'],
             reference_mo_energy=reference['mo_energy'], reference_mo_occ=reference['mo_occ'])
    print('\nwrote', output)

    density_output = options.density_output
    if density_output is None:
        density_output = options.system + '_scf_density.npz'
    np.savez(density_output, system=options.system, xc='wb97x-v',
             lattice=cell.lattice_vectors(), mesh=np.array(nlc_mesh), kmesh=np.array(kmesh),
             density=reference['density'], gamma=reference['gamma'], natoms=cell.natm,
             scf_energy=reference['e_tot'])
    print('wrote', density_output)


if __name__ == '__main__':
    main()
