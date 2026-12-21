"""Periodic SCF with a VV10 functional: how long does the whole SCF take with the VV10
term from the long-range / short-range split, and how long with the plain real-space
lattice sum?

time_split.py times one evaluation of the VV10 term. This script times the SCF around
it. As scf_split.py does, it replaces, while it runs, the rVV10 routine of periodic
PySCF (rvv10nlc, added by pull request 3735) by VV10, here with the fast routines of
time_split.py. With the VV10 parameters b = 6.0 and C = 0.01 this turns

    --xc wb97x-rv   into wB97X-V   (hybrid)
    --xc b97m-rv    into B97M-V    (meta-GGA, no exact exchange)

For one system (see make_density.py) the script runs one SCF for every entry of
--runs, "<method>:<cutoff in bohr>" with the method split or plain. Every SCF starts
from PySCF's default initial guess and is converged to the same thresholds. The
density-fitting integrals are built once, before the first SCF, and are not part of
any SCF time. For each SCF the script prints its time, the number of cycles, the time
spent in the VV10 term and in the rest, and how far its energy is from the reference:
the energy in --reference-file (a file of scf_split.py) or else that of the first run.

    gcc -O3 -march=native -fopenmp -shared -fPIC pair_sums.c -o libpair_sums.so -lm
    gcc -O3 -march=native -fopenmp -shared -fPIC timed_sums.c -o libtimed_sums.so -lm
    python scf_time.py --system diamond --runs split:14,plain:118
    python scf_time.py --system diamond --xc b97m-rv --runs split:40,split:14,plain:118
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
import time_split

# How the VV10 term is evaluated; set before each SCF
SETTINGS = {'method': 'split', 'cutoff': 14., 'nfreq': 64, 'workers': 1, 'block_length': 1.5,
            'libraries': None, 'nlc_pars': (6.0, 0.01)}
# What the evaluations of one SCF added up to
RECORD = {}


def timed_vv10nlc(rho, cell, mesh, nlc_pars, verbose=None):
    """VV10 energy per particle and potential (vrho, vgamma) on a uniform grid.
    Arguments and return values are those of PySCF's rvv10nlc."""
    start = time.time()
    # The caller passes the rVV10 parameters of its functional; VV10 has its own
    nlc_pars = SETTINGS['nlc_pars']

    ngrids = rho.shape[1]
    gamma = rho[1]**2 + rho[2]**2 + rho[3]**2
    grid = potential_benchmark.grid_from_density(cell.lattice_vectors(), mesh, rho[0], gamma,
                                                 nlc_pars)
    blocks = time_split.sort_into_blocks(grid, SETTINGS['block_length'])
    result = time_split.evaluate(SETTINGS['libraries'], grid, blocks, SETTINGS['method'],
                                 SETTINGS['cutoff'], SETTINGS['nfreq'], SETTINGS['workers'])

    beta = (3. / nlc_pars[0]**2)**0.75 / 32.
    mask = grid['mask']
    exc = np.zeros(ngrids)
    vxc = np.zeros((2, ngrids))
    exc[mask] = beta + result['energy_density']
    vxc[0, mask] = beta + result['vrho']
    vxc[1, mask] = result['vgamma']

    RECORD['pair_energy'] = result['energy']
    RECORD['ncalls'] = RECORD.get('ncalls', 0) + 1
    RECORD['time'] = RECORD.get('time', 0.) + time.time() - start
    return exc, vxc


def run_scf(cell, kpts, xc, sigma, with_df, nlc_mesh, thresholds, method, cutoff):
    """One SCF from the default initial guess, with the VV10 term evaluated as
    (method, cutoff)."""
    SETTINGS['method'] = method
    SETTINGS['cutoff'] = cutoff
    RECORD.clear()

    mf = pbcdft.KRKS(cell, kpts, xc=xc)
    mf.nlcgrids.mesh = nlc_mesh
    mf.conv_tol = thresholds[0]
    mf.conv_tol_grad = thresholds[1]
    mf.max_cycle = thresholds[2]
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
    result['method'] = method
    result['cutoff'] = cutoff
    result['converged'] = bool(mf.converged)
    result['cycles'] = cycles[0]
    result['time'] = elapsed
    result['vv10_calls'] = RECORD['ncalls']
    result['vv10_time'] = RECORD['time']
    result['e_tot'] = mf.e_tot
    result['pair_energy'] = RECORD['pair_energy']
    print('%s at %.0f bohr: E = %.10f Ha, %d cycles, %.0f s (VV10: %d calls, %.1f s), '
          'converged %s' % (method, cutoff, mf.e_tot, cycles[0], elapsed, RECORD['ncalls'],
                            RECORD['time'], mf.converged), flush=True)
    return result


def main():
    parser = OptionParser(usage=__doc__)
    parser.add_option('--system', default='diamond',
                      help='diamond, graphite, lithium or water-D [%default]')
    parser.add_option('--xc', default='wb97x-rv',
                      help='functional of periodic PySCF whose rVV10 term is replaced by '
                           'VV10: wb97x-rv or b97m-rv [%default]')
    parser.add_option('--runs', default='split:14,plain:14',
                      help='SCF calculations to time, each <method>:<cutoff in bohr> with '
                           'the method split or plain [%default]')
    parser.add_option('--reference-file', default=None,
                      help='file of scf_split.py with the reference energy [the first run '
                           'is the reference]')
    parser.add_option('--b', type='float', default=6.0, help='VV10 b [%default]')
    parser.add_option('--C', type='float', default=0.01, help='VV10 C [%default]')
    parser.add_option('--nfreq', type='int', default=64,
                      help='frequencies of the reciprocal-space sum [%default]')
    parser.add_option('--block-length', type='float', default=1.5,
                      help='size of the blocks of neighbouring grid points in bohr [%default]')
    parser.add_option('--workers', type='int', default=None,
                      help='threads of the FFTs of the split [OMP_NUM_THREADS, or all cores]')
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
    parser.add_option('--max-cycle', type='int', default=60,
                      help='largest number of SCF cycles [%default]')
    parser.add_option('--output', default=None,
                      help='file for the results [<system>_<xc>_scf_time.npz]')
    options, args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    libpair = ctypes.CDLL(os.path.join(here, 'libpair_sums.so'))
    libtimed = ctypes.CDLL(os.path.join(here, 'libtimed_sums.so'))
    workers = options.workers
    if workers is None:
        workers = int(os.environ.get('OMP_NUM_THREADS', os.cpu_count()))
    SETTINGS['libraries'] = (libpair, libtimed)
    SETTINGS['nfreq'] = options.nfreq
    SETTINGS['workers'] = workers
    SETTINGS['block_length'] = options.block_length
    SETTINGS['nlc_pars'] = (options.b, options.C)

    lattice, atoms, kmesh, sigma, nlc_mesh = make_density.system_setup(options.system)
    if options.kmesh is not None:
        kmesh = [int(value) for value in options.kmesh.split(',')]
    if options.sigma is not None:
        sigma = options.sigma
    cell = pbcgto.M(atom=atoms, a=lattice, basis=options.basis, pseudo='gth-pbe',
                    ke_cutoff=options.ke_cutoff, verbose=4)
    kpts = cell.make_kpts(kmesh)
    print('%s, %s with VV10 (b = %.2f, C = %.4f): k-points %s, grid of the VV10 term %s, '
          'smearing %s, %d threads'
          % (options.system, options.xc, options.b, options.C, kmesh, nlc_mesh, sigma,
             workers), flush=True)

    # From here on the rVV10 term of PySCF's periodic functionals is VV10
    nlc_module.rvv10nlc = timed_vv10nlc

    # One set of density-fitting integrals for all the SCF calculations, built now so
    # that their time is not counted in the first SCF
    start = time.time()
    with_df = pbcdf.GDF(cell, kpts)
    with_df.build()
    df_time = time.time() - start
    print('density-fitting integrals: %.0f s' % df_time, flush=True)

    thresholds = (options.conv_tol, options.conv_tol_grad, options.max_cycle)
    results = []
    for entry in options.runs.split(','):
        method, cutoff = entry.split(':')
        result = run_scf(cell, kpts, options.xc, sigma, with_df, nlc_mesh, thresholds, method,
                         float(cutoff))
        results.append(result)

    if options.reference_file is not None:
        reference_energy = float(np.load(options.reference_file)['reference_energy'])
        reference_text = 'the SCF of scf_split.py in %s' % options.reference_file
    else:
        reference_energy = results[0]['e_tot']
        reference_text = 'the first run'

    print('\n%s, %s with VV10 (b = %.2f, C = %.4f), k-points %s, %d threads'
          % (options.system, options.xc, options.b, options.C, kmesh, workers))
    print('density-fitting integrals, built once and in none of the times below: %.0f s'
          % df_time)
    print('energy: difference from %s, in Ha per atom' % reference_text)
    print('\n%-6s %6s %6s %9s %9s %9s %10s %10s %10s'
          % ('method', 'cutoff', 'cycles', 'SCF (s)', 'VV10 (s)', 'rest (s)', 'VV10/call',
             'rest/cycle', 'energy'))
    rows = []
    for result in results:
        rest = result['time'] - result['vv10_time']
        per_call = result['vv10_time'] / result['vv10_calls']
        rest_per_cycle = rest / result['cycles']
        energy = (result['e_tot'] - reference_energy) / cell.natm
        cycles_text = '%d' % result['cycles']
        if not result['converged']:
            cycles_text += '!'
        print('%-6s %6.0f %6s %9.1f %9.1f %9.1f %10.2f %10.2f %10.1e'
              % (result['method'], result['cutoff'], cycles_text, result['time'],
                 result['vv10_time'], rest, per_call, rest_per_cycle, energy))
        rows.append([float(result['method'] == 'split'), result['cutoff'], result['cycles'],
                     float(result['converged']), result['time'], result['vv10_time'],
                     result['vv10_calls'], result['e_tot'], result['pair_energy']])
    print("every SCF starts from PySCF's default initial guess; cycles: ! not converged")
    print('VV10: all evaluations of the VV10 term in the SCF; rest: everything else')

    output = options.output
    if output is None:
        output = '%s_%s_scf_time.npz' % (options.system, options.xc)
    np.savez(output, system=options.system, xc=options.xc, natoms=cell.natm,
             kmesh=np.array(kmesh), nlc_mesh=np.array(nlc_mesh), rows=np.array(rows),
             reference_energy=reference_energy, df_time=df_time, workers=workers,
             nfreq=options.nfreq, nlc_pars=np.array([options.b, options.C]),
             thresholds=np.array(thresholds))
    print('\nwrote', output)


if __name__ == '__main__':
    main()
