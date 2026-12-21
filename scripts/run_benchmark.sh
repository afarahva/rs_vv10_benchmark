#!/bin/bash
# The commands behind every result in this repository, in the order they were run.
#
# Run from the top folder of the repository, one stage at a time:
#
#     bash scripts/run_benchmark.sh build
#     bash scripts/run_benchmark.sh energy
#     bash scripts/run_benchmark.sh potential
#     bash scripts/run_benchmark.sh scf
#     bash scripts/run_benchmark.sh time
#     bash scripts/run_benchmark.sh scf_time
#     bash scripts/run_benchmark.sh summaries
#
# The results in results/ came from a cluster with 32 cores per node, where every
# system was a job of its own. The whole benchmark takes several days of computer time:
# the reference lattice sums of the stage "energy" alone take about an hour per solid,
# and the 100-cycle graphite calculations of the stage "scf" take about seven hours
# each. To try the scripts first, see the short example in the README.
#
# The stages potential, scf and scf_time need a PySCF that has the periodic functionals
# wb97x-rv and b97m-rv (pull request 3735 of PySCF).
set -e
stage=$1
mkdir -p data/pbe data/wb97x-rv data/scf data/time data/scf_time logs
mkdir -p results/pbe results/wb97x-rv results/scf results/time


function build {
    gcc -O3 -march=native -fopenmp -shared -fPIC scripts/pair_sums.c -o scripts/libpair_sums.so -lm
    gcc -O3 -march=native -fopenmp -shared -fPIC scripts/timed_sums.c -o scripts/libtimed_sums.so -lm
}


# 1. Energy at a fixed PBE density: the split and the plain sum against a plain sum
#    that is carried to a very long range (300 bohr in the solids, 80 bohr for water)
function energy_one {
    system=$1
    rmax=$2
    model_rmax=$3
    python scripts/make_density.py --system $system --output data/$system.npz \
        > logs/$system.density.log
    python scripts/split_benchmark.py data/$system.npz --rmax $rmax --model-rmax $model_rmax \
        --c2 10,15,20,30,40 --output data/${system}_sums.npz > results/$system.txt
}

function energy {
    for system in diamond graphite lithium; do
        energy_one $system 300 80
    done
    for distance in 2.5 2.91 3.5 4.5 6.0 8.0; do
        energy_one water-$distance 80 50
    done
}


# 2. Potential at a fixed density, from PBE and from wB97X-rV. The remaining arguments
#    go to make_density.py.
function potential_one {
    system=$1
    xc=$2
    rmax=$3
    model_rmax=$4
    shift 4
    python scripts/make_density.py --system $system --xc $xc --output data/$xc/$system.npz "$@" \
        > logs/$system.$xc.density.log
    python scripts/potential_benchmark.py data/$xc/$system.npz --rmax $rmax \
        --model-rmax $model_rmax --output data/$xc/${system}_potential.npz \
        > results/$xc/$system.potential.txt
}

function potential {
    for system in diamond graphite lithium; do
        potential_one $system pbe 150 80
    done
    # Exact exchange by plane waves for diamond and water, by Gaussian density fitting
    # for the two systems with smearing, where plane waves would take many hours
    potential_one diamond wb97x-rv 150 80
    potential_one graphite wb97x-rv 150 80 --df gdf
    potential_one lithium wb97x-rv 150 80 --df gdf --kmesh 6,6,6
    for distance in 2.5 2.91 3.5 4.5 6.0 8.0; do
        potential_one water-$distance pbe 80 50
        potential_one water-$distance wb97x-rv 80 50
    done
}


# 3. Self-consistent wB97X-V with the VV10 term from the split, and a plain sum on the
#    density of the reference SCF as an independent check. The remaining arguments go
#    to scf_split.py.
function scf_one {
    system=$1
    name=$2
    rmax=$3
    model_rmax=$4
    shift 4
    python scripts/scf_split.py --system $system --output data/scf/${name}_scf.npz \
        --density-output data/scf/${name}_scf_density.npz "$@" > logs/$name.scf.log
    # The summary is the end of the log, after PySCF's own output
    sed -n '/^[a-z0-9.-]*, wB97X-V with the VV10 term/,$p' logs/$name.scf.log \
        > results/scf/$name.scf.txt
    python scripts/split_benchmark.py data/scf/${name}_scf_density.npz --rmax $rmax \
        --model-rmax $model_rmax --c2 15 --output data/scf/${name}_scf_sums.npz \
        > results/scf/$name.check.txt
}

function scf {
    scf_one water-2.91 water-2.91 80 40
    scf_one water-8.0 water-8.0 80 40
    scf_one diamond diamond 150 40
    # The same with the VV10 term on the full grid of the cell
    scf_one diamond diamond_fullmesh 100 30 --nlc-mesh full --reference 30 \
        --variants derivative:14,frozen:14
    scf_one lithium lithium 150 40 --kmesh 6,6,6
    # Graphite at two smearing widths, with up to 100 SCF cycles
    graphite_variants=derivative:14,derivative:20,frozen:14,plain:14
    scf_one graphite graphite_c100 150 40 --max-cycle 100 --variants $graphite_variants
    scf_one graphite graphite_s0.01_c100 150 40 --sigma 0.01 --max-cycle 100 \
        --variants $graphite_variants
    # Why the gradient of smeared graphite stops falling, with stock PySCF
    python scripts/check_gradient_floor.py --xc pbe > results/scf/floor_pbe.txt
    python scripts/check_gradient_floor.py --xc wb97x-rv --sigma 0.01 --max-cycle 35 \
        > results/scf/floor_wb97x-rv.txt
}


# 4. Time of one evaluation of the VV10 energy and potential, on the wB97X-rV densities
#    of stage 2. The longest cutoffs of the plain sum are those at which stage 1 found
#    its error to fall below 1e-6 and 1e-7 Ha per atom.
function time_one {
    system=$1
    shift 1
    python scripts/time_split.py data/wb97x-rv/$system.npz \
        --output data/time/${system}_time.npz "$@" > results/time/$system.txt
}

function time_all {
    time_one diamond --split-cutoffs 10,14,20 --plain-cutoffs 14,20,40,80,118,254
    time_one graphite --split-cutoffs 10,14,20 --plain-cutoffs 14,20,40,80,107,230
    time_one lithium --split-cutoffs 10,14,20 --plain-cutoffs 14,20,40,80,124,266
    time_one water-2.91 --split-cutoffs 6,10,14,20 --plain-cutoffs 6,10,14,20
}


# 5. Time of whole SCF calculations: wB97X-V (hybrid) and, if asked for, B97M-V (no
#    exact exchange). Arguments: system, cutoff of the plain sum, name of the SCF of
#    stage 3 whose energy is the reference, "both" or "hybrid", options of scf_time.py.
function scf_time_one {
    system=$1
    plain_cutoff=$2
    reference=$3
    functionals=$4
    shift 4
    python scripts/scf_time.py --system $system --xc wb97x-rv \
        --runs split:14,plain:$plain_cutoff --reference-file data/scf/${reference}_scf.npz \
        --output data/scf_time/${system}_wb97x-v.npz "$@" > logs/${system}_wb97x-v.scf_time.log
    if [ "$functionals" = "both" ]; then
        # No earlier SCF to compare with: the split at 40 bohr is run first as reference
        python scripts/scf_time.py --system $system --xc b97m-rv \
            --runs split:40,split:14,plain:$plain_cutoff \
            --output data/scf_time/${system}_b97m-v.npz "$@" \
            > logs/${system}_b97m-v.scf_time.log
    fi
}

function scf_time_all {
    scf_time_one diamond 118 diamond both
    # Smeared graphite stalls at a gradient of 1.45e-6 (check_gradient_floor.py)
    scf_time_one graphite 107 graphite_c100 both --conv-tol-grad 2e-6
    scf_time_one lithium 124 lithium both --kmesh 6,6,6
    scf_time_one water-2.91 14 water-2.91 hybrid
}


# 6. Tables and figures
function summaries {
    python scripts/summarize.py data/*_sums.npz > results/summary.txt
    python scripts/summarize_potential.py data/pbe/*_potential.npz \
        data/wb97x-rv/*_potential.npz > results/potential_summary.txt
    python scripts/summarize_scf.py > results/scf_summary.txt
    python scripts/summarize_time.py data/time/*_time.npz > results/time_summary.txt
    python scripts/summarize_scf_time.py data/scf_time/*.npz > results/scf_time_summary.txt
    python scripts/plot_results.py
}


case "$stage" in
    build) build ;;
    energy) energy ;;
    potential) potential ;;
    scf) scf ;;
    time) time_all ;;
    scf_time) scf_time_all ;;
    summaries) summaries ;;
    *) echo "give a stage: build, energy, potential, scf, time, scf_time or summaries"
       exit 1 ;;
esac
