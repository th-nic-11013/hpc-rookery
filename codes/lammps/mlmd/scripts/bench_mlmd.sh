#!/bin/bash
# Time LAMMPS MLMD inputs at several layouts in one job: the MLMD benchmark
# (launch_plan run_type="benchmark", code="lammps"; then lammps_bench_records).
# Replaces the hand-written drivers of the GPU/CPU benchmark (2026-11-29/30:
# stage2/matrix.sh, cpu-layouts/run_layouts.sh).
#
# Run from the benchmark folder. Each case is a folder cases/<case>/ with one
# in.lmp (hyogo lammps_make_input mode "time": an untimed warm-up, then the
# timed run) and the files it reads (the .data file).
#
# Environment (launch_plan's job_spec sets all but CASES):
#   LMP            the lmp binary
#   LMP_ARGS       optional: switches every run needs before -in (the pack's
#                  LAMMPS_RUN_ARGS, e.g. a KOKKOS build's); unset for none
#   LAYOUTS        space-separated "RxT" (R ranks x T threads) or "CxRxT"
#                  (C copies of RxT side by side, e.g. 2x1x56: one per socket)
#   BENCH_LIMIT_S  the job's walltime in s: a layout slot that could not
#                  finish in what is left is not started
#   RUN_TIMEOUT    s per run (a slot of copies counts once)
#   BENCH_SCHED    the facility's scheduler (slurm, pbs, ..., none/local)
#   BENCH_RUN      the launcher for one run, with {R} and {T}; unset for none/local
#   CASES          optional: the case folders to run (default every cases/*/)
#
# Writes runs/<layout>/<case>/[<copy>/]log.lammps and bench.tsv, one row per
# run: case layout copy copies ranks threads status loop_s steps s_per_step
# natoms gpu_mem_mib. loop_s and steps are the LAST "Loop time" line (the
# timed run, warm-up excluded); status is ok, error (an ERROR line),
# unfinished (no "Total wall time"), timeout, exit<N> or not_started.
# Exit 0 only when every run is ok.
set -u
START=$(date +%s)
: "${LMP:?set LMP, the lmp binary}" "${LAYOUTS:?set LAYOUTS, e.g. 1x56 1x28 2x1x56}"
LIMIT=${BENCH_LIMIT_S:-3600}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
# How one run starts is data: launch_plan sets BENCH_SCHED (the facility's
# scheduler row, hpc_codes/schedulers.py) and BENCH_RUN, that row's launcher
# with {R} and {T} per layout. Only BENCH_SCHED=none/local runs the binary
# itself; nothing is guessed from the job's environment or PATH.
if [ -n "${BENCH_RUN:-}" ]; then
    RUN="${BENCH_RUN}"
elif [ "${BENCH_SCHED:-}" = "none/local" ]; then
    RUN=""
else
    echo "no launcher: run this with launch_plan's environment (BENCH_SCHED, BENCH_RUN), or set BENCH_SCHED=none/local on a machine without a scheduler" >&2
    exit 2
fi
[ -d cases ] || { echo "no cases/ folder here ($(pwd))" >&2; exit 2; }
CASES=${CASES:-$(cd cases && ls -d -- */ 2>/dev/null | tr -d /)}
[ -n "${CASES}" ] || { echo "cases/ has no case folders" >&2; exit 2; }
TSV=bench.tsv
[ -f "$TSV" ] || printf 'case\tlayout\tcopy\tcopies\tranks\tthreads\tstatus\tloop_s\tsteps\ts_per_step\tnatoms\tgpu_mem_mib\n' > "$TSV"
GPU=0
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && GPU=1
echo "=== $(date) scheduler ${BENCH_SCHED:-?} on $(hostname): cases ${CASES//$'\n'/ }; layouts ${LAYOUTS}; gpu ${GPU}"

run_one() {  # run_one <dir> <case> <layout> <copy> <copies> <ranks> <threads>
    local d=$1 c=$2 lay=$3 copy=$4 n=$5 R=$6 T=$7 ec=0 mem="" sampler="" status loop steps natoms sps
    mkdir -p "$d" && cp -r cases/"$c"/. "$d"/
    if [ "$GPU" = 1 ]; then
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$d/gpumem.txt" 2>/dev/null &
        sampler=$!
    fi
    local launch=${RUN}
    launch=${launch//\{R\}/${R}}; launch=${launch//\{T\}/${T}}   # this layout's ranks/threads
    ( cd "$d" && OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T timeout "$RUN_TIMEOUT" \
        ${launch} "$LMP" ${LMP_ARGS:-} -in in.lmp -log log.lammps -screen none 2> srun.err ) || ec=$?
    if [ -n "$sampler" ]; then
        kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
        mem=$(sort -n "$d/gpumem.txt" 2>/dev/null | tail -1)
    fi
    # "Loop time of 62.597 on 28 procs for 2000 steps with 456 atoms": the last one is the timed run
    read -r loop steps natoms < <(awk '/^Loop time of/{l=$4; s=$9; a=$12} END{print l+0, s+0, a+0}' \
                                  "$d/log.lammps" 2>/dev/null || echo "0 0 0")
    if [ "$ec" = 124 ]; then status=timeout
    elif grep -q '^ERROR' "$d/log.lammps" 2>/dev/null; then status=error
    elif [ "$ec" != 0 ]; then status=exit$ec
    elif ! grep -q '^Total wall time' "$d/log.lammps" 2>/dev/null; then status=unfinished
    else status=ok; fi
    sps=$(awk -v l="${loop:-0}" -v s="${steps:-0}" 'BEGIN{if (s > 0) printf "%.6f", l / s; else printf ""}')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$c" "$lay" "$copy" "$n" "$R" "$T" \
        "$status" "${loop:-0}" "${steps:-0}" "$sps" "${natoms:-0}" "$mem" >> "$TSV"
    echo "$(date +%T) $d: $status, ${loop:-0} s / ${steps:-0} steps"
    [ "$status" = ok ]
}

rc=0
for c in ${CASES}; do
    [ -f "cases/$c/in.lmp" ] || { echo "cases/$c has no in.lmp" >&2; rc=1; continue; }
    for lay in ${LAYOUTS}; do
        IFS=x read -r -a f <<< "$lay"
        if [ "${#f[@]}" = 3 ]; then n=${f[0]}; R=${f[1]}; T=${f[2]}
        elif [ "${#f[@]}" = 2 ]; then n=1; R=${f[0]}; T=${f[1]}
        else echo "layout $lay is not RxT or CxRxT" >&2; rc=1; continue; fi
        left=$(( LIMIT - ($(date +%s) - START) ))
        if [ "$left" -lt $(( RUN_TIMEOUT + 60 )) ]; then
            for ((i = 0; i < n; i++)); do
                printf '%s\t%s\t%s\t%s\t%s\t%s\tnot_started\t0\t0\t\t0\t\n' "$c" "$lay" \
                    "$([ "$n" = 1 ] && echo - || printf "\\x$(printf %x $((97 + i)))")" "$n" "$R" "$T" >> "$TSV"
            done
            echo "$(date +%T) $lay/$c: NOT STARTED (${left} s left, a run may take ${RUN_TIMEOUT} s)"
            rc=1; continue
        fi
        if [ "$n" = 1 ]; then
            run_one "runs/$lay/$c" "$c" "$lay" - 1 "$R" "$T" || rc=1
        else
            pids=()
            for ((i = 0; i < n; i++)); do
                copy=$(printf "\\x$(printf %x $((97 + i)))")      # a, b, c, ...
                run_one "runs/$lay/$c/$copy" "$c" "$lay" "$copy" "$n" "$R" "$T" & pids+=($!)
            done
            for p in "${pids[@]}"; do wait "$p" || rc=1; done
        fi
    done
done
echo "=== $(date) done (status ${rc}); read bench.tsv with lammps_bench_records"
exit ${rc}
