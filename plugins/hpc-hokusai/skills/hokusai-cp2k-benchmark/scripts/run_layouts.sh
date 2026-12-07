# Helper for the CP2K layout benchmark; sourced by the stage scripts, do not run it.
# Needs from the job script: BENCH (the benchmark folder, holding inputs and these
# scripts), the job's run id (the scheduler's own when there is one; falls back to
# BENCH_RUN_ID or local-$(date +%s) for a local run), BENCH_START (epoch s when the
# job started) and BENCH_LIMIT_S (the job's --time in seconds); from the stage
# script: STAGE. The id/path below is data from the facility's scheduler row
# (hpc_codes/schedulers.py), filled in by cp2k_bench_input: every row names its
# own job id variable, so no run line ever guesses one or probes for a launcher.
#
#   run_layout <input.inp> <ranks> <threads> <rep> <timeout_s>
# Runs one CP2K step in a runs/<job-id>/<stage>/... folder of the same id, and
# appends "input ranks threads rep exit wall_s" to status.tsv in the stage folder.
# Returns 0 only if the cp2k step exited 0 and cp2k.out says PROGRAM ENDED. 124:
# the timeout killed it. 125: not started, little job time left. Multi-node jobs
# export BENCH_NODES=N (R ranks spread evenly, R/N per node). The launcher is
# the facility's CP2K_BENCH_LAUNCH, its {R} ranks, {T} threads, {N} nodes, {RPN}
# ranks per node and {NODEOPT} (srun's --nodes/--ntasks-per-node, or empty)
# filled in per layout.
#
#   stage_fail <message>
# Ends the stage with exit 1; the job script then stops before the next stage.

BENCH=${BENCH:?export BENCH (the benchmark folder) in the job script}
# Job id: the scheduler's own name for it, always (data: schedulers.py row).
# Usual rows the table knows: Slurm's own id, PBS's, Grid Engine's JOB_ID,
# PJM's, Bridge's, or BENCH_RUN_ID (local run, fallback local-$(date +%s)).
STAGEDIR=${BENCH}/runs/${SLURM_JOB_ID:?run inside the Slurm job}/${STAGE:?set STAGE first}
PY="/usr/bin/python3.12 -I ${BENCH}/parse_bench.py --cores=112"
BENCH_LAUNCH='srun --mpi=pmix --ntasks={R} --cpus-per-task={T} {NODEOPT} --cpu-bind=verbose,cores --distribution=block:block'
mkdir -p "${STAGEDIR}"
[ -f "${STAGEDIR}/status.tsv" ] || printf "input\tranks\tthreads\trep\texit\twall_s\n" > "${STAGEDIR}/status.tsv"

stage_fail() {
    echo "=== $(date '+%F %T') ${STAGE} FAILED: $*"
    exit 1
}

run_layout() {
    local inp=$1 R=$2 T=$3 rep=$4 tmo=$5
    local name
    name=$(basename "${inp}" .inp)
    local dir=${STAGEDIR}/${name}_${R}x${T}_r${rep}
    local t0 t1 status left
    t0=$(date +%s)

    # never start a run that could outlast the job: timeout + 30 s kill grace + 60 s margin
    left=$(( BENCH_LIMIT_S - (t0 - BENCH_START) ))
    if [ ${left} -lt $(( tmo + 90 )) ]; then
        echo "=== ${name} ${R}x${T} r${rep} NOT STARTED: ${left} s of job time left, run may need $(( tmo + 90 )) s"
        printf "%s\t%s\t%s\t%s\t125\t0\n" "${name}" "${R}" "${T}" "${rep}" >> "${STAGEDIR}/status.tsv"
        return 125
    fi

    local nodeopt=""
    if [ "${BENCH_NODES:-1}" -gt 1 ]; then
        [ $(( R % BENCH_NODES )) -eq 0 ] || { echo "=== ${R} ranks do not divide over ${BENCH_NODES} nodes"; return 1; }
        nodeopt="--nodes=${BENCH_NODES} --ntasks-per-node=$(( R / BENCH_NODES ))"
    fi

    local N=${BENCH_NODES:-1} launch=${BENCH_LAUNCH}
    launch=${launch//\{RPN\}/$(( R / N ))}; launch=${launch//\{R\}/${R}}; launch=${launch//\{T\}/${T}}
    launch=${launch//\{N\}/${N}}; launch=${launch//\{NODEOPT\}/${nodeopt}}

    mkdir -p "${dir}" && cp "${BENCH}/inputs/${inp}" "${dir}/" || return 1
    echo "=== $(date '+%F %T') ${name}: ${R} ranks x ${T} threads${nodeopt:+ (${nodeopt})}, rep ${rep}, timeout ${tmo} s"
    # BENCH_RANKS: the layout for dryrun.sh's stub launcher; CP2K does not read it
    ( cd "${dir}" &&
      OMP_NUM_THREADS=${T} OMP_PLACES=cores OMP_PROC_BIND=close BENCH_RANKS=${R} \
      timeout --signal=TERM --kill-after=30 "${tmo}" \
      ${launch} cp2k.psmp -i "${inp}" -o cp2k.out 2> srun.err )
    status=$?
    t1=$(date +%s)
    if [ ${status} -eq 0 ] && ! grep -q "PROGRAM ENDED AT" "${dir}/cp2k.out" 2> /dev/null; then
        echo "    WARNING: exit 0 but no PROGRAM ENDED in ${dir}/cp2k.out"
        status=1
    fi
    printf "%s\t%s\t%s\t%s\t%s\t%s\n" "${name}" "${R}" "${T}" "${rep}" "${status}" "$((t1 - t0))" \
        >> "${STAGEDIR}/status.tsv"

    echo "    exit ${status}, wall $((t1 - t0)) s"
    grep -m 3 "cpu-bind=MASK" "${dir}/srun.err" | sed 's/^/    /'
    grep -E "Number of threads for this process|Total number of message passing" "${dir}/cp2k.out" \
        | sort -u | sed 's/^/    /'
    return ${status}
}
