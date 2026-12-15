"""machine_probe: the hardware, toolchain and scheduler facts of one node.

What the Mac cp2k-mac-install preflight.sh checked by hand (arch, cores, RAM,
free disk, compilers, ld, cmake, brew, conda active) plus the inventory's
missing probe (CPU flags incl. avx512/sve, NUMA, GPUs: model/memory/driver/
CUDA, glibc, MPI flavour and PMI, BLAS/MKL, nvcc, module avail, spack find,
conda, uv, binutils). One read-only command per node, nothing written.

Used two ways: facility_probe runs this scan inside its own single login-node
command (`machine` section of its facts JSON), and the machine_probe tool runs
the scan alone. Local "this machine" works by pointing a facility's ssh at
localhost (env_check's target "local" pattern; no separate code path).

This module never installs, never builds, never marks a plan used, and never
touches ~/.hpc-agent.
"""
from __future__ import annotations

import subprocess

#: printed by the scan: KEY=value lines (values on one line, empty when absent)
#: keys ending in _N are counts; *_PATH are paths; *_AVAIL/_INSTALLED are
#: space-collapsed lists so the whole output stays one line per fact.
SCAN = r'''
echo "M_OS=$(uname -s 2>/dev/null)"
echo "M_KERNEL=$(uname -r 2>/dev/null)"
echo "M_ARCH=$(uname -m 2>/dev/null)"
if [ -r /etc/os-release ]; then
  v=$(sed -n 's/^PRETTY_NAME="\(.*\)"$/\1/p' /etc/os-release); echo "M_OS_PRETTY=$v"
elif command -v sw_vers >/dev/null 2>&1; then
  echo "M_OS_PRETTY=macOS $(sw_vers -productVersion 2>/dev/null)"
fi
if [ -r /proc/cpuinfo ] && grep -q 'model name' /proc/cpuinfo 2>/dev/null; then
  M_CPU_MODEL=$(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //')
  M_CPU_FLAGS=$(grep -m1 '^flags' /proc/cpuinfo | sed 's/^flags.*: //')
  M_CPU_THREADS=$(grep -c '^processor' /proc/cpuinfo 2>/dev/null)
  # physical cores = distinct (socket, core) pairs; nproc honours the login
  # node's affinity limit (1 on HOKUSAI) and "cpu cores" is per socket
  M_CPU_CORES=$(awk '/^physical id/{p=$NF} /^core id/{print p"/"$NF}' /proc/cpuinfo 2>/dev/null | sort -u | wc -l | tr -d ' ')
  [ "${M_CPU_CORES:-0}" -gt 0 ] 2>/dev/null || M_CPU_CORES=
elif command -v sysctl >/dev/null 2>&1; then
  M_CPU_MODEL=$(sysctl -n machdep.cpu.brand_string 2>/dev/null)
  M_CPU_FLAGS="$(sysctl -n machdep.cpu.features 2>/dev/null) $(sysctl -n machdep.cpu.leaf7_features 2>/dev/null)"
  M_CPU_THREADS=$(sysctl -n hw.logicalcpu 2>/dev/null)
  M_CPU_CORES=$(sysctl -n hw.physicalcpu 2>/dev/null)
fi
[ -n "${M_CPU_MODEL:-}" ] && echo "M_CPU_MODEL=$M_CPU_MODEL"
[ -n "${M_CPU_FLAGS:-}" ] && echo "M_CPU_FLAGS=$M_CPU_FLAGS"
if [ -r /proc/meminfo ]; then M_RAM_MB=$(awk '/MemTotal/{printf "%d", $2/1024}' /proc/meminfo); fi
if [ -z "${M_RAM_MB:-}" ] && command -v sysctl >/dev/null 2>&1; then
  M_RAM_MB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1048576 ))
fi
[ -n "${M_RAM_MB:-}" ] && echo "M_RAM_MB=$M_RAM_MB"
if command -v nproc >/dev/null 2>&1 && [ -z "${M_CPU_CORES:-}" ]; then M_CPU_CORES=$(nproc 2>/dev/null); fi
[ -n "${M_CPU_CORES:-}" ] && echo "M_CPU_CORES=$M_CPU_CORES"
[ -n "${M_CPU_THREADS:-}" ] && echo "M_CPU_THREADS=$M_CPU_THREADS"
if [ -r /sys/devices/system/node ]; then
  n=$(ls -1 /sys/devices/system/node 2>/dev/null | grep -c '^node[0-9]'); echo "M_NUMA_NODES=$n"
fi
echo "M_DISK_FREE_MB=$(df -Pk / 2>/dev/null | awk 'NR==2{printf "%d", $4/1024}')"
if command -v ldd >/dev/null 2>&1; then
  v=$(ldd --version 2>&1 | head -n 1); echo "M_GLIBC=$v"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null |
    while IFS=',' read -r name mem drv; do
      echo "M_GPU_MODEL=$(echo "$name" | sed 's/^ *//')"
      echo "M_GPU_MEM_MB=$(echo "$mem" | sed 's/ *MiB//' | tr -d ' ')"
      echo "M_GPU_DRIVER=$(echo "$drv" | sed 's/^ *//')"
    done
  echo "M_GPU_CUDA=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9.]*\).*/\1/p' | head -n 1)"
fi
for t in gcc cc g++; do
  if command -v "$t" >/dev/null 2>&1; then
    echo "M_CC_PATH=$(command -v $t)"
    echo "M_CC_VERSION=$($t --version 2>/dev/null | head -n 1)"; break
  fi
done
for t in gfortran flang ifort; do
  if command -v "$t" >/dev/null 2>&1; then
    echo "M_FC_PATH=$(command -v $t)"
    echo "M_FC_VERSION=$($t --version 2>/dev/null | head -n 1)"; break
  fi
done
if command -v mpicc >/dev/null 2>&1; then
  MPI_BIN=$(command -v mpicc); echo "M_MPI_PATH=$MPI_BIN"
  echo "M_MPI_VERSION=$(mpicc --version 2>/dev/null | head -n 1)"
  w=$(mpicc -show 2>/dev/null); echo "M_MPI_FLAVOUR=$w"
  if command -v ompi_info >/dev/null 2>&1; then
    echo "M_MPI_KIND=Open MPI"
  elif command -v mpichversion >/dev/null 2>&1; then
    echo "M_MPI_KIND=MPICH"
  elif printf '%s' "$w" | grep -qi intel; then
    echo "M_MPI_KIND=Intel MPI"
  elif printf '%s' "$w" | grep -qi openmpi; then
    echo "M_MPI_KIND=Open MPI"
  fi
  if [ -n "$MPI_BIN" ]; then
    g=$(ldd "$MPI_BIN" 2>/dev/null | grep -Eo 'libpmix|libpmi2|libpmi\b' | head -n 1)
    echo "M_MPI_PMI=${g:-unknown}"
  fi
fi
if [ -n "$MKLROOT" ]; then echo "M_MKLROOT=$MKLROOT"; fi
if [ -r /etc/ld.so.cache ] && command -v ldconfig >/dev/null 2>&1; then
  echo "M_BLAS=$(ldconfig -p 2>/dev/null | grep -m1 -E 'libopenblas|libblas|libmkl_core' | sed 's/.*: //;s/ .*//')"
fi
if command -v nvcc >/dev/null 2>&1; then
  echo "M_NVCC_PATH=$(command -v nvcc)"
  echo "M_NVCC_VERSION=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
fi
if type module >/dev/null 2>&1; then
  echo "M_MODULE_CMD=module"
  echo "M_MODULE_AVAIL=$(module avail 2>&1 | head -n 40 | tr '\n' ' ')"
fi
if command -v spack >/dev/null 2>&1; then
  echo "M_SPACK_PATH=$(command -v spack)"
  echo "M_SPACK_INSTALLED=$(spack find --format '{name}@{version}' 2>/dev/null | head -n 40 | tr '\n' ' ')"
fi
if command -v conda >/dev/null 2>&1; then
  echo "M_CONDA_PATH=$(command -v conda)"; echo "M_CONDA_ENV=${CONDA_DEFAULT_ENV:-}"
fi
if command -v uv >/dev/null 2>&1; then echo "M_UV_PATH=$(command -v uv)"; fi
if command -v cmake >/dev/null 2>&1; then
  echo "M_CMAKE_PATH=$(command -v cmake)"
  echo "M_CMAKE_VERSION=$(cmake --version 2>/dev/null | head -n 1)"
fi
if command -v ld >/dev/null 2>&1; then echo "M_LD_PATH=$(command -v ld)"; fi
if command -v ld >/dev/null 2>&1; then
  echo "M_BINUTILS=$(ld --version 2>/dev/null | head -n 1)"
fi
if command -v brew >/dev/null 2>&1; then echo "M_BREW_PATH=$(command -v brew)"; fi
for t in sbatch squeue qsub qconf bsub pjsub; do
  if command -v "$t" >/dev/null 2>&1; then echo "M_SCHED_${t}=$(command -v $t)"; fi
done
echo "M_DONE=1"
'''

#: the key names the scan prints, in print order (for fixtures and checks)
KEYS = ("M_OS M_KERNEL M_ARCH M_OS_PRETTY M_CPU_MODEL M_CPU_FLAGS M_CPU_THREADS M_CPU_CORES "
        "M_RAM_MB M_NUMA_NODES M_DISK_FREE_MB M_GLIBC M_GPU_MODEL M_GPU_MEM_MB M_GPU_DRIVER "
        "M_GPU_CUDA M_CC_PATH M_CC_VERSION M_FC_PATH M_FC_VERSION M_MPI_PATH M_MPI_VERSION "
        "M_MPI_FLAVOUR M_MPI_KIND M_MPI_PMI M_MKLROOT M_BLAS M_NVCC_PATH M_NVCC_VERSION "
        "M_MODULE_CMD M_MODULE_AVAIL M_SPACK_PATH M_SPACK_INSTALLED M_CONDA_PATH M_CONDA_ENV "
        "M_UV_PATH M_CMAKE_PATH M_CMAKE_VERSION M_LD_PATH M_BINUTILS M_BREW_PATH "
        "M_SCHED_sbatch M_SCHED_squeue M_SCHED_qsub M_SCHED_qconf M_SCHED_bsub M_SCHED_pjsub").split()

#: the CPU flags that decide a build route (kept even when the full list is long)
FLAG_EXTRA = ("avx512f", "avx512fp16", "sve", "sve2", "neon", "amx_tile")


def scan_lines() -> str:
    """The read-only scan as one shell body (no redirect into a file, no rm)."""
    return SCAN


def parse(lines: list[str]) -> dict:
    """The machine facts JSON from the scan's KEY=value lines. Unknown keys
    and unparseable values become None / empty groups; nothing raises."""
    raw = {}
    all_vals = {}
    for line in lines:
        if "=" in line and line.startswith("M_"):
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip()
            raw[k] = v
            all_vals.setdefault(k, []).append(v)
    def s(key):
        v = raw.get(key) or None
        return v if v else None

    flags = (s("M_CPU_FLAGS") or "").split()
    models = all_vals.get("M_GPU_MODEL") or []
    gpus = [{"model": m,
             "memory_mb": _num((all_vals.get("M_GPU_MEM_MB") or [""])[i] or None),
             "driver": (all_vals.get("M_GPU_DRIVER") or [None] * len(models))[i]}
            for i, m in enumerate(models) if m]
    on_node = ("slurm" if s("M_SCHED_sbatch") else
               "pjm" if s("M_SCHED_pjsub") else
               "lsf" if s("M_SCHED_bsub") else
               # Grid Engine has qsub too; qconf is its own
               "gridengine" if s("M_SCHED_qsub") and s("M_SCHED_qconf") else
               "pbs" if s("M_SCHED_qsub") else
               "none/local")
    return {
        "arch": s("M_ARCH"),
        "os": s("M_OS"),
        "os_pretty": s("M_OS_PRETTY"),
        "kernel": s("M_KERNEL"),
        "cpu": {"model": s("M_CPU_MODEL"), "flags": flags, "interesting_flags":
                {f: f in flags for f in FLAG_EXTRA},
                "avx512": any(f.startswith("avx512") for f in flags),
                "sve": any(f.startswith("sve") for f in flags),
                "cores": _num(s("M_CPU_CORES")), "threads": _num(s("M_CPU_THREADS")),
                "numa_nodes": _num(s("M_NUMA_NODES"))},
        "memory_mb": _num(s("M_RAM_MB")),
        "disk_free_mb": _num(s("M_DISK_FREE_MB")),
        "glibc": s("M_GLIBC"),
        "gpus": gpus,
        "gpu_cuda": s("M_GPU_CUDA"),
        "toolchain": {
            "cc": {"path": s("M_CC_PATH"), "version": s("M_CC_VERSION")},
            "fc": {"path": s("M_FC_PATH"), "version": s("M_FC_VERSION")},
            "mpi": {"path": s("M_MPI_PATH"), "version": s("M_MPI_VERSION"),
                    "flavour": s("M_MPI_FLAVOUR"), "kind": s("M_MPI_KIND"),
                    "pmi": s("M_MPI_PMI")},
            "blas": {"path": s("M_BLAS"), "mklroot": s("M_MKLROOT")},
            "nvcc": {"path": s("M_NVCC_PATH"), "version": s("M_NVCC_VERSION")},
            "module_cmd": s("M_MODULE_CMD"), "module_avail": s("M_MODULE_AVAIL"),
            "spack": {"path": s("M_SPACK_PATH"), "installed": s("M_SPACK_INSTALLED")},
            "conda": {"path": s("M_CONDA_PATH"), "env": s("M_CONDA_ENV")},
            "uv": s("M_UV_PATH"),
            "cmake": {"path": s("M_CMAKE_PATH"), "version": s("M_CMAKE_VERSION")},
            "ld": s("M_LD_PATH"),
            "binutils": s("M_BINUTILS"),
            "brew": s("M_BREW_PATH"),
        },
        "scheduler": {"slurm": bool(s("M_SCHED_sbatch")), "pbs": on_node == "pbs",
                      "pjm": bool(s("M_SCHED_pjsub")), "lsf": bool(s("M_SCHED_bsub")),
                      "on_node": on_node},
    }


def _num(v):
    try:
        return int(str(v).replace(",", "").split()[0])
    except (ValueError, TypeError, IndexError):
        return None


def probe(facility: str, local: bool = False) -> dict:
    """The machine facts of one node. Read-only: one command, nothing written.

    local=True runs the same body in a local bash (this machine, no config
    needed — env_check's target "local" pattern); otherwise it runs on the
    facility's login node through run_command like every other check.
    """
    if not local:
        from hpc_agent_core import config
        config.require_facility_configuration(facility)
    body = f"( {scan_lines()} ) </dev/null 2>&1"
    if local:
        out = subprocess.run(["bash", "-c", body], capture_output=True, text=True, timeout=120)
        text = out.stdout + out.stderr
    else:
        from hpc_agent_core.middleware import run_command
        text = run_command(facility, body, timeout=120)
    machine = parse(text.splitlines())
    # the full ~150-flag list is output bloat; interesting_flags keeps the
    # decisive ones and flags_n says how many the node has (TG-MP7)
    flags = machine["cpu"].pop("flags", None) or []
    machine["cpu"]["flags_n"] = len(flags)
    return {"facility": facility, "node": "local" if local else "login",
            "machine": machine}
