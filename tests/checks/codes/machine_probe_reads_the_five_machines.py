import json
import os
import pathlib
import tempfile
from unittest.mock import patch
from checks._common import no_user_config, ROOT

LABEL = 'machine_probe reads hardware, toolchain and scheduler facts from all five BRIEF machines'

FIXTURES = pathlib.Path(ROOT) / "tests" / "fixtures" / "machine_probe"


def _fixture(name: str) -> str:
    return (FIXTURES / f"{name}.scan").read_text()


def machine_probe_reads_the_five_machines():
    """machine_probe is read-only (one command, nothing written), works
    through run_command and on this machine, and its facts JSON honours the
    recorded probe outputs for all five machines in the prep-dev brief: Mac
    arm64, verlet 2xP100 (no scheduler), DGX Spark aarch64 GB10, HOKUSAI
    (Slurm+modules), PARAM Seva (Open MPI 5, no PMI2 on compute). Task T1
    of the machine-prep inventory: hardware + toolchain + scheduler in one
    facts JSON, extended into facility_probe rather than forked."""
    from hpc_codes import machine_probe, probe, server

    assert {"M_ARCH", "M_CPU_MODEL", "M_CPU_FLAGS", "M_MPI_PMI", "M_GLIBC",
            "M_GPU_MODEL", "M_DISK_FREE_MB"} <= set(machine_probe.KEYS)

    # --- parse the five machine fixtures --------------------------------
    mac = machine_probe.parse(_fixture("mac-arm64").splitlines())
    assert mac["arch"] == "arm64" and mac["os"] == "Darwin", mac["arch"]
    assert mac["os_pretty"].startswith("macOS"), mac["os_pretty"]
    assert mac["cpu"]["cores"] == 12 and mac["cpu"]["threads"] == 16, mac["cpu"]
    assert mac["cpu"]["interesting_flags"]["neon"] is True
    assert mac["cpu"]["interesting_flags"]["avx512f"] is False
    assert mac["memory_mb"] == 36864 and mac["disk_free_mb"] == 102400
    assert mac["gpus"][0]["model"] == "Apple M3 Max"
    assert mac["toolchain"]["fc"]["path"].endswith("gfortran-14")
    assert mac["toolchain"]["mpi"]["kind"] == "Open MPI"
    assert mac["toolchain"]["brew"] == "/opt/homebrew/bin/brew"
    assert mac["toolchain"]["binutils"]
    assert mac["scheduler"]["on_node"] == "none/local"

    verlet = machine_probe.parse(_fixture("verlet-2xP100").splitlines())
    assert verlet["arch"] == "x86_64" and verlet["os"] == "Linux"
    assert "Xeon" in verlet["cpu"]["model"]
    assert verlet["cpu"]["avx512"] is True and verlet["cpu"]["interesting_flags"]["avx512f"] is True
    assert verlet["cpu"]["cores"] == 40 and verlet["cpu"]["threads"] == 80
    assert verlet["cpu"]["numa_nodes"] == 2
    assert verlet["memory_mb"] == 190887
    assert len(verlet["gpus"]) == 2, verlet["gpus"]
    assert verlet["gpus"][0]["model"] == "Tesla P100-PCIE-16GB"
    assert verlet["gpus"][0]["memory_mb"] == 16384
    assert verlet["gpu_cuda"] == "12.0"
    assert verlet["toolchain"]["cc"]["path"] == "/usr/bin/gcc"
    assert verlet["toolchain"]["mpi"]["kind"] == "Open MPI"
    assert verlet["toolchain"]["mpi"]["pmi"] == "libpmix"
    assert verlet["toolchain"]["blas"]["path"] == "libopenblas.so.0"
    assert verlet["toolchain"]["binutils"] == "GNU ld (GNU Binutils for Ubuntu) 2.38"
    assert verlet["scheduler"] == {"slurm": False, "pbs": False, "pjm": False, "lsf": False,
                                   "on_node": "none/local"}, verlet["scheduler"]

    spark = machine_probe.parse(_fixture("dgx-spark-gb10").splitlines())
    assert spark["arch"] == "aarch64" and spark["os"] == "Linux"
    assert spark["os_pretty"] == "Ubuntu 24.04.4 LTS"
    assert "GB10" in spark["cpu"]["model"] and spark["cpu"]["cores"] == 20
    assert spark["cpu"]["interesting_flags"]["neon"] is False
    assert "asimd" in spark["cpu"]["flags"] and "sha3" in spark["cpu"]["flags"]
    assert spark["memory_mb"] == 123207 and spark["disk_free_mb"] == 1536000
    assert spark["gpus"][0]["model"] == "NVIDIA GB10"
    assert spark["gpus"][0]["driver"] == "580.142.03"
    assert spark["gpu_cuda"] == "12.8"
    assert spark["toolchain"]["mpi"] == {"path": None, "version": None, "flavour": None,
                                         "kind": None, "pmi": None}, spark["toolchain"]["mpi"]
    assert spark["toolchain"]["uv"] is None and spark["toolchain"]["conda"]["path"] is None
    assert spark["scheduler"]["on_node"] == "none/local"

    hokusai = machine_probe.parse(_fixture("hokusai-login").splitlines())
    assert hokusai["arch"] == "x86_64" and "H100" in hokusai["gpus"][0]["model"]
    assert hokusai["cpu"]["cores"] == 112
    assert hokusai["glibc"] == "ldd (GNU libc) 2.28"
    assert hokusai["toolchain"]["mpi"]["kind"] == "Open MPI"
    assert hokusai["toolchain"]["blas"]["mklroot"] == "/opt/intel/oneapi/mkl/latest"
    assert hokusai["toolchain"]["nvcc"]["version"] == "12.4"
    assert "OpenMPI" in hokusai["toolchain"]["module_avail"]
    assert hokusai["toolchain"]["spack"]["path"] == "/opt/ohpc/spack/bin/spack"
    assert hokusai["toolchain"]["conda"]["path"] is None
    assert hokusai["scheduler"]["slurm"] is True
    assert hokusai["scheduler"]["on_node"] == "slurm"

    seva = machine_probe.parse(_fixture("seva-login").splitlines())
    assert seva["arch"] == "x86_64" and seva["os"] == "Linux"
    assert seva["cpu"]["cores"] == 2 and seva["memory_mb"] == 7589
    assert "openmpi-5.0.4" in seva["toolchain"]["mpi"]["path"]
    assert seva["toolchain"]["mpi"]["kind"] == "Open MPI"
    # the Seva lesson: Open MPI 5 has no PMI2 -> mpirun, not srun
    assert seva["toolchain"]["mpi"]["pmi"] in ("libpmix", "unknown"), seva["toolchain"]["mpi"]["pmi"]
    assert seva["toolchain"]["uv"] == "/home/user/.local/bin/uv"
    assert seva["scheduler"]["on_node"] == "none/local"

    # poor lines survive as facts, not crashes
    assert machine_probe.parse([])["arch"] is None
    assert machine_probe.parse(["M_ARCH=x86_64", "M_CPU_THREADS=oops"])["cpu"]["threads"] is None

    # --- one read-only command per node ---------------------------------
    import hpc_agent_core.middleware as mw
    sent = []

    def reply(text):
        def run(facility, cmd, timeout=None):
            sent.append(cmd)
            return text
        return run

    with tempfile.TemporaryDirectory() as tmp:
        cfg = pathlib.Path(tmp) / "hokusai.json"
        cfg.write_text(json.dumps({"ssh": {"host": "hokusai.example"}}))
        env = {k: v for k, v in os.environ.items() if k not in ("HOKUSAI_HOST", "HPC_SUBMIT_GUARD")}
        env.update(HOME=tmp, HOKUSAI_CONFIG=str(cfg), HPC_SUBMIT_GUARD="")
        with patch.dict(os.environ, env, clear=True), \
                patch.object(mw, "run_command", reply(_fixture("hokusai-login"))):
            got = server.machine_probe("hokusai")
        assert got["facility"] == "hokusai" and got["node"] == "login"
        assert got["machine"]["arch"] == "x86_64", sorted(got["machine"])
        assert len(sent) == 1, sent
        body = sent[0]
        # the ported preflight + the inventory's missing probe
        for need in ("nvidia-smi", "ldd --version", "module avail", "spack find",
                     "gcc cc g++", "ld --version", "uname -m", "df -Pk"):
            assert need in body, (need, body)
        for bad in ("rm ", "mkdir", "> ~", ">>", "tee ", "touch "):
            assert bad not in body, (bad, body)

        def reply_text(facility, cmd, timeout=None):
            return ("PY_PATH=/usr/bin/python3.12\nPY_VERSION=3.12.4\nNET_CODE=200\n"
                    + _fixture("hokusai-login"))
        with patch.dict(os.environ, env, clear=True), \
                patch.object(probe, "run_command", reply_text):
            p = server.facility_probe("hokusai")
        assert "machine" in p, sorted(p)
        m = p["machine"]
        assert m["node"] == "login" and m["arch"] == "x86_64"
        assert m["cpu"]["cores"] == 112 and m["gpus"][0]["model"] == "NVIDIA H100"
        assert m["scheduler"]["slurm"] is True

    # --- this machine (local): the real scan, same code path, local bash
    local = machine_probe.probe("hokusai", local=True)
    assert local["node"] == "local" and isinstance(local["machine"]["arch"], str)
    assert local["machine"]["cpu"]["cores"] >= 1

    # --- an unconfigured facility stops before the cluster --------------
    with no_user_config("hokusai"):
        try:
            server.machine_probe("hokusai")
        except RuntimeError as e:
            assert "not configured yet" in str(e), e
        else:
            raise AssertionError("machine_probe ran on an unconfigured facility")
