import pathlib
import re
import subprocess
import tempfile
from unittest.mock import patch

LABEL = 'machine_probe counts physical cores over all sockets and does not return the full flag list (TG-MP7)'


def machine_probe_counts_all_sockets_and_trims_flags():
    """TG-MP7, seen in the 2026-12-09 live HOKUSAI probe: cpu.cores was 1
    (nproc under the login node's affinity limit) beside threads 224 on a
    2-socket Xeon 8480+ (2 x 56 cores). The scan now counts distinct
    (physical id, core id) pairs of /proc/cpuinfo. No raw cpuinfo of that
    probe was recorded, so the cpuinfo here is built from its recorded
    facts: 224 logical CPUs, 2 sockets, 56 cores per socket, 2 threads each.
    The tool output also drops the ~150-flag list (flags_n counts it)."""
    from hpc_codes import machine_probe

    line = next(l for l in machine_probe.SCAN.splitlines() if "physical id" in l and "awk" in l)
    recs = []
    for cpu in range(224):
        sock, core = (cpu // 56) % 2, cpu % 56
        recs.append(f"processor\t: {cpu}\nphysical id\t: {sock}\ncpu cores\t: 56\ncore id\t\t: {core}\n")
    with tempfile.TemporaryDirectory() as d:
        info = pathlib.Path(d) / "cpuinfo"
        info.write_text("\n".join(recs))
        body = line.replace("/proc/cpuinfo", str(info)).strip()
        out = subprocess.run(["bash", "-c", body.replace("M_CPU_CORES=$(", "echo $(", 1)],
                             capture_output=True, text=True).stdout.strip()
    assert out == "112", out

    # flags: parse keeps them (route matching), the tool output trims them
    scan = "M_ARCH=x86_64\nM_CPU_FLAGS=fpu avx512f " + " ".join(f"f{i}" for i in range(150)) + \
           "\nM_CPU_CORES=112\nM_CPU_THREADS=224\n"
    with patch("hpc_agent_core.config.require_facility_configuration"), \
         patch("hpc_agent_core.middleware.run_command", return_value=scan):
        cpu = machine_probe.probe("hokusai")["machine"]["cpu"]
    assert "flags" not in cpu and cpu["flags_n"] == 152, cpu.keys()
    assert cpu["interesting_flags"]["avx512f"] is True and cpu["cores"] == 112
