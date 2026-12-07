import re
from checks._common import ROOT

LABEL = 'the build skills carry the lessons of real builds, and every reference they name exists'

# the lessons of the machine-prep inventory §2 (2026-12-07), by a word each cannot do without
LESSONS = {
    "cp2k/build/references/routes.md": (
        "libevent", "--disable-python", "-mno-avx512fp16", "MKLROOT", "3128", "465/465", "14.7", "ELPA",
        "-j 32", "ulimit -s", "retrieve_package", "login node", "PMI2", "3.9", "gfortran", "`ld`",
        "DBCSR 2.10", "wignernj", "TMPDIR=/tmp"),
    "lammps/build/references/lessons.md": (
        "ad hoc", "torch.utils.cmake_prefix_path", "CUDAToolkit_ROOT", "device cuda", "cuEquivariance",
        "2.6+cu126", "12.6 toolkit", "conda-forge", "only on verlet", "NVHPC 24.3", "login03",
        "only some login nodes", "ulimit -s unlimited"),
    "mace/install/references/lessons.md": (
        "fpsample", "env_install", "mace-0.3.16-conda-gpu", "5 GiB", "0.0", "interrupted"),
}


def build_skills_carry_the_lessons():
    """A lesson that is only in a session note is lost to the next build. Each
    code's reference file holds its lessons and says where each came from, and
    a build skill names no reference file that is not there (the LAMMPS skill
    named two)."""
    for rel, words in LESSONS.items():
        text = (ROOT / "codes" / rel).read_text()
        missing = [w for w in words if w not in text]
        assert not missing and "[I]" in text and "inventory 2026-12-07" in text, (rel, missing)
    for stage in ("cp2k/build", "lammps/build", "mace/install"):
        folder = ROOT / "codes" / stage
        for name in re.findall(r"`references/([\w.-]+\.md)`", (folder / "SKILL.md").read_text()):
            # facility.md comes from the facility's own folder at render time
            assert name == "facility.md" or (folder / "references" / name).is_file(), (stage, name)
