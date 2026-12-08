from checks._common import ROOT

LABEL = 'a package plan only uses installers the machine has, and pins the version it names'


def prep_package_plans_install_what_they_say():
    """The DGX Spark's probe (uv, no conda) got signed `conda create` plans,
    because "conda_ok" accepted uv in conda's place; and the MACE routes named
    a version in the notice but installed the newest."""
    from hpc_codes import machine_probe, server

    def machine(name):
        return machine_probe.parse((ROOT / "tests" / "fixtures" / "machine_probe" / f"{name}.scan")
                                   .read_text().splitlines())

    spark = machine("dgx-spark-gb10")
    only_uv = {**spark, "toolchain": {**spark["toolchain"], "uv": "/home/u/.local/bin/uv",
                                      "conda": {"path": None}, "fc": {}, "mpi": {}}}
    for code in ("cp2k", "lammps"):
        p = server.prep_plan("test", code, only_uv)
        assert p["route"] == "hand" and p["blocked"] and not p["script"], p

    for name in ("verlet-2xP100", "hokusai-login", "mac-arm64", "dgx-spark-gb10", "seva-login"):
        m = machine(name)
        for code in ("cp2k", "lammps", "mace"):
            p = server.prep_plan("test", code, m)
            if p["script"] and "conda " in p["script"]:
                assert m["toolchain"]["conda"].get("path"), (name, code, p["script"])

    p = server.prep_plan("test", "mace", only_uv)
    assert p["route"] == "uv" and f"mace-torch=={p['version']}" in p["script"], p["script"]
