import pathlib
from checks._common import ROOT

LABEL = 'prep_plan notice shows the whole script (every line), its sha256 and the target'


def prep_notice_shows_the_whole_script():
    """T8b of the machine-prep review: the approval notice used to print only
    the script's first line, so a human could say yes to a plan whose later
    lines they never saw. The notice now shows every line of the script plus
    its sha256 and the plan's target (where those lines run), so the yes
    covers exactly what runs."""
    import hashlib
    from hpc_codes import machine_probe, prep

    machine = machine_probe.parse((ROOT / "tests" / "fixtures" / "machine_probe" / "verlet-2xP100.scan")
                                  .read_text().splitlines())
    p = prep.plan("verlet", "cp2k", machine)
    script = p["script"]
    assert script and "\n" in script, "fixture route should be multi-line for this check"

    notice = p["notice"]
    lines = script.rstrip("\n").splitlines()

    # every line of the script appears in the notice, in order
    pos = 0
    for line in lines:
        if not line.strip():
            continue
        found = notice.find(line, pos)
        assert found != -1, (line, notice)
        pos = found + len(line)

    # the whole script, exactly, is in the notice (not a first-line summary)
    assert script.rstrip("\n") in notice, notice

    # and the parts the yes is about: the hash and the target
    digest = hashlib.sha256(script.encode()).hexdigest()
    assert digest in notice, notice
    assert "sha256" in notice.lower(), notice
    assert f"Where: {p['target']}" in notice, notice

    # a multi-line route's first line is no longer the only evidence
    assert lines[0] in notice and lines[-1] in notice, (lines[0], lines[-1], notice)
