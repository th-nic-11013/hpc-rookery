import json
import os
import tempfile
from unittest.mock import patch

LABEL = 'an env_check plan whose 0.0 sizes come back as 0 still has a valid signature; a changed value does not'


def env_plan_signature_survives_whole_number_floats():
    """Live verlet-e0-1 (2026-12-04): fpsample's wheel rounds to 0.0 MB, the plan went back to
    env_install as an MCP argument with 0.0 written as 0, and the unchanged plan was refused as
    unsigned. The signature covers the canonical plan (whole-number floats as ints), so both
    spellings are the same plan; any real change is still refused."""
    from hpc_codes import env

    with tempfile.TemporaryDirectory() as t, patch.dict(os.environ, {"HOME": t}):
        plan = {"facility": "verlet", "target": "cluster", "packages": ["fpsample"], "argv": None,
                "command": "source ~/agent/env/mace-basic.sh && python -m pip install fpsample",
                "size": {"per_package": {"fpsample": {"version": "1.0.2", "min_mb": 0.0, "max_mb": 0.0}},
                         "top_level_mb": [0.0, 12.0], "note": "n"},
                "why": "", "made": "2026-12-04T15:15:01+00:00", "blocked": None}
        plan["signature"] = env.sign(plan)
        assert env._valid(plan), "a fresh plan is not valid"

        # the MCP round trip: 0.0 -> 0, 12.0 -> 12
        back = json.loads(json.dumps(plan).replace("0.0", "0").replace("12.0", "12"))
        assert back["size"]["top_level_mb"] == [0, 12] and isinstance(back["size"]["top_level_mb"][0], int)
        assert env._valid(back), "the same plan with 0.0 written as 0 was refused"

        for path, bad in ((("size", "top_level_mb"), [0.5, 12]), (("packages",), ["fpsample", "x"]),
                          (("command",), plan["command"] + "; true")):
            edited = json.loads(json.dumps(back))
            node = edited
            for k in path[:-1]:
                node = node[k]
            node[path[-1]] = bad
            assert not env._valid(edited), f"an edited plan ({'.'.join(path)}) was accepted"
