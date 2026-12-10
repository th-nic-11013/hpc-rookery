import json
import os
import subprocess
import sys
import tempfile
from checks._common import ROOT

LABEL = 'quoted choice arguments are unquoted'


def quoted_choice_arguments_are_unquoted():
    """L7-QLIT: in the l7-r5 loop Sonnet sent mlip_select_frames
    score_pick='"top"' and mlip_compare d3_mismatch='"energy_only"' (a
    fixed-choice argument as a JSON-quoted string), and RiVault models do the
    same. The shim unquotes such a value only when the unquoted text is one of
    the schema's allowed values; a quoted value that is not allowed, a value
    with one quote, and a free-text argument go on unchanged (so the SDK still
    refuses the first, and free text keeps its quotes). yagura and hyogo carry
    the same shim (scripts/sibling_sync.py)."""
    probe = """
import asyncio, json
from typing import Literal, Optional
from hpc_agent_core.mcp_server import MCPServer, _unquote_choices

m = MCPServer("qlit")

@m.tool()
def pick(score_pick: Literal["fps", "random", "top"], label: str = "",
         mode: Optional[Literal["refuse", "energy_only"]] = None) -> str:
    return json.dumps({"score_pick": score_pick, "label": label, "mode": mode})

def call(args):
    try:
        r = asyncio.run(m.call_tool("pick", args))
    except Exception as e:
        return "ERR " + str(e)
    return "".join(c.text for c in r.content if hasattr(c, "text"))

tools = asyncio.run(m.list_tools())
print(json.dumps({
    "quoted": call({"score_pick": '"top"'}),
    "optional": call({"score_pick": "fps", "mode": '"energy_only"'}),
    "plain": call({"score_pick": "random"}),
    "free_text": call({"score_pick": "top", "label": '"top"'}),
    "not_allowed": call({"score_pick": '"best"'}),
    "one_quote": call({"score_pick": '"top'}),
    "unit": _unquote_choices(tools, "pick", {"score_pick": '"top"', "label": '"x"'}),
    "unknown_tool": _unquote_choices(tools, "nope", {"score_pick": '"top"'}),
}))
"""
    with tempfile.TemporaryDirectory() as home:
        out = subprocess.run([sys.executable, "-c", probe], cwd=ROOT,
                             env={**os.environ, "HOME": home},
                             capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert json.loads(res["quoted"])["score_pick"] == "top", res["quoted"]
    assert json.loads(res["optional"])["mode"] == "energy_only", res["optional"]
    assert json.loads(res["plain"])["score_pick"] == "random", res["plain"]
    assert json.loads(res["free_text"])["label"] == '"top"', res["free_text"]
    assert res["not_allowed"].startswith("ERR") or "error" in res["not_allowed"].lower(), res["not_allowed"]
    assert res["one_quote"].startswith("ERR") or "error" in res["one_quote"].lower(), res["one_quote"]
    assert res["unit"] == {"score_pick": "top", "label": '"x"'}, res["unit"]
    assert res["unknown_tool"] == {"score_pick": '"top"'}, res["unknown_tool"]
