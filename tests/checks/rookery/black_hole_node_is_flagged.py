from unittest.mock import patch

LABEL = 'get_job_statuses and campaign_status flag a black-hole node (many sub-second COMPLETED jobs on one node)'


def black_hole_node_is_flagged():
    """TG-AL29c, Tier D fault case from run 2026-11-16-4dae: on 12-08 HOKUSAI
    node bwmpc232 ended 50 block D CP2K label jobs as COMPLETED, exit 0, in
    0-4 s each (48 at 00:00:01, one 00:00:00, one 00:00:04), while the 18
    that landed on other nodes ran 5-7 min. Nothing per job looked wrong; the
    loss was found by counting label.out. The sacct lines below have that
    shape (fields as HOKUSAI's sacct prints them). get_job_statuses must mark
    exactly the 50 with suspect_node and a warning, campaign_status must warn
    naming the node and the jobs, honest quick jobs stay unflagged, and a
    facility's facts can move the thresholds."""
    from hpc_agent_core.compute import node_check, slurm
    from hpc_agent_core.models import JobState
    from hpc_codes import campaign
    import hpc_mcp.hpc_server as server

    def line(jid, elapsed, node, state="COMPLETED", start="2026-12-08T08:57:50"):
        return (f"{jid}|w2d-train-C1-p02|mpc|{state}|{elapsed}|{start}|2026-12-08T09:04:17|0:0|"
                f"{node}|/lustre/home/u/agent/work/labels-D")
    hole = [str(10548860 + i) for i in range(50)]
    good = [str(10548841 + i) for i in range(18)]
    elapsed = ["00:00:01"] * 48 + ["00:00:00", "00:00:04"]
    sacct = "\n".join([line(j, e, "bwmpc232") for j, e in zip(hole, elapsed)]
                      + [line(j, "00:06:27", f"bwmpc{234 + i}") for i, j in enumerate(good)]) + "\n"

    # get_job_statuses: the backend's parse, then the tool's post-processing
    backend = slurm.SlurmBackend("test-slurm", has_accounting=True)
    tool = getattr(server.get_job_statuses, "__wrapped__", server.get_job_statuses)
    with patch("hpc_agent_core.compute.slurm.run_command", side_effect=[sacct]), \
            patch.object(server, "get_backend", lambda f: backend):
        jobs = tool("test-slurm", hole + good)
    assert all(j.status.state == JobState.COMPLETED for j in jobs)
    flagged = {j.id for j in jobs if j.status.meta_data.get("suspect_node") == "bwmpc232"}
    assert flagged == set(hole), sorted(set(hole) ^ flagged)
    msg = next(j for j in jobs if j.id == hole[0]).status.message
    assert "bwmpc232" in msg and "50 jobs" in msg, msg
    assert all(j.status.message is None for j in jobs if j.id in good)

    # the aggregate names the node and the jobs, with the resubmit hint
    found = node_check.black_hole_nodes(jobs)
    assert [f["node"] for f in found] == ["bwmpc232"] and found[0]["job_ids"] == hole, found
    w = found[0]["warning"]
    assert "50 of 50" in w and hole[0] in w and "30 more" in w and "--exclude=bwmpc232" in w, w
    assert "suspect the input" not in w, w

    # honest quick jobs: two short ones on a node are not a pattern; short
    # ends on several nodes are flagged per node but point at the input
    few = slurm._parse_sacct("\n".join(line(str(i), "00:00:01", "bwmpc240") for i in (1, 2)))
    assert node_check.black_hole_nodes(few) == []
    spread = slurm._parse_sacct("\n".join(line(str(i), "00:00:02", f"bwmpc{240 + i % 2}", "FAILED")
                                          for i in range(8)))
    ws = [f["warning"] for f in node_check.black_hole_nodes(spread)]
    assert len(ws) == 2 and all("suspect the input" in x for x in ws), ws
    pending = slurm._parse_sacct("\n".join(line(str(i), "00:00:00", "None assigned", "CANCELLED")
                                           for i in range(5)))
    assert node_check.black_hole_nodes(pending) == []

    # thresholds: documented defaults, or the facility's facts
    assert node_check.thresholds(None) == (5.0, 3)
    with patch("hpc_agent_core.config.load_facts",
               lambda f: {"job_checks": {"black_hole_max_elapsed_s": 0.5, "black_hole_min_jobs": 60}}):
        assert node_check.thresholds("x") == (0.5, 60)
        assert node_check.flag_black_hole_nodes(slurm._parse_sacct(sacct), "x") == []
    for text, secs in (("00:00:01", 1), ("1-02:03:04", 93784), ("12:30.5", 750.5), ("7", 7), ("x", None)):
        assert node_check.elapsed_seconds(text) == secs, (text, secs)

    # campaign_status: the sacct lines its one remote command reads (S lines)
    s_lines = ([f"{j}|COMPLETED|{e}|bwmpc232" for j, e in zip(hole, elapsed)]
               + [f"{j}|COMPLETED|00:06:27|bwmpc234" for j in good])
    ws = campaign._node_warnings("test-slurm", s_lines)
    assert len(ws) == 1 and "bwmpc232" in ws[0] and hole[0] in ws[0], ws
    assert campaign._node_warnings("test-slurm", None) == []
    cmd = campaign.command("~/c", campaign.layout_of(None), True, 100)
    assert "sacct -X -n -P -o JobID,State,Elapsed,NodeList" in cmd and "LF=.lastjob" in cmd, cmd
    assert "sacct" not in campaign.command("~/c", campaign.layout_of(None), False, 100)
