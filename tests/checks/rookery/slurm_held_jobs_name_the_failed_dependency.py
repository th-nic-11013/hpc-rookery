from unittest.mock import patch

LABEL = 'Slurm held jobs name the dependency in the way (DependencyNeverSatisfied)'


def slurm_held_jobs_name_the_failed_dependency():
    """MLMD benchmark gap 5 (2026-11-29): a job chained afterok (submit_job's
    custom_attributes.dependency) on a job that failed sat pending with reason
    DependencyNeverSatisfied, and nothing said which job broke the chain. A
    waiting job now carries squeue's %E as meta_data["dependency"] and the
    failed upstream ids as meta_data["dependency_failed"], on all three status
    paths (sacct + squeue, squeue alone, scontrol)."""
    from hpc_agent_core.compute import slurm
    sacct = ("41|matrix|gpu_i|PENDING|00:00:00|Unknown|Unknown|0:0|None assigned|/w\n"
             "42|tput|gpu_i|PENDING|00:00:00|Unknown|Unknown|0:0|None assigned|/w\n"
             "43|plain|mpc|PENDING|00:00:00|Unknown|Unknown|0:0|None assigned|/w\n")
    squeue = ("41|(DependencyNeverSatisfied)|N/A|afterok:10093253(failed)\n"
              "42|(Dependency)|N/A|afterok:10093253(unfulfilled),afterany:40_*(unfulfilled)\n"
              "43|(Priority)|2026-11-30T03:00:00|(null)\n")
    backend = slurm.SlurmBackend("test-slurm", has_accounting=True)
    with patch("hpc_agent_core.compute.slurm.run_command", side_effect=[sacct, squeue]) as rc:
        jobs = {j.id: j for j in backend.get_statuses(["41", "42", "43"])}
    assert "%E" in rc.call_args_list[1].args[1], rc.call_args_list
    m = jobs["41"].status.meta_data
    assert jobs["41"].status.message == "(DependencyNeverSatisfied)"
    assert m["dependency"] == "afterok:10093253(failed)" and m["dependency_failed"] == ["10093253"], m
    m = jobs["42"].status.meta_data
    assert m["dependency"].startswith("afterok:10093253(unfulfilled)") and "dependency_failed" not in m, m
    m = jobs["43"].status.meta_data
    assert "dependency" not in m and m["expected_start"] == "2026-11-30T03:00:00", m
    # squeue alone (no accounting): %E is the 7th field; the old 6-field format still parses
    live = {j.id: j.status.meta_data for j in slurm._parse_squeue(
        "51|PENDING|(DependencyNeverSatisfied)|gpu_i|/w|N/A|afterok:50(failed)\n"
        "52|PENDING|(Priority)|mpc|/w|N/A\n"
        "53|RUNNING|bwgpu4|gpu_i|/w|2026-11-29T21:00:00|(null)\n")}
    assert live["51"]["dependency_failed"] == ["50"], live
    assert "dependency" not in live["52"] and "dependency" not in live["53"], live
    assert slurm._SQUEUE_FIELDS.endswith("|%E"), slurm._SQUEUE_FIELDS
    # scontrol fallback
    sc = slurm._parse_scontrol_show_job(
        "JobId=61 JobState=PENDING Reason=DependencyNeverSatisfied Dependency=afterok:60(failed) "
        "StartTime=Unknown EndTime=Unknown Partition=gpu_i WorkDir=/w ExitCode=0:0")
    assert sc.status.meta_data["dependency_failed"] == ["60"], sc.status.meta_data
