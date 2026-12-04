import os
import tempfile
from unittest.mock import patch

import yaml

LABEL = 'records append writes no YAML aliases, so a second batch never repeats &id001'


def records_batches_never_share_anchors():
    """kairo F1-f (live-gcmc-1 round 2): raspa_bench_records appended two records sharing one `system` mapping per
    batch. PyYAML wrote it as &id001 / *id001 in each batch, the second batch repeated the anchor, the benchmarks
    file stopped loading and check() reported every provenance row as an "unknown benchmark". Two such batches
    now leave a file with no anchor that loads and checks clean; a file that does not load is one error line,
    not one per provenance row."""
    from hpc_codes import records, server
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp}):
        shared = server.records_query("hokusai", "benchmarks", full=True)
        base = dict({k: v for k, v in shared[0].items() if k != "_scope"},
                    job_id="1", build_external=True)
        system = dict(base["system"])
        for b in range(2):
            batch = [dict(base, id=f"anchor-probe-{b}-{i}", system=system) for i in range(2)]
            assert batch[0]["system"] is batch[1]["system"]
            out = server.records_append("hokusai", "benchmarks", batch)
        text = open(out["path"]).read()
        assert "&id0" not in text and "*id0" not in text, "a record was written with a YAML alias"
        assert len(yaml.safe_load(text)["records"]) == 4
        assert not records.check("hokusai")["errors"], records.check("hokusai")["errors"]

        # the live file's shape: two batches with &id001 each (written before the fix), plus provenance rows
        with open(out["path"], "a") as fh:
            fh.write("- id: old-a\n  system: &id001\n    label: x\n- id: old-b\n  system: *id001\n"
                     "- id: old-c\n  system: &id001\n    label: y\n- id: old-d\n  system: *id001\n")
        rows = [{"id": f"prov-probe-{i}", "benchmark_id": f"anchor-probe-0-{i}", "job_ids": ["1"]} for i in range(2)]
        server.records_append("hokusai", "benchmarks_provenance", rows)
        errs = records.check("hokusai")["errors"]
        assert len(errs) == 1 and "does not load" in errs[0] and "duplicate anchor" in errs[0], errs
        assert not any("unknown benchmark" in e for e in errs), errs
