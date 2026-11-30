import os
import tempfile
from unittest.mock import patch

LABEL = 'records_append takes a list of records, all or nothing'


def records_append_takes_a_batch():
    """MLMD benchmark gap 4: the 16 GPU/CPU benchmark records went in through
    a script because records_append took one record per call. A list is
    appended in one call; one bad record, a repeated id in the list or an
    id already stored writes none of them; an empty list is refused."""
    from hpc_codes import records, server
    from hpc_codes.records import RecordsError
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp}):
        shared = server.records_query("hokusai", "benchmarks", full=True)
        base = dict({k: v for k, v in shared[0].items() if k != "_scope"},
                    job_id="1", build_external=True)
        batch = [dict(base, id=f"batch-probe-{i}") for i in range(3)]

        def refused(arg, why):
            try:
                server.records_append("hokusai", "benchmarks", arg)
            except RecordsError as exc:
                assert why in str(exc), (why, str(exc))
            else:
                raise AssertionError(f"appended a bad batch ({why})")
            assert not os.listdir(tmp), f"a refused batch wrote a file ({why})"

        refused([], "empty")
        refused([batch[0], {**batch[1], "nodes": "two"}, batch[2]], "record 1 (batch-probe-1)")
        refused([batch[0], batch[0]], "appears more than once in the batch")

        out = server.records_append("hokusai", "benchmarks", batch)
        assert out["count"] == 3 and out["ids"] == [r["id"] for r in batch], out
        assert out["scope"] == "user" and out["path"].startswith(tmp), out
        got = server.records_query("hokusai", "benchmarks", {"_scope": "user"}, ["id"])
        mine = [r["id"] for r in records.query("hokusai", "benchmarks")
                if r["_scope"] == "user"]
        assert mine == [r["id"] for r in batch], (mine, got)
        assert not records.check("hokusai")["errors"], records.check("hokusai")["errors"]

        before = open(out["path"]).read()
        try:   # one id already stored: nothing of the new batch is written
            server.records_append("hokusai", "benchmarks",
                                  [dict(base, id="batch-probe-new"), batch[2]])
        except RecordsError as exc:
            assert "already exists" in str(exc), str(exc)
        else:
            raise AssertionError("appended a batch with a stored id")
        assert open(out["path"]).read() == before, "a refused batch changed the file"

        single = server.records_append("hokusai", "benchmarks", dict(base, id="single-probe"))
        assert set(single) == {"id", "scope", "path"}, single
