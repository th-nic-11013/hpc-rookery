from unittest.mock import patch

LABEL = 'the default build skips a record a later one supersedes (L7-SUP)'


def resolve_build_skips_a_superseded_build():
    """A software_registry correction is a new record whose `supersedes` names the old build_id; both stay
    default: true in the file (append-only), so resolve_build must skip the superseded one (L7-SUP, Spark
    mace-0.3.15-uv-gpu -> mace-0.3.14-uv-gpu on 2026-12-10)."""
    from hpc_codes import packs
    old = {"build_id": "mace-0.3.15-uv-gpu", "code": "mace", "version": "0.3.15", "default": True}
    new = {"build_id": "mace-0.3.14-uv-gpu", "code": "mace", "version": "0.3.14", "default": True,
           "supersedes": "mace-0.3.15-uv-gpu"}

    def query(facility, rtype, filters=None, fields=None):
        return [r for r in (old, new) if all(r.get(k) == v for k, v in (filters or {}).items())]

    with patch.object(packs.records, "query", query), \
            patch.object(packs.records, "superseded", lambda f, t: {"mace-0.3.15-uv-gpu"}):
        assert packs.resolve_build("spark", "mace")["build_id"] == "mace-0.3.14-uv-gpu"
        # named explicitly, the old build still resolves (its benchmarks and history name it)
        assert packs.resolve_build("spark", "mace", "mace-0.3.15-uv-gpu")["build_id"] == "mace-0.3.15-uv-gpu"
