# Route tables

Route tables are the plugin/a regular data files prep_plan reads: per code,
a list of routes whose `when` clause holds. Route tables are the facility_agnostic
solution to the per-machine so a new machine never needs hand-editing of skills.

Not hard-wired per facility (no `if facility == ...` in code). Each code's
table lives in `codes/<code>/build/references/routes/` (cp2k, lammps, mace).
