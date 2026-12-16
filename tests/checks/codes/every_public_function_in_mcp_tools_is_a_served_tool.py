LABEL = 'every public function in hpc_codes/mcp_tools is a served tool (AT-8)'


def every_public_function_in_mcp_tools_is_a_served_tool():
    """A public function a tool module defines without @_tool is not in TOOLS,
    so register() never serves it and the live server lacks it, while a check
    that calls it directly still passes (mlip_record_from_run lost its
    decorator in a merge and was unserved). A helper starts with an underscore."""
    import inspect
    from hpc_codes import mcp_tools
    mods = mcp_tools.load()          # importing the modules fills TOOLS
    served = {f.__name__ for f in mcp_tools.TOOLS}
    missing = []
    for mod in mods:
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ == mod.__name__ and not name.startswith("_") and name != "load" \
                    and name not in served:
                missing.append(f"{mod.__name__.rsplit('.', 1)[-1]}.{name}")
    assert not missing, f"public functions not served as tools (add @_tool): {missing}"
