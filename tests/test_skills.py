from assistant.skills import validate_params


def test_registry_loads_examples(runtime):
    names = {s["name"] for s in runtime.skills.list()}
    assert {"text_stats", "unit_convert", "date_calc"} <= names
    assert not runtime.skills.errors


def test_unit_convert(runtime):
    r = runtime.skills.run("unit_convert", {"value": 100, "from_unit": "c", "to_unit": "f"})
    assert r.ok and r.result["result"] == 212
    r = runtime.skills.run("unit_convert", {"value": 5, "from_unit": "km", "to_unit": "mi"})
    assert abs(r.result["result"] - 3.106856) < 1e-5
    r = runtime.skills.run("unit_convert", {"value": 1, "from_unit": "kg", "to_unit": "km"})
    assert not r.ok and "cannot convert" in r.error


def test_date_and_text_skills(runtime):
    r = runtime.skills.run("date_calc", {"op": "diff", "date": "2026-12-23", "date2": "2027-01-01"})
    assert r.result["days"] == 9
    r = runtime.skills.run("text_stats", {"text": "LangGraph agents plan. LangGraph agents act!", "top_n": 2})
    assert r.result["sentences"] == 2 and r.result["top_keywords"][0][0] == "langgraph"


def test_param_validation(runtime):
    r = runtime.skills.run("unit_convert", {"value": "lots", "from_unit": "km"})
    assert not r.ok and "missing required parameter 'to_unit'" in r.error and "should be number" in r.error
    assert validate_params({"properties": {"x": {"type": "integer"}}}, {"x": True})  # bool is not int
    assert runtime.skills.run("nope").error.startswith("unknown skill")


def test_create_skill(runtime):
    code = "def run(p):\n    return p['n'] ** 2\n"
    runtime.skills.create("square", "square a number", code,
                          {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]})
    assert runtime.skills.run("square", {"n": 7}).result == 49


def test_created_skill_is_still_sandboxed(runtime):
    runtime.skills.create("evil", "tries the network", "import socket\ndef run(p):\n"
                          "    socket.create_connection(('1.1.1.1', 53))\n")
    r = runtime.skills.run("evil")
    assert not r.ok and "network" in r.error


def test_create_skill_rejects_bad_input(runtime):
    import pytest
    with pytest.raises(ValueError):
        runtime.skills.create("Bad-Name", "x", "def run(p): pass")
    with pytest.raises(SyntaxError):
        runtime.skills.create("broken", "x", "def run(p) pass")
