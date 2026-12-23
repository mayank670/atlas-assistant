"""End-to-end graph tests with a scripted LLM (no Ollama needed)."""
import json

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from assistant.agent import Assistant
from assistant.graph import parse_json, window
from tests.conftest import FakeLLM, kind_of


def tool_call(name, args, cid="c1"):
    return AIMessage(content="", tool_calls=[{"id": cid, "name": name, "args": args}])


def last_tool_results(messages):
    out = []
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            out.append(m)
        elif out:
            break
    return out


async def make(runtime, responder):
    llm = FakeLLM(responder=responder, calls=[])
    bot = Assistant(settings=runtime.settings, llm=llm, use_mcp=False, runtime=runtime)
    await bot.start()
    return bot, llm


def test_parse_json_variants():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"plan": ["x", "y"], "complex": true} hope that helps') == {"plan": ["x", "y"], "complex": True}
    assert parse_json("no json here") is None


def test_window_drops_orphan_tool_messages():
    msgs = [tool_call("x", {}), ToolMessage("r", tool_call_id="c1"), AIMessage("done")]
    assert window(msgs, 2) == [msgs[2]]


async def test_simple_tool_loop_and_auto_memory(runtime):
    def responder(msgs):
        k = kind_of(msgs)
        if k == "memory":
            return json.dumps({"memories": [{"content": "The user is allergic to peanuts", "kind": "fact",
                                             "importance": 0.9}]})
        if isinstance(msgs[-1], ToolMessage):
            return "Task added."
        return tool_call("add_task", {"title": "buy groceries", "priority": "high"})

    bot, _ = await make(runtime, responder)
    try:
        answer = await bot.chat("add buy groceries to my list, high priority. btw I'm allergic to peanuts")
        assert answer == "Task added."
        assert runtime.tasks.list()[0]["title"] == "buy groceries"
        assert "peanuts" in runtime.memory.search("allergies")[0].content
    finally:
        await bot.close()


async def test_recalled_memory_injected_into_system_prompt(runtime):
    runtime.memory.add("The user's name is Alex", "fact", 0.9)
    seen = {}

    def responder(msgs):
        if kind_of(msgs) == "executor":
            seen["system"] = msgs[0].content
            return "Hello Alex!"
        return '{"memories": []}'

    bot, _ = await make(runtime, responder)
    try:
        await bot.chat("what is my name, do you remember it?")
        assert "Alex" in seen["system"]
    finally:
        await bot.close()


async def test_multi_step_plan(runtime):
    steps_seen = []

    def responder(msgs):
        k = kind_of(msgs)
        if k == "planner":
            return '{"complex": true, "plan": ["Add a task to call mom", "Schedule a reminder for it"]}'
        if k == "reflect":
            return '{"complete": true}'
        if k == "memory":
            return '{"memories": []}'
        sys_prompt = msgs[0].content
        step = "1" if "step 1 of 2" in sys_prompt else "2"
        steps_seen.append(step)
        if isinstance(msgs[-1], ToolMessage):
            return f"step {step} done" + (" - all set!" if step == "2" else "")
        if step == "1":
            return tool_call("add_task", {"title": "call mom"}, "a1")
        return tool_call("schedule_reminder", {"text": "call mom", "cron": "0 18 * * sun"}, "a2")

    bot, _ = await make(runtime, responder)
    try:
        events = []
        answer = await bot.chat("add a task to call mom and remind me every sunday evening",
                                on_event=lambda n, d: events.append(n))
        assert answer == "step 2 done - all set!"
        assert "1" in steps_seen and "2" in steps_seen
        assert runtime.tasks.list()[0]["title"] == "call mom"
        assert runtime.scheduler.list()[0]["cron"] == "0 18 * * sun"
        assert events.count("advance_step") == 2 and "reflect" in events
    finally:
        await bot.close()


async def test_reflection_replans(runtime):
    state = {"reflected": False}

    def responder(msgs):
        k = kind_of(msgs)
        if k == "planner":
            return '{"complex": true, "plan": ["step A", "step B"]}'
        if k == "reflect":
            state["reflected"] = True
            return '{"complete": false, "missing": "C", "next_steps": ["step C"]}'
        if k == "memory":
            return '{"memories": []}'
        return "did " + ("C" if "step C" in msgs[0].content.split("working on")[-1] else "something")

    bot, _ = await make(runtime, responder)
    try:
        answer = await bot.chat("please do the A then B thing for me now")
        assert state["reflected"] and answer == "did C"
    finally:
        await bot.close()


async def test_approval_interrupt_approved_and_denied(runtime):
    def responder(msgs):
        if kind_of(msgs) != "executor":
            return '{"memories": []}'
        last = msgs[-1]
        if isinstance(last, ToolMessage):
            return f"result: {last.content}"
        return tool_call("write_file", {"path": "notes/todo.txt", "content": "hello"}, "w1")

    bot, _ = await make(runtime, responder)
    try:
        asked = []
        ans = await bot.chat("write hello into notes", "t1",
                             approver=lambda calls: asked.append(calls) or {"w1": True})
        assert asked[0][0]["name"] == "write_file"
        assert (runtime.settings.workspace_dir / "notes" / "todo.txt").read_text() == "hello"
        assert "Wrote 5 chars" in ans

        (runtime.settings.workspace_dir / "notes" / "todo.txt").unlink()
        ans = await bot.chat("write hello into notes", "t2", approver=lambda calls: False)
        assert "declined" in ans
        assert not (runtime.settings.workspace_dir / "notes" / "todo.txt").exists()
    finally:
        await bot.close()


async def test_workspace_escape_is_an_error_not_a_crash(runtime):
    def responder(msgs):
        if kind_of(msgs) != "executor":
            return '{"memories": []}'
        if isinstance(msgs[-1], ToolMessage):
            return msgs[-1].content
        return tool_call("read_file", {"path": "../../etc/passwd"})

    bot, _ = await make(runtime, responder)
    try:
        ans = await bot.chat("read the passwd file please")
        assert "outside the workspace" in ans
    finally:
        await bot.close()


async def test_conversation_persists_across_turns(runtime):
    def responder(msgs):
        if kind_of(msgs) != "executor":
            return '{"memories": []}'
        humans = [m for m in msgs if m.type == "human"]
        return f"turn {len(humans)}"

    bot, _ = await make(runtime, responder)
    try:
        assert await bot.chat("first message here", "th") == "turn 1"
        assert await bot.chat("second message here", "th") == "turn 2"
        assert await bot.chat("other thread message", "other") == "turn 1"
    finally:
        await bot.close()


async def test_tool_budget_forces_answer(runtime):
    runtime.settings.max_tool_iterations = 3

    def responder(msgs):
        if kind_of(msgs) != "executor":
            return '{"memories": []}'
        if "budget" in str(msgs[-1].content):
            return "giving up gracefully"
        return tool_call("get_current_time", {}, f"t{len(msgs)}")

    bot, _ = await make(runtime, responder)
    try:
        assert await bot.chat("loop forever on the clock tool") == "giving up gracefully"
    finally:
        await bot.close()


# ---------------------------------------------------------------- regressions
def test_window_never_drops_the_current_request():
    from langchain_core.messages import HumanMessage

    old = [HumanMessage("old question"), AIMessage("old answer")] * 30
    request = HumanMessage("the current request")
    turn = [request] + [m for i in range(30) for m in (tool_call("x", {}, f"c{i}"),
                                                         ToolMessage("r", tool_call_id=f"c{i}"))]
    msgs = old + turn
    out = window(msgs, 40, turn_start=len(old))
    assert request in out                      # the request survives a tool-heavy turn
    assert out[-len(turn):] == turn            # current turn kept whole and in order


def test_is_trivial():
    from assistant.graph import is_trivial

    assert is_trivial("hi") and is_trivial("thanks a lot")
    assert not is_trivial("Hi, I'm vegetarian and I prefer meetings after 11am")


async def test_longest_plan_fits_recursion_limit(runtime):
    """6 steps x 8 tool calls each used to exceed LangGraph's fixed limit of 100."""
    s = runtime.settings

    def responder(msgs):
        k = kind_of(msgs)
        if k == "planner":
            return json.dumps({"complex": True, "plan": [f"step {i}" for i in range(s.max_plan_steps)]})
        if k in ("reflect", "memory"):
            return '{"complete": true, "memories": []}'
        if "budget" in str(msgs[-1].content):
            return "step finished"
        return tool_call("get_current_time", {}, f"t{len(msgs)}")

    bot, _ = await make(runtime, responder)
    try:
        assert await bot.chat("do six long things that each need many tool calls please") == "step finished"
    finally:
        await bot.close()


def test_run_skill_tool_accepts_object_or_json_string(runtime):
    from assistant.tools import build_tools

    tools = {t.name: t for t in build_tools(runtime)}
    args = {"value": 1, "from_unit": "mi", "to_unit": "km"}
    assert "1.609344" in tools["run_skill"].invoke({"name": "unit_convert", "params": args})
    assert "1.609344" in tools["run_skill"].invoke({"name": "unit_convert", "params": json.dumps(args)})
    assert "invalid JSON" in tools["run_skill"].invoke({"name": "unit_convert", "params": "{oops"})
