"""The agent as a LangGraph state machine.

    START -> load_context -> planner -> executor <-> tools
                                          |
                                     advance_step --(more steps)--> executor
                                          |
                                       reflect --(incomplete, replan)--> executor
                                          |
                                     memory_writer -> END

* load_context  - semantic recall of long-term memories + upcoming reminders + open tasks
* planner       - breaks complex requests into ordered steps (simple ones get one step)
* executor      - ReAct-style tool-calling LLM working on the current step
* tools         - runs tool calls; sensitive tools pause for human approval via interrupt()
* advance_step  - records the step outcome and moves on
* reflect       - checks the request was actually satisfied; may re-plan once
* memory_writer - extracts durable facts/preferences from the exchange into memory
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (AIMessage, AnyMessage, BaseMessage, HumanMessage, SystemMessage,
                                     ToolMessage)
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from .runtime import Runtime

log = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    request: str          # the user's latest message
    context: str          # recalled memories, reminders, tasks
    plan: list[str]
    step: int
    step_results: list[str]
    iterations: int       # tool loop iterations within the current step
    replans: int
    turn_start: int       # index in messages where this turn began


# --------------------------------------------------------------------------- prompts
SYSTEM_PROMPT = """You are Atlas, a private, locally hosted personal assistant running on the user's own machine.
You help with planning, tasks, reminders, documents, memory and running sandboxed skills.

Current time: {now}

## What you know about the user (long-term memory)
{context}

## Rules
- Use tools whenever they help; never invent tool results, ids, file contents or dates.
- For relative times ("tomorrow at 9") compute an absolute ISO datetime from the current time above.
- When the user shares a lasting fact or preference about themselves, save it with `remember`.
- Answer document questions from `search_documents` results and cite the document name.
- Prefer `run_python` for calculations instead of mental arithmetic.
- If a tool fails, read the error, fix the arguments and retry once; otherwise explain the problem.
- Be concise and concrete.
{plan_block}"""

PLAN_BLOCK = """
## Current plan for this request
{plan}

You are working on step {n} of {total}: **{step}**
Do only what this step needs, then reply with a short summary of the outcome.{final_hint}"""

FINAL_HINT = "\nThis is the LAST step: your reply goes to the user, so write the complete final answer (include results of earlier steps that matter)."

PLANNER_PROMPT = """You are the planning module of a personal assistant. Decide whether the user's request needs
multiple distinct steps. Tools available: {tool_names}.

Request: {request}

Reply with JSON only:
{{"complex": true|false, "plan": ["step 1", "step 2", ...]}}
Rules: simple questions, chit-chat or single actions -> complex=false and plan with ONE step that restates the request.
Multi-part requests -> 2-{max_steps} short, imperative, ordered steps. No step for "respond to user"; the last step produces the answer."""

REFLECT_PROMPT = """Did the assistant fully complete the user's request? Be strict but practical.

Request: {request}
Plan executed: {plan}
Step outcomes:
{results}

Reply with JSON only: {{"complete": true|false, "missing": "what is still missing, or empty", "next_steps": ["..."]}}"""

MEMORY_PROMPT = """Extract durable information about the USER worth remembering in future conversations
(stable facts, preferences, goals, relationships, important commitments). Ignore transient requests,
greetings and anything already known. Known memories:
{known}

User said: {request}
Assistant replied: {answer}

Reply with JSON only: {{"memories": [{{"content": "...", "kind": "fact|preference|episode|instruction", "importance": 0.0-1.0}}]}}
Use an empty list when nothing is worth keeping. Write each memory as a standalone third-person sentence about the user."""


# --------------------------------------------------------------------------- helpers
def parse_json(text: str) -> dict | None:
    """Pull the first JSON object out of an LLM reply (handles ```json fences and chatter)."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def window(messages: list[BaseMessage], n: int, turn_start: int | None = None) -> list[BaseMessage]:
    """Recent history for the LLM: the current turn is always kept whole (so the user's request is
    never trimmed away); older turns are cut to the last n messages, never starting on an
    orphaned tool result."""
    if turn_start is not None and 0 <= turn_start <= len(messages):
        current = messages[turn_start:]
        return window(messages[:turn_start], max(n - len(current), 0)) + current
    msgs = messages[-n:] if n > 0 else []
    while msgs and (isinstance(msgs[0], ToolMessage)
                    or (isinstance(msgs[0], AIMessage) and msgs[0].tool_calls)):
        msgs = msgs[1:]
    return msgs


def text_of(msg: BaseMessage) -> str:
    c = msg.content
    if isinstance(c, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return str(c or "")


TRIVIAL = re.compile(r"^\s*(hi|hello|hey|thanks?|thank you|ok(ay)?|bye|good (morning|night|evening))\b", re.I)


def is_trivial(text: str) -> bool:
    """Greetings/acknowledgements only - "Hi, I'm vegetarian" is NOT trivial."""
    return bool(TRIVIAL.match(text)) and len(text.split()) <= 4


def recursion_limit(settings) -> int:
    """Upper bound on graph super-steps for one request, so long plans never hit LangGraph's limit."""
    steps = settings.max_plan_steps + 3 * settings.max_replans   # reflection adds <= 3 steps per re-plan
    per_step = 2 * settings.max_tool_iterations + 3              # executor+tools pairs, forced answer, advance
    return 10 + steps * per_step + settings.max_replans


# --------------------------------------------------------------------------- graph
def build_graph(rt: Runtime, llm: BaseChatModel, tools: list[BaseTool], checkpointer=None):
    s = rt.settings
    tool_map = {t.name: t for t in tools}
    llm_tools = llm.bind_tools(tools)

    async def ask_json(prompt: str) -> dict | None:
        try:
            reply = await llm.ainvoke([HumanMessage(prompt)])
            return parse_json(text_of(reply))
        except Exception as exc:
            log.warning("auxiliary LLM call failed: %s", exc)
            return None

    # ---------------------------------------------------------------- nodes
    async def load_context(state: AgentState) -> dict:
        request = text_of(state["messages"][-1])
        parts = []
        hits = await asyncio.to_thread(rt.memory.search, request, s.memory_top_k)
        parts.append("\n".join(f"- {h.render()}" for h in hits) or "- (nothing relevant stored yet)")
        upcoming = rt.scheduler.upcoming(3)
        if upcoming:
            parts.append("Upcoming reminders: " + "; ".join(
                f"#{r['id']} {r['text']} @ {r.get('next_run') or r.get('run_at')}" for r in upcoming))
        open_tasks = rt.tasks.list()
        if open_tasks:
            parts.append(f"Open tasks ({len(open_tasks)}): " + "; ".join(
                f"#{t['id']} {t['title']} [{t['priority']}]" for t in open_tasks[:5]))
        return {"request": request, "context": "\n".join(parts), "plan": [], "step": 0,
                "step_results": [], "iterations": 0, "replans": 0,
                "turn_start": len(state["messages"]) - 1}

    async def planner(state: AgentState) -> dict:
        request = state["request"]
        if not s.enable_planner or len(request.split()) < 6:
            return {"plan": [request]}
        data = await ask_json(PLANNER_PROMPT.format(
            tool_names=", ".join(tool_map), request=request, max_steps=s.max_plan_steps))
        plan = [str(p).strip() for p in (data or {}).get("plan", []) if str(p).strip()]
        if not data or not data.get("complex") or len(plan) < 2:
            plan = [request]
        return {"plan": plan[: s.max_plan_steps]}

    def system_message(state: AgentState) -> SystemMessage:
        plan, step = state.get("plan") or [], state.get("step", 0)
        plan_block = ""
        if len(plan) > 1:
            plan_block = PLAN_BLOCK.format(
                plan="\n".join(f"{i + 1}. {p}{'  (done)' if i < step else ''}" for i, p in enumerate(plan)),
                n=step + 1, total=len(plan), step=plan[step],
                final_hint=FINAL_HINT if step == len(plan) - 1 else "")
        return SystemMessage(SYSTEM_PROMPT.format(
            now=datetime.now().astimezone().strftime("%A %Y-%m-%d %H:%M %Z"),
            context=state.get("context", ""), plan_block=plan_block))

    async def executor(state: AgentState) -> dict:
        msgs = [system_message(state), *window(state["messages"], s.history_window, state.get("turn_start"))]
        if state.get("iterations", 0) >= s.max_tool_iterations:
            msgs.append(HumanMessage("Tool budget for this step is exhausted. Summarise what you have now."))
            reply = await llm.ainvoke(msgs)  # no tools bound -> forced to answer
        else:
            reply = await llm_tools.ainvoke(msgs)
        return {"messages": [reply], "iterations": state.get("iterations", 0) + 1}

    async def tools_node(state: AgentState) -> dict:
        calls = state["messages"][-1].tool_calls
        needs_ok = [c for c in calls if c["name"] in s.approval_required]
        decisions: dict[str, bool] = {}
        if needs_ok:
            # Pauses the graph; the client resumes with Command(resume={call_id: bool} | bool).
            answer = interrupt({"type": "approval", "tool_calls": [
                {"id": c["id"], "name": c["name"], "args": c["args"]} for c in needs_ok]})
            for c in needs_ok:
                decisions[c["id"]] = bool(answer.get(c["id"], False)) if isinstance(answer, dict) else bool(answer)

        async def run(call: dict) -> ToolMessage:
            name, cid = call["name"], call["id"]
            if name not in tool_map:
                return ToolMessage(f"Error: unknown tool '{name}'. Available: {', '.join(tool_map)}",
                                   tool_call_id=cid, name=name, status="error")
            if cid in decisions and not decisions[cid]:
                return ToolMessage("The user declined this action. Do not retry it; ask how to proceed.",
                                   tool_call_id=cid, name=name, status="error")
            try:
                out = await tool_map[name].ainvoke(call["args"])
                content = out if isinstance(out, str) else json.dumps(out, default=str)
                return ToolMessage(content[:20_000], tool_call_id=cid, name=name)
            except Exception as exc:
                return ToolMessage(f"Error: {exc.__class__.__name__}: {exc}", tool_call_id=cid,
                                   name=name, status="error")

        return {"messages": list(await asyncio.gather(*(run(c) for c in calls)))}

    async def advance_step(state: AgentState) -> dict:
        outcome = text_of(state["messages"][-1])
        return {"step_results": [*state.get("step_results", []), outcome],
                "step": state.get("step", 0) + 1, "iterations": 0}

    async def reflect(state: AgentState) -> dict:
        plan = state.get("plan", [])
        if not s.enable_reflection or len(plan) < 2 or state.get("replans", 0) >= s.max_replans:
            return {}
        data = await ask_json(REFLECT_PROMPT.format(
            request=state["request"], plan=json.dumps(plan),
            results="\n".join(f"{i + 1}. {r[:600]}" for i, r in enumerate(state.get("step_results", [])))))
        if not data or data.get("complete", True):
            return {}
        extra = [str(x) for x in data.get("next_steps", []) if str(x).strip()][:3]
        if not extra:
            return {}
        return {"plan": plan + extra, "replans": state.get("replans", 0) + 1}

    async def memory_writer(state: AgentState) -> dict:
        if not s.auto_memory or is_trivial(state.get("request", "")):
            return {}
        answer = text_of(state["messages"][-1])
        hits = await asyncio.to_thread(rt.memory.search, state["request"], 8, 0.15, False)
        known = "\n".join(f"- {h.content}" for h in hits) or "(none)"
        data = await ask_json(MEMORY_PROMPT.format(known=known, request=state["request"], answer=answer[:1500]))
        for m in (data or {}).get("memories", [])[:5]:
            if isinstance(m, dict) and str(m.get("content", "")).strip():
                try:
                    importance = float(m.get("importance", 0.5))
                except (TypeError, ValueError):
                    importance = 0.5
                try:
                    await asyncio.to_thread(rt.memory.add, str(m["content"]), str(m.get("kind", "fact")), importance)
                except Exception as exc:
                    log.warning("could not store memory: %s", exc)
        return {}

    # -------------------------------------------------------------- routing
    def after_executor(state: AgentState) -> Literal["tools", "advance_step"]:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "advance_step"

    def after_advance(state: AgentState) -> Literal["executor", "reflect"]:
        return "executor" if state["step"] < len(state.get("plan", [])) else "reflect"

    def after_reflect(state: AgentState) -> Literal["executor", "memory_writer"]:
        return "executor" if state["step"] < len(state.get("plan", [])) else "memory_writer"

    g = StateGraph(AgentState)
    g.add_node("load_context", load_context)
    g.add_node("planner", planner)
    g.add_node("executor", executor)
    g.add_node("tools", tools_node)
    g.add_node("advance_step", advance_step)
    g.add_node("reflect", reflect)
    g.add_node("memory_writer", memory_writer)
    g.add_edge(START, "load_context")
    g.add_edge("load_context", "planner")
    g.add_edge("planner", "executor")
    g.add_conditional_edges("executor", after_executor)
    g.add_edge("tools", "executor")
    g.add_conditional_edges("advance_step", after_advance)
    g.add_conditional_edges("reflect", after_reflect)
    g.add_edge("memory_writer", END)
    return g.compile(checkpointer=checkpointer)


def final_answer(state: dict[str, Any]) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, AIMessage) and not msg.tool_calls and text_of(msg).strip():
            return text_of(msg)
    return ""
