"""The Lecture 3 agent loop: one attempt at one task, written by hand.

Each step is one model request. The model replies with tool calls or a final answer:
  - tool calls: each must name a registered tool and pass arguments that match its input
    schema. Otherwise the reply is malformed and the attempt stops: an invalid call never
    reaches a handler. Valid calls run, and each result goes back to the model as a `tool`
    message tied to its call id. An expected tool exception (timeout, I/O error, lookup
    error) becomes a structured error observation, so the model can try again.
  - final answer: must end with a line `ANSWER: <value>`; otherwise it is malformed.
The attempt stops on a valid final answer (completed), a malformed reply
(malformed_reply), the step cap (step_limit), the cost cap (cost_cap), or a model error
that retrying did not fix (model_error).

The model is injectable: any callable model(messages, tools) -> sqlagent.llm.ChatResult.
Tests pass a scripted fake; evaluation passes ollama_model(OllamaChat(...)).

Assignment 2 features carried over from the SQL agent:
  - cost ledger: tokens and notional cost (Lecture 2 teaching rates) for every attempt;
  - cost cap: no new model request once the attempt has cost cost_cap_usd;
  - retries: a transient model failure (Ollama down, timeout, 429, 5xx) is retried up to
    max_retries times with exponential backoff. A retried request that failed is not a
    model decision, so it is not counted as a step; it is counted in `retries`.
"""
import json
import re
import time
import uuid

from sqlagent.agent import is_retryable, parse_text_tool_call
from sqlagent.llm import notional_cost
from sqlagent.tools import validate

SYSTEM = """You answer questions about a corpus of 50 domain-name notices (ids n01 to n50) \
by calling tools: search_notices, get_notice, list_notices.

Rules:
1. Never answer from memory. Read the notice with get_notice before answering anything
   about its contents. Use search_notices when you are not given a notice id.
2. Answer exactly what is asked. An expiry date is the date the domain expires, not the
   date the notice was sent, a suspension date, or how long a code stays valid. A payment
   deadline is the due date of the payment.
3. If a tool returns an error, read it and decide: try again, or answer. A
   missing_notice error means the notice does not exist: answer NOT_FOUND.
4. When you are done, stop calling tools. Your final reply is one short sentence, then
   a last line that starts with the word ANSWER and a colon. A complete final reply looks
   like this:
   The domain expires on 17 May 2030.
   ANSWER: 2030-05-17
   Value formats:
   - dates as YYYY-MM-DD, e.g. ANSWER: 2030-05-17
   - money as amount and ISO currency code, e.g. ANSWER: 25.00 EUR
   - several notice ids comma-separated, e.g. ANSWER: n03, n17
   - ANSWER: NONE if the notice does not state what was asked
   - ANSWER: NOT_FOUND if the notice id does not exist"""

ANSWER_RE = re.compile(r"^\s*\**ANSWER\**\s*:\**\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
# Tool failures the loop turns into observations. Anything else is a bug and propagates.
EXPECTED_TOOL_ERRORS = (OSError, LookupError, ValueError)  # OSError covers TimeoutError


def parse_answer(text):
    """The value of the last `ANSWER:` line, or None."""
    found = [v.strip("*` ") for v in ANSWER_RE.findall(text or "")]  # markdown emphasis
    return found[-1] if found and found[-1] else None


def ollama_model(llm):
    """Adapt sqlagent.llm.OllamaChat (with its ledger) to the model interface."""
    return lambda messages, tools: llm.chat(messages, tools=tools)


def _sum(values):
    """Sum token counts; None (unavailable) if any reply did not report usage."""
    return None if any(v is None for v in values) else sum(values)


def run_task(model, prompt, tools, *, task_id, run_id=None, max_steps=6, system=SYSTEM,
             cost_cap_usd=None, max_retries=3, retry_backoff=1.0, sleep=time.sleep):
    """One attempt. tools: {name: sqlagent.tools.Tool}. Returns the run record."""
    t0 = time.perf_counter()
    record = {"task_id": task_id, "run_id": run_id or uuid.uuid4().hex,
              "status": None, "final_answer": None, "answer": None, "steps": 0,
              "tool_calls": 0, "retries": 0, "error": None, "trace": [],
              "tokens": {"input": 0, "output": 0, "total": 0}, "cost_usd": 0.0,
              "wall_clock_ms": 0}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    specs = [t.spec() for t in tools.values()]
    usage_in, usage_out = [], []

    def finish(status, **extra):
        record.update(status=status, **extra)
        tin, tout = _sum(usage_in), _sum(usage_out)
        known = None not in (tin, tout)
        record["tokens"] = {"input": tin, "output": tout,
                            "total": tin + tout if known else None}
        record["cost_usd"] = notional_cost(tin, tout) if known else None
        record["wall_clock_ms"] = round((time.perf_counter() - t0) * 1000)
        return record

    def malformed(step, reply, reason):
        record["trace"].append({"step": step, "kind": "malformed", "content": reply.content,
                                "reason": reason})
        return finish("malformed_reply", error=reason)

    for step in range(1, max_steps + 1):
        tin, tout = _sum(usage_in), _sum(usage_out)
        if (cost_cap_usd is not None and None not in (tin, tout)
                and notional_cost(tin, tout) >= cost_cap_usd):
            return finish("cost_cap")
        while True:  # one model request, retried only on transient failures
            try:
                reply = model(messages, specs)
                break
            except Exception as e:
                if not is_retryable(e) or record["retries"] >= max_retries:
                    return finish("model_error", error=f"{type(e).__name__}: {e}")
                record["retries"] += 1
                sleep(retry_backoff * 2 ** (record["retries"] - 1))
        record["steps"] = step
        usage_in.append(reply.prompt_tokens)
        usage_out.append(reply.completion_tokens)

        calls = reply.tool_calls or parse_text_tool_call(reply.content)
        if not calls:
            if reply.done_reason == "length":
                return malformed(step, reply, "reply cut off by the output limit")
            answer = parse_answer(reply.content)
            if answer is None:
                return malformed(step, reply, "final answer has no 'ANSWER: <value>' line")
            record["trace"].append({"step": step, "kind": "final", "content": reply.content})
            return finish("completed", final_answer=reply.content, answer=answer)

        # validate every call before running any of them
        for c in calls:
            tool = tools.get(c.get("name"))
            if tool is None:
                return malformed(step, reply, f"unknown tool {c.get('name')!r}")
            args = c.get("arguments")
            errors = (validate(args, tool.input_schema) if isinstance(args, dict)
                      else ["arguments are not a JSON object"])
            if errors:
                return malformed(step, reply, f"invalid arguments for {tool.name}: "
                                              + "; ".join(errors))

        for i, c in enumerate(calls):
            c.setdefault("id", f"call_{step}_{i + 1}")
        messages.append({"role": "assistant", "content": reply.content or "",
                         "tool_calls": [{"id": c["id"], "function": {
                             "name": c["name"], "arguments": c["arguments"]}}
                                        for c in calls]})
        entry = {"step": step, "kind": "tool_calls", "content": reply.content, "calls": []}
        for c in calls:
            tool = tools[c["name"]]
            t_call = time.perf_counter()
            try:
                obs = tool.fn(c["arguments"])
                problems = validate(obs, tool.output_schema)
                if problems:
                    obs = {"ok": False, "error_type": "malformed_tool_output",
                           "error": f"{tool.name} returned output that breaks its "
                                    f"contract: {'; '.join(problems)}"}
            except EXPECTED_TOOL_ERRORS as e:
                obs = {"ok": False, "error_type": type(e).__name__,
                       "error": f"{tool.name} failed: {type(e).__name__}: {e}. "
                                "You may call it again."}
            record["tool_calls"] += 1
            entry["calls"].append({"call_id": c["id"], "name": c["name"],
                                   "arguments": c["arguments"], "observation": obs,
                                   "ms": round((time.perf_counter() - t_call) * 1000, 1)})
            messages.append({"role": "tool", "tool_call_id": c["id"], "tool_name": c["name"],
                             "content": json.dumps(obs, ensure_ascii=False)})
        record["trace"].append(entry)
    return finish("step_limit")
