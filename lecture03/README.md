# Lecture 3: a three-tool agent over the Class 2 notices

A Python agent that answers questions about the 50 domain notices from Lecture 2
(`lecture02/data/notices.json`) by calling three tools. It has scripted-model tests and
was evaluated on 20 tasks x 3 trials with the local `qwen2.5:3b`.

No staff `loop.py` was provided, so `loop.py` here extends this repo's own Lecture 1 loop.
It reuses the Ollama client and cost ledger (`sqlagent/llm.py`), the tool contract and
validator (`sqlagent/tools.py`), retry classification (`sqlagent/agent.is_retryable`) and
the pass@k metrics (`sqlagent/evaluate.py`).

## Setup and commands

Python 3.10+, standard library only. For the evaluation you also need Ollama running with
`qwen2.5:3b` (`ollama pull qwen2.5:3b`). Run everything from the repo root.

```bash
python3 -m unittest -v lecture03.test_agent      # scripted-model loop tests (offline)
python3 -m unittest -v lecture03.test_graders    # graders, task set, metrics (offline)
python3 -m lecture03.evaluate                    # 20 tasks x 3 trials = 60 attempts
python3 -m lecture03.evaluate --regrade runs/lecture03/qwen2.5-3b   # re-grade, no model
```

The evaluation writes `runs/lecture03/qwen2.5-3b/`: `runs.jsonl` (60 lines),
`summary.json` and `summary.md`.

## Files

| File | What it holds |
|---|---|
| `loop.py` | `run_task()`: the agent loop and the run record; the system prompt |
| `notices.py` | the corpus (fresh copy per trial) and the three tools with their contracts |
| `tasks.json` | the 20 tasks: id, category, prompt, fixture, expected result |
| `graders.py` | code graders: pass/fail and a reason for every attempt |
| `evaluate.py` | the one-command evaluation and the summary |
| `test_agent.py` | scripted-model tests of the loop, including the 3 required cases |
| `test_graders.py` | graders, task-set checks, the Pass-Fail-Pass metric example |

## Tools and their contracts

Every tool is a `Tool` (from `sqlagent/tools.py`) with an input schema and an output
schema. The model is sent the input schema. The loop checks the arguments against it
before running the tool, and checks the result against the output schema after.

| Tool | Arguments | Result |
|---|---|---|
| `search_notices` | `query`: string, required, not empty. No other fields. | `{"ok": true, "query": str, "count": int, "results": [{"id", "title"}]}`: notices containing the query words, best match first, at most 10 |
| `get_notice` | `notice_id`: string, required, e.g. `"n07"` (`N7` and `n-007` are accepted too) | `{"ok": true, "id", "title", "category", "text"}`, or `{"ok": false, "error_type": "missing_notice", "error": str}` |
| `list_notices` | `limit`: integer 1–50, required; `category`: optional, one of `expiry`, `renewal`, `transfer`, `suspension`, `payment`, `other` | `{"ok": true, "category": str or null, "total": int, "results": [{"id", "title"}]}`: `total` is how many match, `results` holds at most `limit` |

A notice's title (`"Expiry notice for rahmantraders.com"`) and category come from its
Lecture 2 labels (`notice_type`, `domain`), like an inbox subject line and folder. The
corpus version is `class2-notices-v1+<hash of the notices and labels>`, so any edit
changes it.

## The loop (`loop.py`)

Each step is **one model request**, including the one that gives the final answer. The
model is injectable: any `model(messages, tools) -> ChatResult`. Tests pass a scripted
fake; the evaluation passes `ollama_model(OllamaChat(...))`.

1. **Tool calls.** Every call in a reply is validated before any of them runs. It must
   name a registered tool, and its arguments must match that tool's input schema. If
   either check fails, the reply is malformed and the attempt stops, so the handler
   never runs. Valid calls run in order. Each result goes back as a `tool` message whose
   `tool_call_id` matches the call (Ollama's id when it gives one, otherwise
   `call_<step>_<n>`).
2. **Tool exceptions.** An expected exception (`TimeoutError`, any `OSError`,
   `LookupError`, `ValueError`) becomes an observation,
   `{"ok": false, "error_type": "TimeoutError", "error": ...}`, so the model can try again
   while steps remain. A result that breaks the tool's output schema becomes a
   `malformed_tool_output` observation. Any other exception is a bug: it propagates, and
   the evaluation still writes a `crashed` record.
3. **Final answer.** A reply with no tool calls is the final answer. It must contain a
   line `ANSWER: <value>`; the last such line is the answer.

| Terminal status | When |
|---|---|
| `completed` | a valid final answer |
| `malformed_reply` | unknown tool, invalid arguments, no `ANSWER:` line, or a reply cut off by the output limit |
| `step_limit` | `max_steps` model requests (default 6) without a final answer |
| `cost_cap` | the attempt's notional cost reached `cost_cap_usd` before the next request |
| `model_error` | Ollama failed and retrying did not help, or the error cannot be fixed by retrying (e.g. model not found) |

**Carried over from the agent upgrades** (the cost ledger, cost cap and retries):
- Every attempt records its input/output tokens and notional cost.
- `--cost-cap` stops an attempt once it has cost that much.
- A transient model failure (connection, timeout, 429, 5xx) is retried within the same
  attempt, up to `--max-retries` (3), after 1 s, 2 s, then 4 s. A failed request is not a
  model decision, so it is not counted as a step. It is counted in `retries`.

## Run records (`runs.jsonl`)

One JSON object per attempt. A retry within an attempt stays in that attempt's record; each
trial gets its own `run_id` (`<task>-t<trial>-<random hex>`).

| Field | Meaning |
|---|---|
| `task_id`, `run_id`, `trial`, `model` | which task, which attempt |
| `status`, `final_answer`, `answer`, `error` | terminal status, the full final reply, the parsed `ANSWER:` value, and why it stopped if it failed |
| `steps`, `tool_calls`, `retries` | model requests, tool executions, retried model failures |
| `trace` | one entry per step: `tool_calls` (each call with `call_id`, arguments, observation and ms), `final`, or `malformed` (with the reason) |
| `tokens`, `cost_usd` | `{"input", "output", "total"}` summed over the attempt's model calls, and the notional cost |
| `wall_clock_ms` | from the start of the attempt to its terminal state, model and tool time included |
| `passed`, `reason` | the grader's verdict and why |

**Reporting policy for tokens and cost.** Ollama reports input and output tokens on every
call. Cost uses the Lecture 2 teaching rates: $2 per million input tokens, $8 per million
output tokens. It is notional, since local inference has no bill. If any reply in an
attempt reports no usage (the scripted model in the tests, for example), that attempt's
tokens and cost are `null`, not 0, so missing data is never counted as free.

Reading a trace: the test
`test_tool_exception_becomes_an_observation_and_the_agent_recovers` reproduces the example
from the brief:
1. `get_notice("n04")` times out, and a `TimeoutError` observation goes back to the model.
2. The model asks again and gets the notice text.
3. The model answers `2026-12-31`, and the attempt ends `completed`.

That is 3 steps and 2 tool executions.

## Tasks and graders

There are 20 tasks in `tasks.json`. The expected result is only in `expect`, which the
grader reads; it is never in the prompt. A test checks that no answer appears in any
prompt or in the system prompt. That test caught a leak: a format example in the first
system prompt used t01's answer date.

| Category | Tasks | What it tests |
|---|---|---|
| direct_lookup | t01, t02 | read a notice by id; a US month-first date |
| deadline_among_dates | t03, t04, t05 | sent date vs expiry, old vs new expiry, invoice due date vs expiry |
| search_by_topic | t06, t10, t11, t12, t16, t17 | no id given: find the notice by domain or topic first |
| absent_deadline | t07, t08, t09, t15 | the notice states no such date or amount: answer NONE, don't invent one |
| amount | t13, t14 | amount plus ISO currency; a total, not one part |
| list | t18, t19 | list by category: a count, every id |
| missing_notice | t20 | the id doesn't exist: the structured error leads to NOT_FOUND |

The graders in `graders.py` take the `ANSWER:` value and check it by kind:
- date: format `YYYY-MM-DD` and the exact value
- text: case and spacing ignored
- number
- amount and currency
- set of ids
- `NONE`
- `NOT_FOUND`

A correct format is not enough. Each task lists known wrong values with a reason, so a
failure says *which* mistake was made, for example "gave the date the notice was sent" or
"gave the suspension date as the expiry". An attempt that did not complete fails with its
status and the loop's reason.

Metrics, over 20 tasks:
- **pass@3:** tasks with at least one passing trial, divided by 20
- **pass^3:** tasks passing all three trials, divided by 20
- **per-trial pass rate:** passing attempts divided by 60

Fresh trials: each trial gets a new conversation, a new `OllamaChat` (empty ledger, seed =
trial number) and a new copy of the corpus.

## Results

`python3 -m lecture03.evaluate` on 2026-12-02. The full table is in
`runs/lecture03/qwen2.5-3b/summary.md`, and all 60 attempts are in `runs.jsonl`.

To reproduce:
- model `qwen2.5:3b` (Ollama id `357c53fb659c`), CPU only
- corpus `class2-notices-v1+5d5b5956b487`
- system prompt sha256 `c1615161a4fc…` (full text in `summary.json`)
- temperature 0.3, seed = trial number, `num_ctx` 4096, `num_predict` 512, `max_steps` 6, 3 retries, no cost cap

| Metric | Value |
|---|---|
| **pass@3** (tasks with at least one pass / 20) | **0.55** (11 tasks) |
| **pass^3** (tasks passing all 3 trials / 20) | **0.45** (9 tasks) |
| **per-trial pass rate** (passing attempts / 60) | **0.50** (30) |
| median / p95 wall clock per attempt | 11.1 s / 23.9 s |
| notional cost | $0.2567 total, $0.0043 per attempt (115,076 tokens) |
| statuses | 43 completed, 17 malformed_reply, 0 step_limit |
| mean steps / tool calls per attempt | 2.35 / 1.35 |
| model retries | 0 (Ollama never failed) |

| Category | Passing trials |
|---|---|
| direct_lookup (t01, t02) | 4/6 |
| deadline_among_dates (t03–t05) | **9/9** |
| search_by_topic (t06, t10, t11, t12, t16, t17) | 9/18 |
| absent_deadline (t07–t09, t15) | 2/12 |
| amount (t13, t14) | 0/6 |
| list (t18, t19) | **6/6** |
| missing_notice (t20) | 0/3 |

### Common failure reasons
1. **No `ANSWER:` line (15 attempts).** The model often answers in its own format:
   - `NOT_FOUND` on its own line (t20, all 3 trials). The value is right, but the line is
     missing the required `ANSWER:` prefix.
   - `NOTER: n40` (t17).
   - Answering from the search titles without opening the notice (t01, t12).

   Under the assignment's rule this is a malformed reply. The loop is correct to stop:
   parsing free text loosely would hide the failure, not fix it.
2. **It copied the prompt's example values (5 attempts).** The format examples in the
   system prompt are `ANSWER: 2030-05-17` and `25.00 EUR`. The model returned
   `2030-05-17` for t08 (all 3 trials) and t09, and `94.00 EUR` for t14 (the amount is
   right, the currency is the example's). This is a flaw in my prompt, not only the model:
   an example value becomes an answer when the model has nothing better. **Next change:**
   use placeholders the model can't mistake for data (`ANSWER: <YYYY-MM-DD>`).
3. **Absent deadlines get a nearby date instead of NONE.** For t07 (all 3 trials) the
   model gave the suspension date as the expiry, even though rule 2 of the prompt names
   that exact mistake. For t13 it said `NONE` although 2,300 BDT is stated (2 trials),
   and once said 2,500.
4. **Exact-value strictness.** t11 answered `The Hostwise Team`, the notice's signature,
   instead of the registrar `Hostwise` (2 trials). The grader is right to fail it: Lecture
   2's answer key normalises the registrar to `Hostwise`.
5. **Cut-off replies (2 attempts, t14).** The output ran past `num_predict` = 512 tokens.
   The loop never accepts a truncated reply as an answer.

### What it shows
- **The loop and tools work.** All three tools are used correctly, and multi-date tasks
  (9/9) and category listing (6/6) are perfect.
- **The model's weak points are the answer contract and saying "not stated".** That is
  the same lesson as Lecture 2: the shape of the output is the weak point of a 3B model.
- **pass@3 vs pass^3 = 0.55 vs 0.45:** two tasks (t01, t09) pass only sometimes. The other
  9 failing tasks fail every trial, so their failures are systematic, not bad luck.
- **Likely fixes, in order:**
  1. placeholder examples in the prompt
  2. a grammar-constrained final answer (Lecture 2's `format`)
  3. one repair turn after a malformed reply, if the assignment allowed it

  None was applied after the run: these numbers are the first measurement.
