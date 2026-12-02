"""Scripted-model tests for the Lecture 3 loop: no network, no model weights.

    python -m unittest -v lecture03.test_agent
"""
import json
import unittest
from copy import deepcopy
from dataclasses import replace

from lecture03.loop import parse_answer, run_task
from lecture03.notices import (CATEGORIES, GET, get_notice, list_notices, load_corpus,
                               make_tools, normalize_id, search_notices)
from sqlagent.llm import ChatResult
from sqlagent.tools import validate

N04 = load_corpus()["n04"]["text"]


def tool_call(name, **arguments):
    return ChatResult(tool_calls=[{"name": name, "arguments": arguments}],
                      prompt_tokens=None, completion_tokens=None)


def final(text):
    return ChatResult(content=text, prompt_tokens=None, completion_tokens=None)


class ScriptedModel:
    """Returns prepared replies in order and keeps a deep copy of every request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, messages, tools):
        self.requests.append(deepcopy(messages))
        if not self.replies:
            raise AssertionError("scripted model ran out of replies")
        return self.replies.pop(0)


class RequiredCases(unittest.TestCase):
    """The three cases the assignment requires."""

    def test_malformed_reply_never_runs_the_handler(self):
        executions = []
        tools = make_tools(load_corpus())
        tools["get_notice"] = replace(GET, fn=lambda a: executions.append(a) or {})
        model = ScriptedModel([tool_call("get_notice")])  # notice_id is missing
        run = run_task(model, "When does n04 expire?", tools, task_id="t")
        self.assertEqual(run["status"], "malformed_reply")
        self.assertEqual(executions, [])  # the handler never ran
        self.assertEqual(run["tool_calls"], 0)
        self.assertEqual(run["steps"], 1)
        self.assertIn("missing required field 'notice_id'", run["error"])

    def test_tool_exception_becomes_an_observation_and_the_agent_recovers(self):
        executions = []

        def flaky_lookup(args):
            executions.append(deepcopy(args))
            if len(executions) == 1:
                raise TimeoutError("notice store did not answer in 2 s")
            return {"ok": True, "id": "n04", "title": "Expiry notice for mysticlens.photo",
                    "category": "expiry", "text": N04}

        tools = make_tools(load_corpus())
        tools["get_notice"] = replace(GET, fn=flaky_lookup)
        model = ScriptedModel([
            tool_call("get_notice", notice_id="n04"),
            tool_call("get_notice", notice_id="n04"),
            final("It expires at the end of the year.\nANSWER: 2026-12-31"),
        ])
        run = run_task(model, "When does the domain in n04 expire?", tools, task_id="t")

        # the second request ends with the timeout observation ...
        timeout_obs = model.requests[1][-1]
        self.assertEqual(timeout_obs["role"], "tool")
        self.assertEqual(json.loads(timeout_obs["content"])["error_type"], "TimeoutError")
        # ... and the third with the successful one
        ok_obs = model.requests[2][-1]
        self.assertEqual(ok_obs["role"], "tool")
        self.assertIn("31 December 2026", json.loads(ok_obs["content"])["text"])
        # each observation is tied to the call that produced it
        self.assertEqual(timeout_obs["tool_call_id"],
                         model.requests[1][-2]["tool_calls"][0]["id"])
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["answer"], "2026-12-31")
        self.assertEqual(run["tool_calls"], 2)
        self.assertEqual(run["steps"], 3)
        self.assertEqual(executions, [{"notice_id": "n04"}, {"notice_id": "n04"}])

    def test_step_cap(self):
        model = ScriptedModel([
            tool_call("search_notices", query="mysticlens"),
            tool_call("get_notice", notice_id="n04"),
            final("ANSWER: 2026-12-31"),
        ])
        run = run_task(model, "q", make_tools(load_corpus()), task_id="t", max_steps=2)
        self.assertEqual(run["status"], "step_limit")
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(len(model.replies), 1)  # the final reply was never used
        self.assertIsNone(run["final_answer"])


class LoopTests(unittest.TestCase):
    def test_sample_question_is_answered_from_the_corpus(self):
        model = ScriptedModel([
            tool_call("search_notices", query="dhakabakery.com.bd"),
            tool_call("get_notice", notice_id="n02"),
            final("It expires on 5 February 2027.\nANSWER: 2027-02-05"),
        ])
        run = run_task(model, "When does dhakabakery.com.bd expire?",
                       make_tools(load_corpus()), task_id="t10")
        self.assertEqual((run["status"], run["answer"]), ("completed", "2027-02-05"))
        search = json.loads(model.requests[1][-1]["content"])
        self.assertEqual(search["results"][0]["id"], "n02")

    def test_missing_notice_is_a_structured_failure(self):
        model = ScriptedModel([tool_call("get_notice", notice_id="n77"),
                               final("There is no such notice.\nANSWER: NOT_FOUND")])
        run = run_task(model, "q", make_tools(load_corpus()), task_id="t20")
        obs = run["trace"][0]["calls"][0]["observation"]
        self.assertEqual((obs["ok"], obs["error_type"]), (False, "missing_notice"))
        self.assertEqual(run["status"], "completed")

    def test_unknown_tool_is_malformed(self):
        run = run_task(ScriptedModel([tool_call("delete_notice", notice_id="n01")]), "q",
                       make_tools(load_corpus()), task_id="t")
        self.assertEqual(run["status"], "malformed_reply")

    def test_final_answer_without_answer_line_is_malformed(self):
        run = run_task(ScriptedModel([final("It expires on 31 December 2026.")]), "q",
                       make_tools(load_corpus()), task_id="t")
        self.assertEqual(run["status"], "malformed_reply")
        self.assertIsNone(run["final_answer"])

    def test_tool_call_written_as_text_is_accepted(self):
        model = ScriptedModel([
            final('{"name": "get_notice", "arguments": {"notice_id": "n04"}}'),
            final("ANSWER: 2026-12-31")])
        run = run_task(model, "q", make_tools(load_corpus()), task_id="t")
        self.assertEqual((run["status"], run["tool_calls"]), ("completed", 1))

    def test_transient_model_error_is_retried_in_the_same_attempt(self):
        replies = iter([ConnectionError("ollama restarting"), final("ANSWER: NONE")])

        def model(messages, tools):
            r = next(replies)
            if isinstance(r, Exception):
                raise r
            return r
        slept = []
        run = run_task(model, "q", make_tools(load_corpus()), task_id="t", sleep=slept.append)
        self.assertEqual((run["status"], run["retries"], run["steps"]), ("completed", 1, 1))
        self.assertEqual(slept, [1.0])

    def test_cost_ledger_and_cap(self):
        def priced(r):
            return replace(r, prompt_tokens=4000, completion_tokens=1000)  # $0.016 a step
        model = ScriptedModel([priced(tool_call("list_notices", limit=5))] * 3
                              + [priced(final("ANSWER: NONE"))])
        run = run_task(model, "q", make_tools(load_corpus()), task_id="t",
                       cost_cap_usd=0.03)
        self.assertEqual(run["status"], "cost_cap")
        self.assertEqual(run["steps"], 2)
        self.assertEqual(run["tokens"], {"input": 8000, "output": 2000, "total": 10000})
        self.assertAlmostEqual(run["cost_usd"], 0.032)

    def test_unavailable_usage_is_null_not_zero(self):
        run = run_task(ScriptedModel([final("ANSWER: NONE")]), "q",
                       make_tools(load_corpus()), task_id="t")
        self.assertEqual(run["tokens"], {"input": None, "output": None, "total": None})
        self.assertIsNone(run["cost_usd"])

    def test_record_is_one_json_line_with_a_readable_trace(self):
        model = ScriptedModel([tool_call("get_notice", notice_id="n04"),
                               final("ANSWER: 2026-12-31")])
        run = run_task(model, "q", make_tools(load_corpus()), task_id="t03", run_id="r1")
        line = json.dumps(run)
        self.assertNotIn("\n", line)
        back = json.loads(line)
        for key in ["task_id", "run_id", "status", "final_answer", "steps", "tool_calls",
                    "tokens", "cost_usd", "wall_clock_ms", "trace"]:
            self.assertIn(key, back)
        self.assertEqual([t["kind"] for t in back["trace"]], ["tool_calls", "final"])
        self.assertEqual(back["trace"][0]["calls"][0]["name"], "get_notice")


class ToolContractTests(unittest.TestCase):
    corpus = load_corpus()

    def test_real_outputs_match_their_contracts(self):
        tools = make_tools(self.corpus)
        cases = [("search_notices", {"query": "overdue invoice"}),
                 ("search_notices", {"query": "zzz-nothing"}),
                 ("get_notice", {"notice_id": "n10"}),
                 ("get_notice", {"notice_id": "n99"}),
                 ("list_notices", {"limit": 3}),
                 ("list_notices", {"limit": 50, "category": "payment"})]
        for name, args in cases:
            with self.subTest(name=name, args=args):
                self.assertEqual(validate(args, tools[name].input_schema), [])
                self.assertEqual(validate(tools[name].fn(args), tools[name].output_schema), [])

    def test_input_contracts_reject_bad_arguments(self):
        tools = make_tools(self.corpus)
        self.assertTrue(validate({"limit": 0}, tools["list_notices"].input_schema))
        self.assertTrue(validate({"limit": 5, "category": "spam"},
                                 tools["list_notices"].input_schema))
        self.assertTrue(validate({"limit": "5"}, tools["list_notices"].input_schema))
        self.assertTrue(validate({"query": ""}, tools["search_notices"].input_schema))
        self.assertTrue(validate({"id": "n01"}, tools["get_notice"].input_schema))

    def test_search_list_and_lookup(self):
        self.assertEqual(search_notices(self.corpus, "overdue invoice")["results"][0]["id"],
                         "n40")
        listing = list_notices(self.corpus, 3, "suspension")
        self.assertEqual((listing["total"], len(listing["results"])), (6, 3))
        self.assertEqual(sum(list_notices(self.corpus, 50, c)["total"] for c in CATEGORIES),
                         50)
        self.assertEqual(get_notice(self.corpus, "N-7")["id"], "n07")
        self.assertEqual(normalize_id("n1"), "n01")

    def test_each_trial_gets_a_fresh_corpus(self):
        a = load_corpus()
        a["n01"]["text"] = "changed"
        self.assertNotEqual(load_corpus()["n01"]["text"], "changed")

    def test_parse_answer_takes_the_last_answer_line(self):
        self.assertEqual(parse_answer("x\nANSWER: 1\n**Answer:** 2027-01-14"), "2027-01-14")
        self.assertIsNone(parse_answer("ANSWER:   "))


if __name__ == "__main__":
    unittest.main()
