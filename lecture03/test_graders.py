"""Graders, task definitions and the pass@3 / pass^3 / per-trial metrics."""
import json
import unittest

from lecture03.evaluate import load_tasks, percentile, summarize
from lecture03.graders import grade
from lecture03.loop import SYSTEM
from lecture03.notices import LABELS

TASKS = {t["id"]: t for t in load_tasks()}


def rec(answer, status="completed"):
    return {"status": status, "answer": answer}


class GraderTests(unittest.TestCase):
    def test_date(self):
        self.assertEqual(grade(TASKS["t03"], rec("2026-12-31")), (True, "correct date"))
        # the right format is not enough: the sent date is the wrong date
        self.assertEqual(grade(TASKS["t03"], rec("2026-12-01")),
                         (False, "gave the date the notice was sent"))
        self.assertFalse(grade(TASKS["t03"], rec("31 December 2026"))[0])

    def test_absent_deadline(self):
        self.assertTrue(grade(TASKS["t07"], rec("NONE"))[0])
        self.assertEqual(grade(TASKS["t07"], rec("2026-12-06"))[1],
                         "gave the suspension date as the expiry")

    def test_amount_needs_value_and_currency(self):
        self.assertTrue(grade(TASKS["t13"], rec("2,300 BDT"))[0])
        self.assertFalse(grade(TASKS["t13"], rec("2300 USD"))[0])
        self.assertEqual(grade(TASKS["t14"], rec("80 USD"))[1], "gave only the redemption fee")

    def test_ids_text_number_missing(self):
        self.assertTrue(grade(TASKS["t19"], rec("n22, n36, n37, n38, n39, n40, n41"))[0])
        self.assertIn("missing ['n41']",
                      grade(TASKS["t19"], rec("n22, n36, n37, n38, n39, n40"))[1])
        self.assertTrue(grade(TASKS["t11"], rec("hostwise"))[0])
        self.assertTrue(grade(TASKS["t18"], rec("6"))[0])
        self.assertTrue(grade(TASKS["t20"], rec("NOT_FOUND"))[0])
        self.assertFalse(grade(TASKS["t20"], rec("NONE"))[0])

    def test_unfinished_attempt_fails_with_its_status(self):
        self.assertEqual(grade(TASKS["t01"], rec(None, "step_limit")),
                         (False, "status step_limit"))


class TaskSetTests(unittest.TestCase):
    def test_twenty_tasks_with_required_fields(self):
        self.assertEqual(len(TASKS), 20)
        for t in TASKS.values():
            for key in ("id", "category", "fixture", "prompt", "expect"):
                self.assertIn(key, t)

    def test_answers_stay_out_of_the_prompts(self):
        for t in TASKS.values():
            value = t["expect"].get("value")
            if isinstance(value, str):
                self.assertNotIn(value.lower(), (t["prompt"] + SYSTEM).lower(), t["id"])

    def test_date_answers_agree_with_the_class2_answer_key(self):
        key = json.loads(LABELS.read_text())
        pairs = {"t01": "n01", "t02": "n09", "t03": "n04", "t04": "n18", "t06": "n40",
                 "t07": "n31", "t08": "n19", "t09": "n25", "t10": "n02"}
        for tid, nid in pairs.items():
            want = TASKS[tid]["expect"].get("value")  # None for "none" tasks
            self.assertEqual(key[nid]["expires_on"], want, tid)

    def test_covers_the_required_kinds_of_task(self):
        cats = {t["category"] for t in TASKS.values()}
        self.assertTrue({"direct_lookup", "search_by_topic", "deadline_among_dates",
                         "absent_deadline"} <= cats)


class MetricTests(unittest.TestCase):
    def test_pass_fail_pass_example_from_the_brief(self):
        records = [{"task_id": "t01", "passed": p, "status": "completed", "reason": "x",
                    "wall_clock_ms": 1000, "cost_usd": 0.001, "steps": 2, "tool_calls": 1,
                    "retries": 0, "tokens": {"total": 10}} for p in (True, False, True)]
        s = summarize(records, {"trials": 3}, [TASKS["t01"]])
        self.assertEqual(s["pass@3"], 1.0)        # counts toward pass@3
        self.assertEqual(s["pass^3"], 0.0)        # but not toward pass^3
        self.assertAlmostEqual(s["per_trial_pass_rate"], 2 / 3, places=4)  # 2 passing trials

    def test_percentile(self):
        self.assertEqual(percentile(list(range(1, 101)), 95), 95)
        self.assertEqual(percentile([5], 95), 5)


if __name__ == "__main__":
    unittest.main()
