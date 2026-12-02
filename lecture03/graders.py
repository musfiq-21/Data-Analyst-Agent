"""Code graders: parse the `ANSWER:` value and check it against the task's expected result.

grade(task, record) -> (passed, reason). The expected result lives only in tasks.json and
here; it is never put in the model prompt. A task's `wrong` map names known wrong values
(e.g. the date the notice was sent) so the reason says *which* mistake was made.
"""
import math
import re

DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
ID_RE = re.compile(r"\bn\d{2}\b", re.IGNORECASE)
NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
NONE_WORDS = {"none", "null", "n/a", "not stated", "no date", "nothing"}


def _norm(s):
    return " ".join(str(s).casefold().split())


def _known_mistake(expect, value):
    for wrong, why in expect.get("wrong", {}).items():
        if _norm(wrong) in _norm(value):
            return why
    return None


def grade(task, record):
    expect, kind = task["expect"], task["expect"]["kind"]
    if record["status"] != "completed":
        detail = record.get("error")
        return False, f"status {record['status']}" + (f": {detail}" if detail else "")
    value = record["answer"] or ""
    v = _norm(value)
    if kind == "none":
        if v in NONE_WORDS:
            return True, "correctly said the notice does not state it"
        return False, _known_mistake(expect, value) or f"invented a value: {value!r}"
    if kind == "not_found":
        if v.replace(" ", "_") in {"not_found", "notfound"}:
            return True, "reported the missing notice"
        return False, f"did not report the missing notice: {value!r}"
    if v in NONE_WORDS or v == "not_found":
        return False, f"said {value!r} but the answer is stated"
    if kind == "date":
        if not DATE_RE.fullmatch(value):
            return False, f"not a YYYY-MM-DD date: {value!r}"
        if value == expect["value"]:
            return True, "correct date"
        return False, _known_mistake(expect, value) or f"wrong date {value}"
    if kind == "text":
        if v == _norm(expect["value"]):
            return True, "correct"
        return False, _known_mistake(expect, value) or f"wrong value {value!r}"
    if kind == "number":
        nums = [float(n.replace(",", "")) for n in NUM_RE.findall(value)]
        if len(nums) == 1 and math.isclose(nums[0], expect["value"]):
            return True, "correct number"
        return False, f"wrong number {value!r}"
    if kind == "amount":
        nums = [float(n.replace(",", "")) for n in NUM_RE.findall(value)]
        codes = re.findall(r"\b[A-Z]{3}\b", value.upper())
        if len(nums) != 1:
            return False, _known_mistake(expect, value) or f"not one amount: {value!r}"
        if not math.isclose(nums[0], expect["value"], abs_tol=0.005):
            return False, _known_mistake(expect, value) or f"wrong amount {value!r}"
        if codes != [expect["currency"]]:
            return False, f"amount right but currency is not {expect['currency']}: {value!r}"
        return True, "correct amount and currency"
    if kind == "ids":
        got = sorted({i.lower() for i in ID_RE.findall(value)})
        want = sorted(expect["value"])
        if got == want:
            return True, "correct ids"
        missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        return False, f"wrong ids (missing {missing}, extra {extra})"
    raise ValueError(f"unknown expect kind {kind!r}")
