"""The Class 2 notice corpus and the three tools the Lecture 3 agent can call.

Corpus: the 50 domain notices from Lecture 2 (lecture02/data/notices.json). Each notice
gets a title and a category from its Class 2 labels (notice_type and domain), the way an
inbox shows a subject line and a folder. load_corpus() returns a fresh copy for every
trial, so no trial can change what the next one sees.

Tool contracts (the model is sent each input schema; results are checked against each
output schema):

  search_notices(query: str, required, non-empty)
      -> {"ok": true, "query": str, "count": int,
          "results": [{"id": str, "title": str}, ...]}       best matches first, at most 10
  get_notice(notice_id: str, required, e.g. "n07")
      -> {"ok": true, "id", "title", "category", "text"}
      or {"ok": false, "error_type": "missing_notice", "error": str}
  list_notices(limit: int 1..50, required; category: one of CATEGORIES, optional)
      -> {"ok": true, "category": str | null, "total": int,
          "results": [{"id": str, "title": str}, ...]}       at most `limit` items
"""
import hashlib
import json
import re
from pathlib import Path

from sqlagent.tools import Tool, result_schema

ROOT = Path(__file__).resolve().parent.parent
NOTICES = ROOT / "lecture02" / "data" / "notices.json"
LABELS = ROOT / "lecture02" / "data" / "answer_key.json"
CATEGORIES = ["expiry", "renewal", "transfer", "suspension", "payment", "other"]
SEARCH_LIMIT = 10
# words that match nearly every notice, so they would only add noise to a search
STOPWORDS = {"the", "and", "for", "about", "notice", "notices", "domain", "with", "that",
             "which", "what", "this", "from", "your", "find"}


def corpus_version():
    """Name + content hash: any edit to the notices or their labels changes it."""
    digest = hashlib.sha256(NOTICES.read_bytes() + LABELS.read_bytes()).hexdigest()[:12]
    return f"class2-notices-v1+{digest}"


def load_corpus():
    labels = json.loads(LABELS.read_text())
    corpus = {}
    for n in json.loads(NOTICES.read_text()):
        lab = labels[n["id"]]
        corpus[n["id"]] = {"id": n["id"], "category": lab["notice_type"],
                           "title": f"{lab['notice_type'].capitalize()} notice for "
                                    f"{lab['domain']}",
                           "text": n["text"]}
    return corpus


def normalize_id(notice_id):
    """'n7', 'N07', 'n-007' -> 'n07'. Anything else is returned unchanged."""
    m = re.fullmatch(r"\s*[nN]-?0*(\d{1,3})\s*", str(notice_id))
    return f"n{int(m.group(1)):02d}" if m else str(notice_id).strip()


def _brief(n):
    return {"id": n["id"], "title": n["title"]}


def search_notices(corpus, query):
    words = [w for w in re.findall(r"[\w.-]+", query.lower())
             if len(w) > 2 and w not in STOPWORDS] or [query.lower().strip()]
    scored = []
    for n in corpus.values():
        hay = f"{n['title']} {n['text']}".lower()
        score = sum(w in hay for w in words)
        if score:
            scored.append((-score, n["id"], n))
    results = [_brief(n) for _, _, n in sorted(scored)[:SEARCH_LIMIT]]
    return {"ok": True, "query": query, "count": len(results), "results": results}


def get_notice(corpus, notice_id):
    nid = normalize_id(notice_id)
    if nid not in corpus:
        return {"ok": False, "error_type": "missing_notice",
                "error": f"no notice with id {notice_id!r}. Notice ids run from n01 to "
                         f"n{len(corpus):02d}; use search_notices to find one."}
    return {"ok": True, **corpus[nid]}


def list_notices(corpus, limit, category=None):
    items = [n for n in corpus.values() if category is None or n["category"] == category]
    return {"ok": True, "category": category, "total": len(items),
            "results": [_brief(n) for n in items[:limit]]}


_BRIEFS = {"type": "array", "items": {"type": "object", "required": ["id", "title"],
                                      "properties": {"id": {"type": "string"},
                                                     "title": {"type": "string"}}}}

SEARCH = Tool(
    "search_notices",
    "Search the notices by words (a domain name, a registrar, a topic such as "
    "'overdue invoice'). Returns up to 10 matching notice ids and titles, best first.",
    {"type": "object", "additionalProperties": False, "required": ["query"],
     "properties": {"query": {"type": "string", "minLength": 1}}},
    result_schema(query={"type": "string"}, count={"type": "integer"}, results=_BRIEFS))
GET = Tool(
    "get_notice",
    "Read one notice by id (n01 to n50). Returns its full text, or a missing_notice error.",
    {"type": "object", "additionalProperties": False, "required": ["notice_id"],
     "properties": {"notice_id": {"type": "string", "minLength": 1,
                                  "description": "e.g. n07"}}},
    {"anyOf": [result_schema(id={"type": "string"}, title={"type": "string"},
                             category={"type": "string"}, text={"type": "string"}),
               {"type": "object", "required": ["ok", "error_type", "error"],
                "properties": {"ok": {"type": "boolean", "enum": [False]},
                               "error_type": {"enum": ["missing_notice"]},
                               "error": {"type": "string"}}}]})
LIST = Tool(
    "list_notices",
    "List notice ids and titles, optionally only one category. `total` is how many "
    "notices match; `results` holds at most `limit` of them.",
    {"type": "object", "additionalProperties": False, "required": ["limit"],
     "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 50},
                    "category": {"enum": CATEGORIES}}},
    result_schema(category={"type": ["string", "null"]}, total={"type": "integer"},
                  results=_BRIEFS))


def make_tools(corpus):
    """The three tools bound to one corpus copy: {name: Tool}."""
    from dataclasses import replace
    return {
        "search_notices": replace(SEARCH, fn=lambda a: search_notices(corpus, a["query"])),
        "get_notice": replace(GET, fn=lambda a: get_notice(corpus, a["notice_id"])),
        "list_notices": replace(LIST, fn=lambda a: list_notices(corpus, a["limit"],
                                                                a.get("category"))),
    }
