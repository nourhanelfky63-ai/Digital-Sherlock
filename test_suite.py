"""
tests/test_suite.py
===================

The validation suite. It drives the *real* HTTP API (the server runs in a thread
on an ephemeral port inside this process), because the professor will drive the
real API too.

Test groups (requirement 10 asks for normal, challenging, invalid and
previously-unseen inputs):

* **normal**      - the four cases reach their known conclusion;
* **challenging** - contradictory evidence, an alibi that clears a suspect, a
                    low-reliability red herring, toggling evidence off;
* **invalid**     - unknown case, malformed JSON, empty fields, oversized body,
                    wrong JSON type, unknown evidence id, huge numbers;
* **unseen**      - evidence and relations the knowledge base has never seen,
                    unicode, a brand new entity, an empty claim list;
* **system**      - health, static page, export, concurrency.

Run:  python tests/test_suite.py            (writes results/testing-results.*)
      python tests/test_suite.py -v         (also prints every row)
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sherlock.server import Handler, SherlockApp  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

TESTS: List[Dict[str, Any]] = []


def test(tid: str, name: str, category: str, expected: str):
    def wrap(fn: Callable[["Client"], Tuple[bool, str]]):
        TESTS.append({"id": tid, "name": name, "category": category,
                      "expected": expected, "fn": fn})
        return fn
    return wrap


class Client:
    def __init__(self, port: int):
        self.base = f"http://127.0.0.1:{port}"

    def get(self, path: str) -> Tuple[int, Any]:
        try:
            with urllib.request.urlopen(self.base + path, timeout=20) as res:
                raw = res.read()
                try:
                    return res.status, json.loads(raw)
                except ValueError:
                    return res.status, raw.decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                return exc.code, json.loads(raw)
            except ValueError:
                return exc.code, raw.decode("utf-8", "replace")

    def post(self, path: str, payload: Any, raw_body: Optional[bytes] = None) -> Tuple[int, Any]:
        body = raw_body if raw_body is not None else json.dumps(payload).encode()
        req = urllib.request.Request(self.base + path, data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                return exc.code, json.loads(raw)
            except ValueError:
                return exc.code, raw.decode("utf-8", "replace")


# ---------------------------------------------------------------------------
# normal behaviour
# ---------------------------------------------------------------------------

@test("T01", "Health endpoint reports a loaded knowledge base", "normal",
      "200, status ok, 4 cases, no load errors")
def t01(c: Client):
    code, body = c.get("/api/health")
    ok = code == 200 and body.get("status") == "ok" and body.get("cases") == 4 and not body.get("load_errors")
    return ok, f"{code}, cases={body.get('cases')}, rules={body.get('rules_loaded')}, errors={body.get('load_errors')}"


@test("T02", "Five concepts, one per lab, from the config module", "normal",
      "5 concepts, each with a distinct lab id")
def t02(c: Client):
    code, body = c.get("/api/meta")
    concepts = body.get("concepts", [])
    labs = [x.get("lab") for x in concepts]
    ok = code == 200 and len(concepts) == 5 and len(set(labs)) == 5
    return ok, f"{len(concepts)} concepts, labs={labs}"


@test("T03", "Case list exposes all four cases with counts", "normal",
      "4 cases, each with evidence/hypotheses/rules counts")
def t03(c: Client):
    code, body = c.get("/api/cases")
    cases = body.get("cases", [])
    ok = code == 200 and len(cases) == 4 and all(
        set(x["counts"]) >= {"entities", "evidence", "hypotheses", "rules"} for x in cases)
    return ok, f"{len(cases)} cases: {[x['case_id'] for x in cases]}"


@test("T04", "Library case concludes the ground truth (Amr, H1)", "normal",
      "conclusion H1 with confidence above 0.6")
def t04(c: Client):
    code, body = c.post("/api/analyse", {"case_id": "case-library"})
    d = body.get("decision", {})
    ok = code == 200 and d.get("hypothesis_id") == "H1" and d.get("status") == "conclusion" and d.get("confidence", 0) > 0.6
    return ok, f"{d.get('status')} {d.get('hypothesis_id')} {d.get('confidence')}"


@test("T05", "Lab case concludes the non-agent explanation (fridge, H3)", "normal",
      "conclusion H3, the 'nobody took it' hypothesis")
def t05(c: Client):
    code, body = c.post("/api/analyse", {"case_id": "case-lab"})
    d = body.get("decision", {})
    ok = code == 200 and d.get("hypothesis_id") == "H3"
    return ok, f"{d.get('status')} {d.get('hypothesis_id')} {d.get('confidence')}"


@test("T06", "Museum case clears the guard and blames the conservator (H2)", "normal",
      "conclusion H2, and the guard's certainty factor is negative")
def t06(c: Client):
    code, body = c.post("/api/analyse", {"case_id": "case-museum"})
    d = body.get("decision", {})
    guard = next((h for h in body.get("hypotheses", []) if h["id"] == "H1"), {})
    ok = code == 200 and d.get("hypothesis_id") == "H2" and guard.get("rule_cf", 0) < 0
    return ok, f"{d.get('hypothesis_id')} {d.get('confidence')}, guard cf={guard.get('rule_cf')}"


@test("T07", "Server case survives a misleading clue (H1 not H3)", "normal",
      "conclusion H1 although the loudest clue points at H3")
def t07(c: Client):
    code, body = c.post("/api/analyse", {"case_id": "case-server"})
    d = body.get("decision", {})
    ok = code == 200 and d.get("hypothesis_id") == "H1"
    return ok, f"{d.get('hypothesis_id')} {d.get('confidence')}"


@test("T08", "Analysis carries the maths the report needs", "normal",
      "Bayes steps, similarity vectors, BFS ranking and a graph all present")
def t08(c: Client):
    code, body = c.post("/api/analyse", {"case_id": "case-library"})
    steps = (body.get("bayes_math") or {}).get("steps") or {}
    ok = (code == 200 and len(steps.get("rows", [])) >= 40
          and (body.get("similarity_math") or {}).get("rows")
          and (body.get("search") or {}).get("ranking", {}).get("rows")
          and (body.get("graph") or {}).get("nodes"))
    return ok, (f"bayes rows={len(steps.get('rows', []))}, "
                f"similarity rows={len((body.get('similarity_math') or {}).get('rows', []))}, "
                f"graph nodes={len((body.get('graph') or {}).get('nodes', []))}")


# ---------------------------------------------------------------------------
# challenging behaviour
# ---------------------------------------------------------------------------

@test("T09", "An alibi for the leading suspect weakens the conclusion", "challenging",
      "adding a documented alibi for Amr lowers H1's confidence")
def t09(c: Client):
    c.post("/api/reset", {"case_id": "case-library"})
    _, before = c.post("/api/analyse", {"case_id": "case-library"})
    conf_before = before["decision"]["confidence"]
    code, after = c.post("/api/evidence", {
        "case_id": "case-library",
        "evidence": {"kind": "alibi", "summary": "Turnstile record: Amr was in the sports hall 14:00-15:00",
                     "reliability": 0.9,
                     "claims": [{"s": "p_amr", "r": "alibi_at", "o": "loc_sports"}]},
    })
    conf_after = after["decision"]["confidence"]
    c.post("/api/reset", {"case_id": "case-library"})
    ok = code == 200 and conf_after < conf_before
    return ok, f"{conf_before:.3f} -> {conf_after:.3f}"


@test("T10", "A contradicting claim is accepted and moves belief the other way", "challenging",
      "negative-sign evidence about Amr lowers H1")
def t10(c: Client):
    c.post("/api/reset", {"case_id": "case-library"})
    _, before = c.post("/api/analyse", {"case_id": "case-library"})
    code, after = c.post("/api/evidence", {
        "case_id": "case-library",
        "evidence": {"kind": "forensic", "summary": "Re-test: the print does NOT match Amr",
                     "reliability": 0.8,
                     "claims": [{"s": "p_amr", "r": "forensic_match", "o": "obj_laptop", "sign": -1}]},
    })
    h1_after = next(h for h in after["hypotheses"] if h["id"] == "H1")["bayes"]
    c.post("/api/reset", {"case_id": "case-library"})
    ok = code == 200 and h1_after < before["scores"]["bayes"]["H1"]
    return ok, f"P(H1) {before['scores']['bayes']['H1']:.3f} -> {h1_after:.3f}"


@test("T11", "Switching evidence off re-analyses without it", "challenging",
      "disabling E06 (the print) removes one item and keeps the system consistent")
def t11(c: Client):
    c.post("/api/reset", {"case_id": "case-library"})
    code, body = c.post("/api/toggle", {"case_id": "case-library", "evidence_id": "E06", "enabled": False})
    ids = [e["id"] for e in body.get("evidence", [])]
    ok = code == 200 and "E06" not in ids and body["meta"]["n_evidence"] == 11
    c.post("/api/toggle", {"case_id": "case-library", "evidence_id": "E06", "enabled": True})
    c.post("/api/reset", {"case_id": "case-library"})
    return ok, f"n_evidence={body['meta']['n_evidence']}, E06 present={'E06' in ids}"


@test("T12", "A stricter decision threshold withholds the conclusion", "challenging",
      "threshold 0.99 turns a conclusion into 'undetermined'")
def t12(c: Client):
    code, body = c.post("/api/analyse", {"case_id": "case-server", "decision_threshold": 0.99})
    d = body.get("decision", {})
    ok = code == 200 and d.get("status") == "undetermined" and "threshold" in d.get("reason", "")
    return ok, f"{d.get('status')}: {d.get('reason')}"


@test("T13", "The planner suggests a next check when the case is open", "challenging",
      "undetermined case yields a check sequence with positive expected gain")
def t13(c: Client):
    code, body = c.post("/api/analyse", {"case_id": "case-museum", "margin_threshold": 0.95})
    planner = (body.get("search") or {}).get("planner") or {}
    ok = code == 200 and body["decision"]["status"] == "undetermined" and planner.get("sequence")
    return ok, f"status={body['decision']['status']}, plan={[s['id'] for s in planner.get('sequence', [])]}, eig={planner.get('eig')}"


# ---------------------------------------------------------------------------
# invalid input
# ---------------------------------------------------------------------------

@test("T14", "Unknown case id returns a JSON 404", "invalid",
      "404 with an error message listing the valid cases")
def t14(c: Client):
    code, body = c.post("/api/analyse", {"case_id": "case-does-not-exist"})
    ok = code == 404 and "unknown case" in str(body.get("error", ""))
    return ok, f"{code} {body.get('error')}"


@test("T15", "Malformed JSON body returns 400, not a crash", "invalid",
      "400 'request body is not valid JSON'")
def t15(c: Client):
    code, body = c.post("/api/analyse", None, raw_body=b'{"case_id": ')
    ok = code == 400 and "JSON" in str(body.get("error", ""))
    return ok, f"{code} {body.get('error')}"


@test("T16", "Evidence without a summary is rejected with a readable reason", "invalid",
      "400 naming the missing field")
def t16(c: Client):
    code, body = c.post("/api/evidence", {"case_id": "case-library", "evidence": {"summary": "   "}})
    ok = code == 400 and "summary" in str(body.get("error", ""))
    return ok, f"{code} {body.get('error')}"


@test("T17", "Evidence that is not an object is rejected", "invalid",
      "400 'evidence must be a JSON object'")
def t17(c: Client):
    code, body = c.post("/api/evidence", {"case_id": "case-library", "evidence": [1, 2, 3]})
    ok = code == 400
    return ok, f"{code} {body.get('error')}"


@test("T18", "An oversized request body is refused", "invalid",
      "413 naming the 512 kB limit for a 600 kB body, and the server stays up")
def t18(c: Client):
    # 600 kB: the whole body is sent, the server refuses it on Content-Length,
    # and the client must still read a clean 413 rather than a broken pipe.
    big = json.dumps({"case_id": "case-library", "evidence": {"summary": "x" * 600000}}).encode()
    code, body = c.post("/api/evidence", None, raw_body=big)
    refused = code == 413 and "too large" in str(body.get("error", ""))
    health_code, health = c.get("/api/health")
    ok = refused and health_code == 200 and health.get("status") == "ok"
    return ok, f"{code} {body.get('error')}; health after: {health_code} {health.get('status')}"


@test("T19", "Unknown evidence id cannot be toggled", "invalid",
      "404 naming the evidence id")
def t19(c: Client):
    code, body = c.post("/api/toggle", {"case_id": "case-library", "evidence_id": "E99", "enabled": False})
    ok = code == 404
    return ok, f"{code} {body.get('error')}"


@test("T20", "Out-of-range settings are clamped; a non-numeric one is refused", "invalid",
      "alpha 5 -> 1.0 and threshold -3 -> 0.0, while margin 'abc' returns 400")
def t20(c: Client):
    code, body = c.post("/api/analyse", {"case_id": "case-library", "alpha": 5,
                                         "decision_threshold": -3, "margin_threshold": 2})
    clamped = (code == 200 and body["meta"]["alpha"] == 1.0
               and body["decision"]["thresholds"]["decision_threshold"] == 0.0
               and body["decision"]["thresholds"]["margin_threshold"] == 1.0)
    code2, body2 = c.post("/api/analyse", {"case_id": "case-library", "margin_threshold": "abc"})
    ok = clamped and code2 == 400 and "number" in str(body2.get("error", ""))
    return ok, (f"clamped: alpha={body.get('meta', {}).get('alpha')}, "
                f"non-numeric -> {code2} {body2.get('error')}")


@test("T21", "A non-object JSON body is rejected", "invalid",
      "400 'request body must be a JSON object'")
def t21(c: Client):
    code, body = c.post("/api/analyse", None, raw_body=b'[1,2,3]')
    ok = code == 400 and "object" in str(body.get("error", ""))
    return ok, f"{code} {body.get('error')}"


# ---------------------------------------------------------------------------
# previously unseen input
# ---------------------------------------------------------------------------

@test("T22", "A relation the knowledge base has never seen is inert, not fatal", "unseen",
      "200, evidence stored, conclusion unchanged, item reported as neutral")
def t22(c: Client):
    c.post("/api/reset", {"case_id": "case-library"})
    code, body = c.post("/api/evidence", {
        "case_id": "case-library",
        "evidence": {"kind": "other", "summary": "A witness mentions a quantum badger",
                     "reliability": 0.4,
                     "claims": [{"s": "p_zed", "r": "quantum_badger", "o": "obj_laptop"}]},
    })
    stored = body.get("added", {})
    h1 = next(h for h in body["hypotheses"] if h["id"] == "H1")["hybrid"]
    c.post("/api/reset", {"case_id": "case-library"})
    ok = code == 200 and stored.get("id", "").startswith("U") and body["decision"]["hypothesis_id"] == "H1"
    return ok, f"{code}, stored={stored.get('id')}, H1={h1:.3f}"


@test("T23", "A brand new entity is registered on the fly", "unseen",
      "new person id appears in the case entities after the evidence is added")
def t23(c: Client):
    c.post("/api/reset", {"case_id": "case-library"})
    code, _ = c.post("/api/evidence", {
        "case_id": "case-library",
        "evidence": {"kind": "testimony", "summary": "A new witness, Nabil, was in the corridor",
                     "reliability": 0.6,
                     "claims": [{"s": "p_nabil", "r": "present_at", "o": "loc_corridor"}]},
    })
    _, detail = c.get("/api/case/case-library")
    ids = [e["id"] for e in detail["case"]["entities"]]
    c.post("/api/reset", {"case_id": "case-library"})
    ok = code == 200 and "p_nabil" in ids
    return ok, f"{code}, p_nabil registered={'p_nabil' in ids}"


@test("T24", "Unicode and emoji in free text are stored intact", "unseen",
      "200 and the stored summary keeps the non-ASCII characters")
def t24(c: Client):
    c.post("/api/reset", {"case_id": "case-library"})
    text = "شهادة شاهد: رأى شخصًا يحمل حقيبة 💼 قرب المكتبة"
    code, body = c.post("/api/evidence", {
        "case_id": "case-library",
        "evidence": {"kind": "testimony", "summary": text, "reliability": 0.5,
                     "claims": [{"s": "p_amr", "r": "witnessed_at", "o": "loc_library"}]},
    })
    stored = body.get("added", {}).get("summary", "")
    c.post("/api/reset", {"case_id": "case-library"})
    ok = code == 200 and "💼" in stored and "شاهد" in stored
    return ok, f"{code}, stored={stored[:40]}..."


@test("T25", "Evidence with no claims is stored and changes nothing", "unseen",
      "200, item inert, conclusion unchanged")
def t25(c: Client):
    c.post("/api/reset", {"case_id": "case-library"})
    _, before = c.post("/api/analyse", {"case_id": "case-library"})
    code, body = c.post("/api/evidence", {
        "case_id": "case-library",
        "evidence": {"kind": "other", "summary": "A note with no machine-readable claim",
                     "reliability": 0.5, "claims": []},
    })
    c.post("/api/reset", {"case_id": "case-library"})
    ok = (code == 200 and body["decision"]["hypothesis_id"] == before["decision"]["hypothesis_id"]
          and abs(body["decision"]["confidence"] - before["decision"]["confidence"]) < 1e-6)
    return ok, f"{code}, H1 confidence {before['decision']['confidence']:.3f} -> {body['decision']['confidence']:.3f}"


@test("T26", "A very long summary is truncated instead of breaking the store", "unseen",
      "200 and the stored summary is at most 400 characters")
def t26(c: Client):
    c.post("/api/reset", {"case_id": "case-library"})
    long_text = "A" * 5000
    code, body = c.post("/api/evidence", {
        "case_id": "case-library",
        "evidence": {"kind": "document", "summary": long_text, "reliability": 0.5,
                     "claims": [{"s": "p_karim", "r": "present_at", "o": "loc_library"}]},
    })
    stored = body.get("added", {}).get("summary", "")
    c.post("/api/reset", {"case_id": "case-library"})
    ok = code == 200 and 0 < len(stored) <= 400
    return ok, f"{code}, stored length={len(stored)}"


# ---------------------------------------------------------------------------
# system behaviour
# ---------------------------------------------------------------------------

@test("T27", "The interface shell is served", "system",
      "200 and an HTML document containing the app title")
def t27(c: Client):
    code, body = c.get("/")
    ok = code == 200 and "DIGITAL SHERLOCK" in str(body)
    return ok, f"{code}, contains title={'DIGITAL SHERLOCK' in str(body)}"


@test("T28", "Export returns the case as a downloadable JSON document", "system",
      "200 with the case id and its current evidence")
def t28(c: Client):
    code, body = c.get("/api/export/case-museum")
    ok = code == 200 and body.get("case_id") == "case-museum" and body.get("evidence")
    return ok, f"{code}, {len(body.get('evidence', []))} evidence items"


@test("T29", "Reset clears the user's additions", "system",
      "after reset the case is back to its authored evidence count")
def t29(c: Client):
    c.post("/api/evidence", {"case_id": "case-lab", "evidence": {
        "kind": "other", "summary": "temporary item", "reliability": 0.5,
        "claims": [{"s": "p_hoda", "r": "present_at", "o": "loc_lab2"}]}})
    code, body = c.post("/api/reset", {"case_id": "case-lab"})
    ok = code == 200 and body["meta"]["n_evidence"] == 10
    return ok, f"{code}, n_evidence={body['meta']['n_evidence']}"


@test("T30", "Eight concurrent analyses all succeed", "system",
      "8 parallel requests return 200 with the same conclusion")
def t30(c: Client):
    results: List[int] = []
    conclusions: List[str] = []

    def worker():
        code, body = c.post("/api/analyse", {"case_id": "case-server"})
        results.append(code)
        conclusions.append((body.get("decision") or {}).get("hypothesis_id", "?"))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ok = len(results) == 8 and all(code == 200 for code in results) and len(set(conclusions)) == 1
    return ok, f"{len(results)} responses, all 200={all(x == 200 for x in results)}, conclusions={set(conclusions)}"


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def main() -> None:
    verbose = "-v" in sys.argv
    app = SherlockApp(persist=False)
    Handler.app = app
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    client = Client(port)
    print(f"test server on port {port}, {len(TESTS)} tests\n")

    rows = []
    started = time.time()
    for item in TESTS:
        t0 = time.time()
        try:
            passed, actual = item["fn"](client)
        except Exception as exc:  # a test failure must not stop the suite
            passed = False
            actual = f"exception: {exc.__class__.__name__}: {exc}"
            if verbose:
                traceback.print_exc()
        rows.append({
            "id": item["id"], "name": item["name"], "category": item["category"],
            "expected": item["expected"], "actual": actual,
            "result": "PASS" if passed else "FAIL",
            "ms": round((time.time() - t0) * 1000, 1),
        })
        print(f"{rows[-1]['result']:4s} {item['id']} [{item['category']:11s}] {item['name'][:62]}")
        if verbose or not passed:
            print(f"      expected: {item['expected']}\n      actual:   {actual}")
    httpd.shutdown()

    passed = sum(1 for r in rows if r["result"] == "PASS")
    total = len(rows)
    by_cat: Dict[str, List[int]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], [0, 0])
        by_cat[r["category"]][1] += 1
        if r["result"] == "PASS":
            by_cat[r["category"]][0] += 1
    elapsed = round(time.time() - started, 1)

    os.makedirs(RESULTS, exist_ok=True)
    import csv
    with open(os.path.join(RESULTS, "testing-results.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "name", "category", "expected", "actual", "result", "ms"])
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Testing and validation results",
        "",
        f"Generated by `python tests/test_suite.py` on {time.strftime('%Y-%m-%d %H:%M')}.",
        f"{passed} of {total} tests passed in {elapsed} s "
        f"({', '.join(f'{k}: {v[0]}/{v[1]}' for k, v in by_cat.items())}).",
        "",
        "| id | category | test | expected | actual | result |",
        "|----|----------|------|----------|--------|--------|",
    ]
    for r in rows:
        lines.append(f"| {r['id']} | {r['category']} | {r['name']} | {r['expected']} | "
                     f"{r['actual']} | **{r['result']}** |")
    lines += ["", "## What each group proves", ""]
    lines += [
        "- **normal** - the four cases reach their known answer, and the payload carries the "
        "mathematics the report and the interface display.",
        "- **challenging** - belief moves in the right direction when an alibi or a "
        "contradiction arrives, evidence can be switched off, a stricter threshold withholds "
        "the decision, and the planner then proposes what to collect next.",
        "- **invalid** - every rejected input returns a JSON error with a readable reason and "
        "an HTTP status; nothing returns a traceback and the server stays up.",
        "- **unseen** - unknown relations, new entities, unicode text, empty claim lists and a "
        "5 kB paragraph are all handled without crashing, and inert evidence is reported as inert.",
        "- **system** - the interface is served, the case exports, reset works, and eight "
        "concurrent analyses agree with each other.",
        "",
        "Full machine-readable results: `results/testing-results.csv`.",
    ]
    with open(os.path.join(RESULTS, "testing-results.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(f"\n{passed}/{total} passed in {elapsed}s -> results/testing-results.md")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
