"""Answer-quality benchmark. Writes eval/answer_results.md.

    python -m eval.run_answer_eval              # everything
    python -m eval.run_answer_eval --limit 8    # quick trial on 8 questions

Retrieval metrics (eval/run_eval.py) say whether the right passage was
found. This script checks what the user actually sees: the written answer.

Part A  Production: full retrieval + the production answer model
        (GROQ_MODEL, default openai/gpt-oss-120b), same prompt and
        settings as the app.
Part B  Does better retrieval give better answers? The original
        retriever (MiniLM dense) vs the new one (hybrid + rerank), with
        the same answer model and prompt, so only retrieval differs.
Part C  Prompt ablation: the answer prompt before this evaluation
        (SYSTEM_PROMPT_V1) vs the current one, on the figure and
        unanswerable questions the change targeted.
Parts B and C reuse Part A's answers for the "new" side.

Metrics
  Answer accuracy   deterministic: every key fact from eval/references.py
                    appears in the answer (regex, no LLM involved).
  Judge correctness LLM judge compares the answer with the reference:
                    correct / partial / incorrect.
  Faithfulness      judge lists claims that no source supports; an
                    answer is faithful if the list is empty.
  Citation precision share of [n] citations whose source supports the
                    sentence it is attached to (judge).
  Gold source cited  the answer cites a passage from the page that holds
                    the answer (deterministic).
  Abstention        unanswerable questions answered with "not found"
                    (by the retrieval guard or by the LLM).
  False refusals    answerable questions answered with "not found".
  Latency           time to first token and total, from the call that
                    succeeded (rate-limit waits excluded).

The judge is a different model family from the answer model
(JUDGE_MODEL, default qwen/qwen3.8-27b) to avoid self-preference.

Groq's free tier has per-minute token and per-day request limits.
Every LLM call is cached in eval/.answer_cache/, so if a daily limit
is hit the script reports what it has and a rerun continues from there.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from eval.references import REFERENCES, REFUSAL  # noqa: E402
from eval.run_eval import BASELINE_MODEL, CONFIGS, ingest, load_questions  # noqa: E402
from generation.answer import (  # noqa: E402
    NOT_FOUND_MESSAGE,
    SYSTEM_PROMPT_V1,
    _format_sources,
    build_messages,
    build_sources,
    normalize_citations,
    strip_reasoning,
)
from generation.llm import GROQ_MODEL, _model_kwargs  # noqa: E402
from retrieval.pipeline import retrieve  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, ".answer_cache")
RESULTS_PATH = os.path.join(HERE, "answer_results.md")
RECORDS_PATH = os.path.join(HERE, "answer_records.jsonl")

ANSWER_MODEL = GROQ_MODEL
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen/qwen3.8-27b")
OLD, NEW = "baseline (MiniLM dense)", "full (hybrid + rerank)"
V1 = "prompt-v1"

JUDGE_PROMPT = """You grade an answer produced by a document question-answering system.
You get the question, a reference answer written by an expert, the numbered sources the system was given, and the system's answer (its citations look like [n]).

Step 1. Split the answer into its factual claims: every specific statement (numbers, names, dates, conditions, categories, examples, descriptions). Skip filler such as "Here is the chart".
For each claim decide:
  supported: true only if at least one source states it or directly implies it. Any detail that is not in the sources (an extra name, number, category or example) makes the claim unsupported, even if it sounds plausible. A statement that the sources do not mention something is supported if the sources indeed do not mention it.
  citations: the [n] numbers attached to the claim, [] if none.
  citation_ok: false if the claim has citations and none of the cited sources supports it; otherwise true.

Step 2. correctness: compare the answer's meaning with the reference.
  correct   = answers what the question asks, with the reference's key information, and contradicts nothing in it. Wording does not matter. The reference may hold more detail than the question asks for; leaving that out is still correct.
  partial   = part of what the question asks is missing or vague, but nothing stated contradicts the reference.
  incorrect = wrong, contradicts the reference, or does not answer the question.

Figure sources contain only the text printed around the figure; the figure itself is shown to the user.

Return only a JSON object:
{"claims": [{"claim": "...", "supported": true, "citations": [1], "citation_ok": true}], "correctness": "correct", "reason": "one short sentence explaining the correctness grade"}"""


FIGURE_DENIAL = (r"(do|does|did)(n.t| not) (provide|include|contain|have|show|present)( a| an| any)?"
                 r"( actual| detailed| visual)? (chart|graph|figure|diagram|plot|image)|no (chart|graph|figure|diagram|plot|image) (is|was) "
                 r"(provided|included|available)|cannot (show|display)")


class DailyLimit(Exception):
    pass


# ---------------------------------------------------------------------------
# Groq calls with rate-limit handling and a disk cache
# ---------------------------------------------------------------------------
_client = None
_cache_lock = threading.Lock()


def _groq():
    global _client
    if _client is None:
        from groq import Groq

        _client = Groq(max_retries=0, timeout=120.0)
    return _client


def _cache_path(kind: str, *parts: str) -> str:
    key = hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:20]
    return os.path.join(CACHE_DIR, kind, key + ".json")


def _cached(kind: str, parts: tuple[str, ...], fn):
    path = _cache_path(kind, *parts)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    value = fn()
    with _cache_lock:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False)
    return value


def _call(model: str, messages: list[dict], *, stream: bool, max_tokens: int,
          temperature: float, json_mode: bool = False) -> dict:
    """One chat call. Waits out per-minute limits; raises DailyLimit on
    per-day limits. Returns text plus timings of the successful attempt."""
    import groq

    failures = 0
    while True:
        t0 = time.perf_counter()
        try:
            kwargs = dict(model=model, messages=messages, max_tokens=max_tokens,
                          temperature=temperature, **_model_kwargs(model))
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if not stream:
                out = _groq().chat.completions.create(**kwargs)
                text = out.choices[0].message.content or ""
                return {"text": text, "ttft_ms": None, "total_ms": (time.perf_counter() - t0) * 1000}
            ttft, parts = None, []
            for chunk in _groq().chat.completions.create(stream=True, **kwargs):
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    parts.append(delta)
            text = "".join(normalize_citations(strip_reasoning(iter(parts)))).strip()
            return {"text": text, "ttft_ms": ttft, "total_ms": (time.perf_counter() - t0) * 1000}
        except groq.RateLimitError as e:
            msg = str(e)
            if "per day" in msg or "(RPD)" in msg or "(TPD)" in msg:
                raise DailyLimit(f"`{model}` reached its daily request limit") from e
            wait = 10.0
            try:
                wait = float(e.response.headers.get("retry-after", wait))
            except Exception:
                m = re.search(r"try again in ([\d.]+)s", msg)
                wait = float(m.group(1)) if m else wait
            time.sleep(min(max(wait, 1.0), 90.0) + 0.5)
        except (groq.APIConnectionError, groq.InternalServerError, groq.APITimeoutError):
            failures += 1
            if failures > 4:
                raise
            time.sleep(5 * failures)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[‐‑‒–—−]", "-", text)
    text = re.sub(r"[    ]", " ", text)
    text = re.sub(r"\[\d{1,2}\]", " ", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"\s+", " ", text)


def facts_ok(answer: str, facts: list[str]) -> bool:
    norm = normalise(answer)
    return all(re.search(f, norm) for f in facts)


def is_refusal(answer: str) -> bool:
    return answer.strip() == NOT_FOUND_MESSAGE or bool(re.search(REFUSAL, normalise(answer)))


def cited_ids(answer: str) -> list[int]:
    return [int(n) for n in re.findall(r"\[(\d{1,2})\]", answer)]


def is_gold(src: dict, q: dict) -> bool:
    return q["doc"] is not None and src.get("doc_name") == q["doc"] and src.get("page_number") in q["page"]


def parse_judge(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    c = str(out.get("correctness", "")).lower().strip()
    if c not in {"correct", "partial", "incorrect"}:
        return None
    claims = [x for x in out.get("claims") or [] if isinstance(x, dict)]

    def true(v) -> bool:
        return v is True or str(v).lower() == "true"

    cited = [x for x in claims if x.get("citations")]
    return {
        "correctness": c,
        "reason": str(out.get("reason", "")),
        "claims": claims,
        "unsupported_claims": [str(x.get("claim", "")) for x in claims if not true(x.get("supported"))],
        "cited_claims": len(cited),
        "wrong_cited": sum(not true(x.get("citation_ok", True)) for x in cited),
    }


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------
def retrieve_all(questions: list[dict], docs: dict, cfg_name: str) -> dict[str, dict]:
    cfg = CONFIGS[cfg_name]
    names = list(docs)
    for _ in range(2):  # load models before timing anything
        retrieve("warm-up query about leave and error codes", docs, names, cfg)
    out = {}
    for q in questions:
        res = retrieve(q["question"], docs, names, cfg)
        sources = [] if res.guarded else build_sources(res.context, res.figures)
        out[q["question"]] = {"sources": sources, "guarded": res.guarded,
                              "retrieval_ms": res.timings.get("retrieval_ms")}
    return out


def answer(q: dict, ret: dict, model: str, cfg_name: str) -> dict:
    if not ret["sources"]:
        return {"text": NOT_FOUND_MESSAGE, "ttft_ms": None, "total_ms": None, "guard": True}
    messages = build_messages(q["question"], ret["sources"], [])
    if cfg_name == V1:
        messages[0] = {"role": "system", "content": SYSTEM_PROMPT_V1}
    fingerprint = hashlib.sha1((messages[0]["content"] + messages[-1]["content"]).encode()).hexdigest()
    result = _cached("answers", (model, cfg_name, q["question"], fingerprint),
                     lambda: _call(model, messages, stream=True, max_tokens=1024, temperature=0.2))
    return {**result, "guard": False}


def judge(q: dict, ref: str, sources: list[dict], text: str) -> dict | None:
    user = (f"Question: {q['question']}\n\nReference answer: {ref}\n\n"
            f"Sources:\n\n{_format_sources(sources)}\n\nSystem answer:\n{text}")
    messages = [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}]
    raw = _cached("judge", (JUDGE_MODEL, q["question"], hashlib.sha1((JUDGE_PROMPT + user).encode()).hexdigest()),
                  lambda: _call(JUDGE_MODEL, messages, stream=False, max_tokens=1500,
                                temperature=0.0, json_mode=True))
    return parse_judge(raw["text"])


def run_answers(jobs: list[tuple], results: dict, errors: list) -> None:
    """jobs: (key, question, retrieval, model, cfg_name). Stops on a daily limit."""
    for key, q, ret, model, cfg_name in jobs:
        try:
            results[key] = answer(q, ret, model, cfg_name)
        except DailyLimit as e:
            errors.append(str(e))
            return
        except Exception as e:  # keep going; report at the end
            errors.append(f"{model} {q['question'][:40]}: {e}")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%" if d else "-"


def p(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))] if s else float("nan")


def score(records: list[dict]) -> dict:
    ans = [r for r in records if r["tag"] != "unanswerable"]
    una = [r for r in records if r["tag"] == "unanswerable"]
    judged = [r for r in ans if r.get("judge")]
    cites = sum(r["judge"]["cited_claims"] for r in judged)
    wrong = sum(r["judge"]["wrong_cited"] for r in judged)
    return {
        "n": len(ans), "n_una": len(una),
        "correct": sum(r["facts_ok"] for r in ans),
        "false_refusal": sum(r["refused"] and not r["facts_ok"] for r in ans),
        "has_citation": sum(bool(r["cited"]) for r in ans if not r["refused"]),
        "n_answered": sum(not r["refused"] for r in ans),
        "gold_cited": sum(r["gold_cited"] for r in ans),
        "invalid_cites": sum(r["invalid_cites"] for r in ans),
        "una_refused": sum(r["refused"] for r in una),
        "una_guard": sum(r["guard"] for r in una),
        "judged": len(judged),
        "j_correct": sum(r["judge"]["correctness"] == "correct" for r in judged),
        "j_partial": sum(r["judge"]["correctness"] == "partial" for r in judged),
        "j_incorrect": sum(r["judge"]["correctness"] == "incorrect" for r in judged),
        "faithful": sum(not r["judge"]["unsupported_claims"] for r in judged),
        "cites": cites, "wrong_cites": wrong,
        "agree": sum((r["judge"]["correctness"] == "correct") == r["facts_ok"] for r in judged),
    }


def build_record(q: dict, ret: dict, ans: dict) -> dict:
    text = ans["text"]
    ids = cited_ids(text)
    by_id = {s["source_id"]: s for s in ret["sources"]}
    ref = REFERENCES.get(q["question"])
    return {
        "question": q["question"], "tag": q["tag"], "answer": text, "guard": ans["guard"],
        "refused": ans["guard"] or is_refusal(text),
        "facts_ok": bool(ref) and facts_ok(text, ref[1]),
        "cited": ids,
        "invalid_cites": sum(i not in by_id for i in set(ids)),
        "gold_cited": any(i in by_id and is_gold(by_id[i], q) for i in ids),
        "gold_in_sources": any(is_gold(s, q) for s in ret["sources"]),
        "retrieval_ms": ret["retrieval_ms"], "ttft_ms": ans["ttft_ms"], "total_ms": ans["total_ms"],
    }


def write_report(a_records, b_records, c_records, a_model, errors, limit) -> str:
    L = ["# Answer-quality benchmark", ""]
    L.append(f"Generated by `python -m eval.run_answer_eval`. Same 4 PDFs and questions as `eval/results.md`; "
             f"all 4 documents selected for every question. Judge: `{JUDGE_MODEL}`.")
    if limit:
        L.append(f"\n**Trial run on the first {limit} questions only.**")
    if errors:
        L.append("\n**Incomplete run:** " + "; ".join(sorted(set(errors))[:3]) + ". Rerun to continue from the cache.")
    L.append("")

    if a_records:
        s = score(a_records)
        L += [f"## A. Production: full retrieval + `{a_model}`", "",
              "| Metric | Value |", "|---|---|",
              f"| Answer accuracy (all key facts present, deterministic) | **{pct(s['correct'], s['n'])}** ({s['correct']}/{s['n']}) |",
              f"| Judge: correct / partial / incorrect | {pct(s['j_correct'], s['judged'])} / {pct(s['j_partial'], s['judged'])} / {pct(s['j_incorrect'], s['judged'])} |",
              f"| Faithfulness (no claim unsupported by the sources) | **{pct(s['faithful'], s['judged'])}** |",
              f"| Citation precision (cited claims whose source supports them) | **{pct(s['cites'] - s['wrong_cites'], s['cites'])}** ({s['cites'] - s['wrong_cites']}/{s['cites']}) |",
              f"| Answers with at least one citation | {pct(s['has_citation'], s['n_answered'])} |",
              f"| Answer cites the page that holds the answer | {pct(s['gold_cited'], s['n'])} |",
              f"| Citations to non-existent sources | {s['invalid_cites']} |",
              f"| False refusals (answerable, but said \"not found\") | {pct(s['false_refusal'], s['n'])} |",
              f"| Unanswerable questions declined | {pct(s['una_refused'], s['n_una'])} ({s['una_guard']} by the retrieval guard, {s['una_refused'] - s['una_guard']} by the LLM) |",
              f"| Judge agrees with the deterministic check | {pct(s['agree'], s['judged'])} |",
              ""]
        L += ["### By question type", "", "| Type | Questions | Answer accuracy | Judge: correct | Faithful |", "|---|---|---|---|---|"]
        for tag in ("keyword", "paraphrase", "figure"):
            sub = score([r for r in a_records if r["tag"] == tag])
            if sub["n"]:
                L.append(f"| {tag} | {sub['n']} | {pct(sub['correct'], sub['n'])} | "
                         f"{pct(sub['j_correct'], sub['judged'])} | {pct(sub['faithful'], sub['judged'])} |")
        llm = [r for r in a_records if not r["guard"] and r["ttft_ms"] is not None]
        if llm:
            ttft = [r["ttft_ms"] for r in llm]
            tot = [r["total_ms"] + (r["retrieval_ms"] or 0) for r in llm]
            ret = [r["retrieval_ms"] for r in a_records if r["retrieval_ms"] is not None]
            L += ["", "### Latency (per question, Groq free tier, laptop CPU)", "",
                  "| | p50 | p95 |", "|---|---|---|",
                  f"| Retrieval | {p(ret, .5):.0f} ms | {p(ret, .95):.0f} ms |",
                  f"| LLM time to first token | {p(ttft, .5):.0f} ms | {p(ttft, .95):.0f} ms |",
                  f"| Full answer (retrieval + generation) | {p(tot, .5) / 1000:.2f} s | {p(tot, .95) / 1000:.2f} s |"]
            if any(r["ttft_ms"] for r in llm):
                L.append("\nLatency comes from calls that went through on the first attempt "
                         "or after a rate-limit wait (the wait itself is excluded). Cached answers keep "
                         "the timing of their original call.")
        L.append("")

    if b_records:
        L += [f"## B. Old vs new retrieval, same answer model (`{a_model}`)", "",
              "Only retrieval differs (same model, same prompt), so the gap is what better retrieval is worth "
              "in the final answers.", "",
              "| Retrieval | Answer accuracy | Keyword | Paraphrase | Figure | Cites the right page | False refusals | Unanswerable declined |",
              "|---|---|---|---|---|---|---|---|"]
        new_by_q = {r["question"]: r for r in a_records}
        old_by_q = {r["question"]: r for r in b_records}
        shared = [q for q in old_by_q if q in new_by_q]
        for label, recs in (("Original (MiniLM dense)", [old_by_q[q] for q in shared]),
                            ("New (hybrid + rerank)", [new_by_q[q] for q in shared])):
            s = score(recs)
            by = {t: score([r for r in recs if r["tag"] == t]) for t in ("keyword", "paraphrase", "figure")}
            L.append(f"| {label} | **{pct(s['correct'], s['n'])}** | "
                     + " | ".join(pct(by[t]['correct'], by[t]['n']) for t in by)
                     + f" | {pct(s['gold_cited'], s['n'])} | {pct(s['false_refusal'], s['n'])} | {pct(s['una_refused'], s['n_una'])} |")
        both = [q for q in shared if new_by_q[q]["tag"] != "unanswerable"]
        fixed = [q for q in both if new_by_q[q]["facts_ok"] and not old_by_q[q]["facts_ok"]]
        broke = [q for q in both if old_by_q[q]["facts_ok"] and not new_by_q[q]["facts_ok"]]
        L += ["", f"Per question: the new retrieval fixed **{len(fixed)}** answers the original got wrong, "
                  f"and broke **{len(broke)}** that it got right ({len(shared)} questions compared)."]
        if fixed:
            L.append("\nFixed: " + "; ".join(f"\"{q}\"" for q in fixed[:8]) + ("; ..." if len(fixed) > 8 else ""))
        if broke:
            L.append("\nBroke: " + "; ".join(f"\"{q}\"" for q in broke))
        L.append("")

    if c_records:
        by_q = {r["question"]: r for r in a_records}
        L += [f"## C. Answer prompt before vs after this evaluation (`{a_model}`, new retrieval)", "",
              "The first trial run showed the original prompt denying that charts it was given existed, "
              "writing broken markdown images, and inferring \"not supported\" when the documents were silent. "
              "The prompt now says figures are shown to the user and that silence means \"not mentioned\". "
              "Compared on the figure and unanswerable questions it targets.", "",
              "| Prompt | Figure answer accuracy | Figure answers that deny the figure | Broken markdown images | Unanswerable declined |",
              "|---|---|---|---|---|"]
        for label, recs in (("Before", c_records), ("After", [by_q[r["question"]] for r in c_records if r["question"] in by_q])):
            fig = [r for r in recs if r["tag"] == "figure"]
            una = [r for r in recs if r["tag"] == "unanswerable"]
            deny = sum(bool(re.search(FIGURE_DENIAL, normalise(r["answer"]))) for r in fig)
            imgs = sum("![" in r["answer"] for r in recs)
            L.append(f"| {label} | {pct(sum(r['facts_ok'] for r in fig), len(fig))} | {pct(deny, len(fig))} | "
                     f"{imgs} | **{pct(sum(r['refused'] for r in una), len(una))}** |")
        L.append("")

    L += ["## Method", "",
          "- **Answer accuracy** is deterministic: each question has key facts (regexes in `eval/references.py`, "
          "e.g. `18 weeks`, `march 31`) and an answer counts only if all are present. No LLM is involved.",
          f"- **Judge** (`{JUDGE_MODEL}`, a different model family from the answer model) gets the question, "
          "a reference answer, the same numbered sources, and the answer. It splits the answer into claims, "
          "checks each claim and its citation against the sources (faithfulness, citation precision), "
          "and grades correctness against the reference with a one-line reason.",
          "- **Abstention** counts the retrieval guard's \"not found\" and LLM answers that say the documents do not "
          "contain the information.",
          "- After the first full run, every failure was read by hand. Two deterministic patterns were too strict "
          "and were widened: \"nearly 50 %\" now counts as \"nearly half\", and \"the sources do not report\" "
          "counts as declining. No answer was changed.",
          "- Groq's free tier allows about 100 requests a day per model, so a full run can span two days; every call "
          "is cached in `eval/.answer_cache/` and a rerun continues where the last one stopped.",
          ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (spread across types)")
    ap.add_argument("--skip-b", action="store_true", help="skip the old-vs-new comparison")
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    questions = load_questions()
    missing = [q["question"] for q in questions if q["tag"] != "unanswerable" and q["question"] not in REFERENCES]
    assert not missing, f"no reference for: {missing}"
    if args.limit:
        by_tag: dict[str, list] = {}
        for q in questions:
            by_tag.setdefault(q["tag"], []).append(q)
        picked, i = [], 0
        while len(picked) < args.limit and any(i < len(v) for v in by_tag.values()):
            for v in by_tag.values():
                if i < len(v) and len(picked) < args.limit:
                    picked.append(v[i])
            i += 1
        questions = picked

    print("Ingesting benchmark (new pipeline)...", flush=True)
    new_docs, _ = ingest()
    ret_new = retrieve_all(questions, new_docs, NEW)
    ret_old = {}
    if not args.skip_b:
        print("Ingesting benchmark (original MiniLM retriever)...", flush=True)
        old_docs, _ = ingest(BASELINE_MODEL, with_images=False)
        ret_old = retrieve_all(questions, old_docs, OLD)

    errors: list[str] = []
    a_ans: dict = {}
    run_answers([(q["question"], q, ret_new[q["question"]], ANSWER_MODEL, NEW) for q in questions], a_ans, errors)
    a_records = [build_record(q, ret_new[q["question"]], a_ans[q["question"]]) for q in questions if q["question"] in a_ans]

    # C (small, most informative) before B; both use the production model.
    c_ans: dict = {}
    b_ans: dict = {}
    jobs_c = [(q["question"], q, ret_new[q["question"]], ANSWER_MODEL, V1)
              for q in questions if q["tag"] in ("figure", "unanswerable")]
    jobs_b = [] if args.skip_b else [(q["question"], q, ret_old[q["question"]], ANSWER_MODEL, OLD) for q in questions]

    def comparisons() -> None:
        run_answers(jobs_c, c_ans, errors)
        if not any("daily" in e and ANSWER_MODEL in e for e in errors):
            run_answers(jobs_b, b_ans, errors)

    def judging() -> None:
        todo = [r for r in a_records if r["tag"] != "unanswerable" and not r["guard"]]
        print(f"Judging {len(todo)} answers with {JUDGE_MODEL}...", flush=True)
        qmap = {q["question"]: q for q in questions}
        for r in todo:
            try:
                r["judge"] = judge(qmap[r["question"]], REFERENCES[r["question"]][0],
                                   ret_new[r["question"]]["sources"], r["answer"])
            except DailyLimit as e:
                errors.append(str(e))
                return

    print(f"Answering with {ANSWER_MODEL}: {len(jobs_c)} prompt-ablation, {len(jobs_b)} old-retrieval...", flush=True)
    threads = [threading.Thread(target=comparisons)]
    if not args.skip_judge:
        threads.append(threading.Thread(target=judging))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    qmap = {q["question"]: q for q in questions}
    c_records = [build_record(qmap[k], ret_new[k], v) for k, v in c_ans.items()]
    b_records = [build_record(qmap[k], ret_old[k], v) for k, v in b_ans.items()]

    with open(RECORDS_PATH, "w", encoding="utf-8") as f:
        for r in a_records:
            f.write(json.dumps({"part": "A", **r}, ensure_ascii=False) + "\n")
        for part, recs in (("B", b_records), ("C", c_records)):
            for r in recs:
                f.write(json.dumps({"part": part, **r}, ensure_ascii=False) + "\n")
    report = write_report(a_records, b_records, c_records, ANSWER_MODEL, errors, args.limit)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"\nWrote {RESULTS_PATH} and {RECORDS_PATH}")


if __name__ == "__main__":
    main()
