"""Evaluate the prototype or the standalone local grep baseline (Python 3.10+)."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import mean
from time import perf_counter
from urllib.error import URLError
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
VARIANTS = ("simple", "bm25", "bm25-or", "vector", "hybrid")
GREP_PROMPT = "Ответь кратко на языке вопроса, используя только данные из файлов. Если данных нет, так и скажи."


def post(url, body, timeout):
    request = Request(url, data=json.dumps(body, ensure_ascii=False).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def model_name(args):
    if args.baseline:
        return os.environ.get("LLM_MODEL", "qwen3:8b")
    with urlopen(args.url.rstrip("/") + "/api/settings", timeout=args.timeout) as response:
        return json.load(response)["model"]


def grep_baseline(question, docs, timeout):
    # Standalone reference: grep the question's topic, then read adjacent lines.
    topic = re.findall(r"\w{3,}", question.split(":", 1)[0])
    pattern = re.compile("|".join(map(re.escape, topic)), re.IGNORECASE) if topic else None
    found = []
    for path in sorted(docs.rglob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if pattern is not None and pattern.search(line):
                found.append({"file": path.relative_to(docs).as_posix(),
                              "text": "\n".join(lines[max(0, i - 1):i + 4]), "score": 1})
                if len(found) >= 5:
                    break
        if len(found) >= 5:
            break
    base_url = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
    data = post(base_url + "/chat/completions", {
        "model": os.environ.get("LLM_MODEL", "qwen3:8b"), "max_tokens": 512,
        "reasoning_effort": "none",
        "messages": [{"role": "system", "content": GREP_PROMPT},
                     {"role": "user", "content": json.dumps({"question": question, "sources": found}, ensure_ascii=False)}],
    }, timeout)
    return {"found": found, "context_sources": found, "usage": data.get("usage", {}),
            "answer": data["choices"][0]["message"]["content"]}


def contains(fact, items):
    return any(item.get("file", item.get("path", "").removeprefix("docs/")) == fact["file"]
               and re.search(fact["pattern"], item.get("text", item.get("snippet", "")), re.IGNORECASE)
               for item in items)


def measure(case, args):
    started = perf_counter()
    question = case["question"]
    try:
        if args.baseline:
            result = grep_baseline(question, args.docs, args.timeout)
        else:
            result = post(args.url.rstrip("/") + "/api/ask", {
                "question": question, "variant": args.variant or (args.name if args.name in VARIANTS else "hybrid"),
            }, args.timeout)
    except (URLError, OSError, ValueError, KeyError, IndexError) as error:
        return {"id": case["id"], "question": question, "error": str(error),
                "elapsed_ms": round((perf_counter() - started) * 1000, 2)}
    elapsed = round((perf_counter() - started) * 1000, 2)
    found = result["found"]
    answer = result["answer"] or ""
    facts = []
    for fact in case["facts"]:
        facts.append({**fact, "top5": contains(fact, found[:5]), "retrieved": contains(fact, found),
                      "packed": contains(fact, result.get("context_sources", [])),
                      "answered": bool(re.search(fact["pattern"], answer, re.IGNORECASE))})
    return {"id": case["id"], "question": question, "elapsed_ms": elapsed, "usage": result.get("usage", {}),
            "recall_at_5": mean(fact["top5"] for fact in facts), "correct": all(fact["answered"] for fact in facts),
            "facts": facts, "answer": answer, "top5": found[:5]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--name", default="hybrid")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--docs", type=Path, default=HERE / "docs")
    parser.add_argument("--questions", type=Path, default=HERE / "questions.json")
    parser.add_argument("--output", type=Path, default=HERE.parent / "eval_results")
    parser.add_argument("--timeout", type=float, default=260)
    args = parser.parse_args()
    name = "grep-local" if args.baseline else args.name
    if re.fullmatch(r"[\w-]+", name) is None:
        parser.error("--name must contain only letters, digits, underscores or hyphens")
    question_bytes = args.questions.read_bytes()
    cases = json.loads(question_bytes)
    if not cases or any(not case["facts"] for case in cases):
        parser.error("The question set must contain at least one expected fact per question")
    model = model_name(args)
    rows = [measure(case, args) for case in cases]
    all_facts = [fact for row in rows for fact in row.get("facts", [])]
    fact_count = sum(len(case["facts"]) for case in cases)
    totals = [row["usage"]["total_tokens"] for row in rows if "total_tokens" in row.get("usage", {})]
    summary = {"fact_recall_at_5": sum(fact["top5"] for fact in all_facts) / fact_count,
               "correct_answers": sum(row.get("correct", False) for row in rows) / len(rows),
               "mean_ms": round(mean(row["elapsed_ms"] for row in rows), 2),
               "mean_tokens": round(mean(totals), 2) if totals else None,
               "questions_with_usage": len(totals), "errors": sum("error" in row for row in rows)}
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"name": name, "questions": args.questions.name, "question_set_sha256": hashlib.sha256(question_bytes).hexdigest(),
              "model": model, "summary": summary, "rows": rows}
    (args.output / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
