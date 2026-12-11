"""Evaluate the local code-search API using only the Python standard library."""

import argparse
from http.client import HTTPException
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen


GOLD = Path(__file__).with_name("gold_django_5_2.json")
MODES = ("lexical", "hybrid")
SUBSETS = ("semantic_ru", "exact_en")
LIMIT = 5


class APIError(Exception):
    pass


def request(base_url, path, timeout, *, method="GET", expected_status=200):
    req = Request(base_url + path, method=method, headers={"Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            if response.status != expected_status:
                raise APIError(f"{method} {path}: expected HTTP {expected_status}, got {response.status}")
            body = response.read()
    except HTTPError as error:
        message = f"{method} {path}: HTTP {error.code} {error.reason}"
        try:
            with error:
                detail = error.read(512).decode("utf-8", errors="replace").strip()
        except (OSError, HTTPException):
            detail = ""
        raise APIError(f"{message}: {detail}" if detail else message) from error
    except (URLError, OSError, HTTPException) as error:
        raise APIError(f"{method} {path}: {error}") from error

    if method == "POST":
        return None
    try:
        data = json.loads(body)
    except (ValueError, UnicodeError) as error:
        raise APIError(f"{method} {path}: invalid JSON: {error}") from error
    if not isinstance(data, dict):
        raise APIError(f"{method} {path}: expected a JSON object")
    return data


def search(base_url, question, mode, repeat, timeout):
    row = {"id": question["id"], "subset": question["subset"], "mode": mode, "repeat": repeat}
    params = urlencode({"q": question["query"], "mode": mode, "limit": LIMIT})
    start = perf_counter()
    try:
        data = request(base_url, "/api/search?" + params, timeout)
        latency_ms = (perf_counter() - start) * 1000
        if data.get("mode") != mode:
            raise APIError(f"GET /api/search: requested {mode}, got {data.get('mode')!r}")
        results = data.get("results")
        if not isinstance(results, list):
            raise APIError("GET /api/search: expected a results array")
        locations = []
        for result in results[:LIMIT]:
            if not isinstance(result, dict) or not isinstance(result.get("path"), str):
                raise APIError("GET /api/search: each result must contain a string path")
            symbol = result.get("qualified_name") or result.get("name")
            if symbol is not None and not isinstance(symbol, str):
                raise APIError("GET /api/search: invalid result symbol")
            path = result["path"].replace("\\", "/").removeprefix("./")
            locations.append({"path": path, "symbol": symbol, "start_line": result.get("start_line")})
    except APIError as error:
        return {**row, "latency_ms": (perf_counter() - start) * 1000, "error": str(error)}

    rank = next((
        rank for rank, location in enumerate(locations, 1)
        if any(matches(location, target) for target in question["expected"])
    ), None)
    file_rank = next((
        rank for rank, location in enumerate(locations, 1)
        if any(matches_path(location, target) for target in question["expected"])
    ), None)
    return {**row, "latency_ms": latency_ms, "hit_rank": rank, "file_rank": file_rank, "results": locations}


def matches_path(location, target):
    prefix = target["path_prefix"]
    return location["path"].startswith(prefix) if prefix.endswith("/") else location["path"] == prefix


def matches(location, target):
    return matches_path(location, target) and location["symbol"] == target["symbol"]


def search_summary(rows):
    latencies = sorted(row["latency_ms"] for row in rows if "error" not in row)
    hits = sum(row.get("hit_rank") is not None for row in rows)
    return {
        "attempts": len(rows),
        "errors": len(rows) - len(latencies),
        "hits": hits,
        "hit_at_5": hits / len(rows),
        "file_hit_at_5": sum(row.get("file_rank") is not None for row in rows) / len(rows),
        "p50_ms": median(latencies) if latencies else None,
        "p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
    }


def measure_search(args):
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    subsets = [subset for subset in SUBSETS if not args.subset or subset in args.subset]
    questions = [question for question in gold.pop("questions") if question["subset"] in subsets]
    rows = []
    for repeat in range(1, args.repeats + 1):
        for position, question in enumerate(questions):
            modes = MODES if (position + repeat) % 2 else MODES[::-1]
            for mode in modes:
                rows.append(search(args.base_url, question, mode, repeat, args.timeout))
    summary = {
        subset: {
            mode: search_summary([
                row for row in rows if row["mode"] == mode and (subset == "all" or row["subset"] == subset)
            ])
            for mode in MODES
        }
        for subset in ["all", *subsets]
    }
    return {
        "command": "search", "base_url": args.base_url, "limit": LIMIT, "repeats": args.repeats,
        "timeout_s": args.timeout, "gold": gold, "subsets": subsets, "questions": questions,
        "summary": summary, "requests": rows,
    }


def read_status(base_url, timeout):
    status = request(base_url, "/api/status", timeout)
    if status.get("state") not in ("idle", "indexing", "ready", "error"):
        raise APIError(f"GET /api/status: unknown state {status.get('state')!r}")
    return status


def measure_index(args):
    report = {
        "command": "index", "base_url": args.base_url, "timeout_s": args.timeout,
        "deadline_s": args.deadline, "poll_interval_s": args.poll_interval, "polls": [],
    }
    start = None
    try:
        before = read_status(args.base_url, args.timeout)
        report["initial_status"] = before
        if before["state"] == "indexing":
            raise APIError("The server is already indexing; cannot time a new run")

        start = perf_counter()
        deadline = start + args.deadline
        request(args.base_url, "/api/index", min(args.timeout, args.deadline), method="POST", expected_status=202)
        report["accepted_ms"] = (perf_counter() - start) * 1000
        while True:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise APIError(f"Timed out waiting for index status after {args.deadline:g} s")
            status = read_status(args.base_url, min(args.timeout, remaining))
            observed = perf_counter()
            report["polls"].append({"elapsed_ms": (observed - start) * 1000, "status": status})
            if observed > deadline:
                raise APIError(f"Timed out waiting for index status after {args.deadline:g} s")
            if status["state"] == "ready":
                report["ready_ms"] = (observed - start) * 1000
                break
            if status["state"] == "error":
                raise APIError(f"Indexing failed: {status.get('error') or 'no details'}")
            sleep(min(args.poll_interval, deadline - observed))
    except APIError as error:
        report["error"] = str(error)
    if start is not None:
        report["elapsed_ms"] = report.get("ready_ms", (perf_counter() - start) * 1000)
    return report


def positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite number greater than zero")
    return value


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected an integer greater than zero")
    return value


def base_url(text):
    parts = urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.query or parts.fragment:
        raise argparse.ArgumentTypeError("expected an HTTP(S) URL without a query or fragment")
    if parts.port == 0:
        raise argparse.ArgumentTypeError("expected a nonzero port")
    return text.rstrip("/")


def milliseconds(value):
    return "--" if value is None else f"{value:.1f}"


def print_report(report):
    if report["command"] == "index":
        if "accepted_ms" in report:
            print(f"POST accepted: {report['accepted_ms']:.1f} ms (HTTP 202)")
        if report["polls"]:
            print(f"Last status: {report['polls'][-1]['status']['state']} ({len(report['polls'])} polls)")
        if "ready_ms" in report:
            print(f"Index ready: {report['ready_ms']:.1f} ms")
        if "error" in report:
            print(report["error"], file=sys.stderr)
        return "error" in report

    print(f"{'subset':<13} {'mode':<8} {'Hit@5':>8} {'File@5':>8} {'hits/total':>10} {'errors':>6} {'p50 ms':>9} {'p95 ms':>9}")
    for subset, modes in report["summary"].items():
        for mode, stats in modes.items():
            counts = f"{stats['hits']}/{stats['attempts']}"
            print(f"{subset:<13} {mode:<8} {stats['hit_at_5']:>8.1%} {stats['file_hit_at_5']:>8.1%} {counts:>10} {stats['errors']:>6} "
                  f"{milliseconds(stats['p50_ms']):>9} {milliseconds(stats['p95_ms']):>9}")
    failures = [row for row in report["requests"] if "error" in row]
    for row in failures:
        print(f"{row['id']} ({row['mode']}, repeat {row['repeat']}): {row['error']}", file=sys.stderr)
    return bool(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    search_parser = commands.add_parser("search", help="Compare lexical and hybrid on a ready index")
    index_parser = commands.add_parser("index", help="Start indexing and measure time to ready")
    for command in (search_parser, index_parser):
        command.add_argument("--base-url", default="http://127.0.0.1:8000", type=base_url)
        command.add_argument("--timeout", default=30.0, type=positive_float, help="HTTP timeout in seconds (default: 30)")
        command.add_argument("--json-report", type=Path, help="Write the full UTF-8 JSON report to this path")
    search_parser.add_argument("--subset", action="append", choices=SUBSETS, help="Repeat to select both; defaults to both")
    search_parser.add_argument("--repeats", type=positive_int, default=1, help="Requests per query and mode (default: 1)")
    index_parser.add_argument("--deadline", type=positive_float, default=900.0, help="Seconds from POST to ready (default: 900)")
    index_parser.add_argument("--poll-interval", type=positive_float, default=1.0, help="Seconds between status polls (default: 1)")
    args = parser.parse_args()
    try:
        report = measure_search(args) if args.command == "search" else measure_index(args)
        failed = print_report(report)
        if args.json_report:
            args.json_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted\n")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
