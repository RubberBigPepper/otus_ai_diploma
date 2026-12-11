"""Print metric changes between two local eval reports."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    before, after = (json.loads(path.read_text(encoding="utf-8")) for path in (args.before, args.after))
    for key in ("questions", "question_set_sha256", "model"):
        if before.get(key) != after.get(key):
            parser.error(f"Reports have different {key}")
    if before["summary"]["errors"] or after["summary"]["errors"]:
        parser.error("At least one run had errors; fix them before comparing")
    for name, direction in (("fact_recall_at_5", 1), ("correct_answers", 1),
                            ("mean_ms", -1), ("mean_tokens", -1)):
        old, new = (report["summary"][name] for report in (before, after))
        if old is None or new is None:
            print(f"{name}: unavailable ({old} -> {new})")
            continue
        difference = new - old
        outcome = "unchanged" if difference == 0 else "better" if difference * direction > 0 else "worse"
        print(f"{name}: {old:.3f} -> {new:.3f} ({difference:+.3f}; {outcome})")


if __name__ == "__main__":
    main()
