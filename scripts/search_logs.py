"""Search the app's JSON logs (the same jobs as jq in the exercise, with no extra tool).

Pipe the logs in (local stack, or the live app on Azure):
    docker compose logs app --no-log-prefix | python scripts/search_logs.py --level error
    docker compose logs app --no-log-prefix | python scripts/search_logs.py --request-id replay-1a2b3c4d
    docker compose logs app --no-log-prefix | python scripts/search_logs.py --event prediction_made \
        --count-by model_version
    az containerapp logs show -n tajweed-app -g tajweed-rg --tail 300 \
        | python scripts/search_logs.py --level warning

Lines that are not JSON (Uvicorn's own start-up lines) are skipped; a line with a prefix
(timestamps added by a platform) is read from its first "{".
"""

import argparse
import json
import sys
from collections import Counter

LEVELS = ["debug", "info", "warning", "error", "critical"]


def parse(line: str) -> dict | None:
    start = line.find("{")
    if start < 0:
        return None
    try:
        entry = json.loads(line[start:])
    except ValueError:
        return None
    if isinstance(entry, dict) and "Log" in entry and isinstance(entry["Log"], str):   # Azure log stream
        return parse(entry["Log"])
    return entry if isinstance(entry, dict) and "event" in entry else None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--level", choices=LEVELS, help="this level and above")
    p.add_argument("--request-id", help="every line of one request")
    p.add_argument("--event", help="e.g. request, prediction_made, model_loaded, drift_updated")
    p.add_argument("--count-by", help="count the matching lines per value of this field, e.g. model_version")
    args = p.parse_args(argv)

    counts, shown = Counter(), 0
    for line in sys.stdin:
        entry = parse(line)
        if entry is None:
            continue
        if args.level and LEVELS.index(entry.get("level", "info")) < LEVELS.index(args.level):
            continue
        if args.request_id and entry.get("request_id") != args.request_id:
            continue
        if args.event and entry.get("event") != args.event:
            continue
        if args.count_by:
            counts[str(entry.get(args.count_by))] += 1
        else:
            print(json.dumps(entry, ensure_ascii=False))
        shown += 1
    if args.count_by:
        for value, n in counts.most_common():
            print(f"{args.count_by}={value}: {n}")
    print(f"({shown} matching lines)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
