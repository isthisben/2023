"""Aggregate simultaneous samples. A process high-water mark is a different metric."""
from pathlib import Path
import json
import sys


def summarize(path, roles=None):
    series = []
    peak = {}
    high = {}
    for line in Path(path).read_text().splitlines():
        t, *entries = line.split(",")
        if not entries:
            continue
        row = dict(total=0, rss=0)
        for item in entries:
            pid, role, footprint, rss, lifetime = item.split(":")
            role = (roles or {}).get(pid, role)
            row["total"] += int(footprint)
            row["rss"] += int(rss)
            row[role] = row.get(role, 0) + int(footprint)
            high[role] = max(high.get(role, 0), int(lifetime))
        for key, value in row.items():
            peak[key] = max(peak.get(key, 0), value)
        series.append(dict(t=int(t), **row))
    if not series or "content" not in peak:
        raise ValueError("Missing WebContent/renderer samples")
    return dict(unit="bytes", count=len(series), first=series[0], peak=peak, last=series[-1],
                highestIndividualProcessFootprint=high)


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1],json.loads(sys.argv[2]) if len(sys.argv)>2 else None), indent=2))
