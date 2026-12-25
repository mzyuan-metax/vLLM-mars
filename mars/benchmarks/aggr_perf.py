#!/usr/bin/env python3
"""Aggregate vllm-mars 0.36 perf-matrix result JSONs into a report.

Reads every `*.json` produced by `vllm bench serve --save-result` under the
results tree, recovers the cell metadata from the directory/file naming scheme
(`<model>_tp<tp>/<model>_tp<tp>_io<in>x<out>_c<conc>_<mode>.json`), and emits:
  - <out>.csv   : one row per cell (raw metrics)
  - <out>.md    : markdown summary tables grouped by model

Tolerant of missing/partial fields (cells still running, or mode-specific
fields absent). Usage: aggr_perf.py [results_dir] [out_prefix]
"""
import csv
import json
import re
import sys
from pathlib import Path

# Metric fields to pull from each result JSON (vllm bench serve schema).
METRIC_FIELDS = [
    ("duration", "duration_s"),
    ("request_throughput", "req_throughput"),
    ("output_throughput", "out_tok_s"),
    ("total_input_tokens", "in_tokens"),
    ("total_output_tokens", "out_tokens"),
    ("completed", "completed"),
    ("mean_ttft_ms", "ttft_ms"),
    ("median_ttft_ms", "ttft_p50_ms"),
    ("p99_ttft_ms", "ttft_p99_ms"),
    ("mean_tpot_ms", "tpot_ms"),
    ("median_tpot_ms", "tpot_p50_ms"),
    ("p99_tpot_ms", "tpot_p99_ms"),
    ("mean_itl_ms", "itl_ms"),
    ("p99_itl_ms", "itl_p99_ms"),
    ("failed", "failed"),
]

CELL_RE = re.compile(r"_io(\d+)x(\d+)_c(\d+)_(text|mm224)")
MDIR_RE = re.compile(r"^(?P<model>.+)_tp(?P<tp>\d+)$")


def fmt(v, nd=2):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def collect(results_dir: Path):
    rows = []
    for jpath in sorted(results_dir.rglob("*.json")):
        mdir = MDIR_RE.match(jpath.parent.name)
        mcell = CELL_RE.search(jpath.stem)
        if not (mdir and mcell):
            continue  # not a matrix result file
        try:
            data = json.loads(jpath.read_text())
        except (json.JSONDecodeError, OSError):
            continue  # partial/invalid (still being written) — skip
        if not isinstance(data, dict):
            continue
        row = {
            "model": mdir.group("model"),
            "tp": int(mdir.group("tp")),
            "io_in": int(mcell.group(1)),
            "io_out": int(mcell.group(2)),
            "concurrency": int(mcell.group(3)),
            "mode": mcell.group(4),
        }
        for src, dst in METRIC_FIELDS:
            val = data.get(src)
            if isinstance(val, (list, tuple)):
                val = val[0] if val else None
            row[dst] = val
        # output tok/s per request fallback if aggregate throughput absent
        rows.append(row)
    return rows


def write_csv(rows, path):
    if not rows:
        return
    cols = ["model", "tp", "io_in", "io_out", "concurrency", "mode"] + [
        d for _, d in METRIC_FIELDS
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["model"], r["tp"], r["io_in"],
                                             r["concurrency"], r["mode"])):
            w.writerow(r)


def write_md(rows, path):
    lines = ["# vLLM-mars 0.36 Performance Matrix", ""]
    if not rows:
        lines.append("_No completed cells yet._")
        Path(path).write_text("\n".join(lines) + "\n")
        return
    lines.append(f"_Completed cells: {len(rows)}_")
    lines.append("")
    # group by (model, tp, mode)
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["tp"], r["mode"]), []).append(r)
    for (model, tp, mode) in sorted(groups):
        lines.append(f"## {model} · TP={tp} · {mode}")
        lines.append("")
        lines.append("| in×out | conc | out tok/s | req/s | TTFT ms | TTFT p99 | "
                     "TPOT ms | TPOT p99 | ITL ms | fail |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(groups[(model, tp, mode)],
                         key=lambda r: (r["io_in"], r["concurrency"])):
            lines.append(
                f"| {r['io_in']}×{r['io_out']} | {r['concurrency']} "
                f"| {fmt(r.get('out_tok_s'))} | {fmt(r.get('req_throughput'), 3)} "
                f"| {fmt(r.get('ttft_ms'), 1)} | {fmt(r.get('ttft_p99_ms'), 1)} "
                f"| {fmt(r.get('tpot_ms'), 2)} | {fmt(r.get('tpot_p99_ms'), 2)} "
                f"| {fmt(r.get('itl_ms'), 2)} | {r.get('failed', 0)} |"
            )
        lines.append("")
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: aggr_perf.py <results_dir> [out_prefix]")
    results_dir = Path(sys.argv[1])
    out_prefix = Path(sys.argv[2] if len(sys.argv) > 2
                      else str(results_dir / "perf_report"))
    rows = collect(results_dir)
    write_csv(rows, str(out_prefix) + ".csv")
    write_md(rows, str(out_prefix) + ".md")
    print(f"Aggregated {len(rows)} cells -> {out_prefix}.{{csv,md}}")


if __name__ == "__main__":
    main()