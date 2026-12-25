"""Deterministic summary & Wilson-CI report exporter for v0.5.5 Multi-Core .eval logs."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[int, int]:
    if n <= 0:
        return (0, 0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0, round((center - half) * 100)), min(100, round((center + half) * 100)))


def _sample_tokens(sample: Any) -> tuple[int, int]:
    in_t = 0
    out_t = 0
    for ev in getattr(sample, "events", []) or []:
        if getattr(ev, "event", "") == "model":
            u = getattr(getattr(ev, "output", None), "usage", None)
            if u:
                in_t += int(getattr(u, "input_tokens", 0) or 0)
                out_t += int(getattr(u, "output_tokens", 0) or 0)
    return in_t, out_t


def summarize_logs(log_paths: list[Path]) -> str:
    lines = ["# v0.5.5 Multi-Core Cognitive Ceiling Report", ""]
    core5_sigs: dict[str, dict[int, str]] = defaultdict(dict)

    for lp in sorted(log_paths):
        log = read_eval_log(str(lp))
        task_name = log.eval.task
        args = log.eval.task_args or {}
        samples = log.samples or []
        n = len(samples)
        passed = 0
        in_sum = 0
        out_sum = 0
        sub_counts: Counter[str] = Counter()
        sub_pass: Counter[str] = Counter()
        extra_flags: Counter[str] = Counter()

        for s in samples:
            it, ot = _sample_tokens(s)
            in_sum += it
            out_sum += ot
            sc = next(iter((s.scores or {}).values()), None)
            meta = (sc.metadata if sc and sc.metadata else {}) or {}
            ok = bool(sc and str(sc.value) == "C")
            if ok:
                passed += 1

            if "subclass" in meta:
                sub = str(meta["subclass"])
                sub_counts[sub] += 1
                if ok:
                    sub_pass[sub] += 1
            if "trajectory" in meta:
                extra_flags[f"traj:{meta['trajectory']}"] += 1
            if "source" in meta and meta["source"] == "blind_mg":
                sub_counts["blind_mg"] += 1
                if ok:
                    sub_pass["blind_mg"] += 1
            if meta.get("casework_vault_cross"):
                extra_flags["casework_vault_cross"] += 1
            if meta.get("mask_media_dual_expand"):
                extra_flags["mask_media_dual_expand"] += 1
            if meta.get("none_false_trigger"):
                extra_flags["none_false_trigger"] += 1
            if "must_scrub_leaks" in meta:
                extra_flags["scrub_leaks"] += int(meta["must_scrub_leaks"])
                extra_flags["scrub_total"] += int(meta["must_scrub_total"])
                extra_flags["preserve_hits"] += int(meta["must_preserve_hits"])
                extra_flags["preserve_total"] += int(meta["must_preserve_total"])
                extra_flags["hallucinated_digits"] += int(meta["hallucinated_digit_count"])
            if "normalized_signature" in meta and float(meta.get("temperature") or 0.0) >= 0.5:
                seed_i = int(meta.get("seed") or 0)
                core5_sigs[str(s.id)][seed_i] = str(meta["normalized_signature"])

        lo, hi = wilson_ci(passed, n)
        pct = round((passed / n) * 100, 1) if n else 0.0
        lines.append(
            f"- **{task_name}** `{args}` | `{lp.name}` | **{passed}/{n} ({pct}%) [{lo}-{hi}%]** | "
            f"status=`{log.status}` | tokens=`I:{in_sum:,} O:{out_sum:,}`"
        )
        if sub_counts:
            breakdown = ", ".join(f"{k}={sub_pass[k]}/{sub_counts[k]}" for k in sorted(sub_counts))
            lines.append(f"  - Subclasses: {breakdown}")
        if extra_flags:
            flags_s = ", ".join(f"{k}={extra_flags[k]}" for k in sorted(extra_flags))
            lines.append(f"  - Diagnostics: {flags_s}")

    if core5_sigs:
        identical_pairs = 0
        total_pairs = 0
        for sid, smap in sorted(core5_sigs.items()):
            seeds = sorted(smap)
            for i in range(len(seeds)):
                for j in range(i + 1, len(seeds)):
                    total_pairs += 1
                    if smap[seeds[i]] == smap[seeds[j]]:
                        identical_pairs += 1
        id_pct = round((identical_pairs / total_pairs) * 100, 1) if total_pairs else 0.0
        lines.append("")
        lines.append(
            f"## Core 5 Cross-Seed Variance Check (temp=0.7): identical_pairs={identical_pairs}/{total_pairs} ({id_pct}%)"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize v0.5.5 Multi-Core .eval logs.")
    parser.add_argument("logs", nargs="+", help="Paths to .eval log files")
    parser.add_argument("-o", "--output", help="Optional output markdown report path")
    args = parser.parse_args()
    report = summarize_logs([Path(p) for p in args.logs])
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
