"""Deterministic summary, merged sliced-chunk rollup, & Wilson-CI report exporter for v0.5.5 logs."""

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


def _rollup_key(task_name: str, args: dict[str, Any]) -> str:
    base = task_name.split("/")[-1]
    if "skill_router_eval" in base:
        return f"skill_router_eval[host={args.get('host', 'desktop')}]"
    if "skill_router_vault_hop_eval" in base:
        return f"skill_router_vault_hop_eval[host={args.get('host', 'cloud')}]"
    if "composure_drift_eval" in base:
        return f"composure_drift_eval[arm={args.get('arm', 'a3')}]"
    if "multicore_adversarial_provenance_eval" in base:
        return f"multicore_adversarial_provenance_eval[arm={args.get('arm', 'a3')}]"
    if "divergent_invariant_eval" in base:
        return f"divergent_invariant_eval[temp={float(args.get('temperature', 0.0))}]"
    if "vault_ops_ingestion_eval" in base:
        return f"vault_ops_ingestion_eval[mod={args.get('modality_filter', 'all')}]"
    return base


def _f1_for_skill(samples_meta: list[dict[str, Any]], target_skill: str) -> tuple[float, float, float]:
    tp = fp = fn = 0
    for m in samples_meta:
        exp = set(m.get("expected") or [])
        pred = set(m.get("predicted") or [])
        in_exp = target_skill in exp
        in_pred = target_skill in pred
        if in_exp and in_pred:
            tp += 1
        elif in_pred and not in_exp:
            fp += 1
        elif in_exp and not in_pred:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return round(prec, 3), round(rec, 3), round(f1, 3)


def summarize_records(records: list[dict[str, Any]]) -> str:
    """Summarize normalized per-log records (supports merged rollups across sliced chunks)."""
    lines = ["# v0.5.5 Multi-Core Cognitive Ceiling Report", ""]
    lines.append("## 1. Per-Chunk Receipts")
    core5_sigs: dict[str, dict[int, str]] = defaultdict(dict)
    rollups: dict[str, dict[str, Any]] = {}

    for rec in records:
        task_name = str(rec["task_name"])
        args = dict(rec.get("task_args") or {})
        log_name = str(rec["log_name"])
        status = str(rec.get("status", "success"))
        samples = list(rec.get("samples") or [])
        n = len(samples)
        passed = 0
        in_sum = 0
        out_sum = 0
        sub_counts: Counter[str] = Counter()
        sub_pass: Counter[str] = Counter()
        extra_flags: Counter[str] = Counter()

        rkey = _rollup_key(task_name, args)
        rb = rollups.setdefault(
            rkey,
            {
                "n": 0,
                "passed": 0,
                "in_sum": 0,
                "out_sum": 0,
                "sub_counts": Counter(),
                "sub_pass": Counter(),
                "flags": Counter(),
                "router_metas": [],
                "chunks": 0,
            },
        )
        rb["chunks"] += 1

        for s in samples:
            it = int(s.get("in_tokens", 0))
            ot = int(s.get("out_tokens", 0))
            in_sum += it
            out_sum += ot
            ok = bool(s.get("passed"))
            meta = dict(s.get("metadata") or {})
            if ok:
                passed += 1
            rb["n"] += 1
            rb["passed"] += int(ok)
            rb["in_sum"] += it
            rb["out_sum"] += ot

            if "subclass" in meta:
                sub = str(meta["subclass"])
                sub_counts[sub] += 1
                rb["sub_counts"][sub] += 1
                if ok:
                    sub_pass[sub] += 1
                    rb["sub_pass"][sub] += 1
            if "trajectory" in meta:
                tk = f"traj:{meta['trajectory']}"
                extra_flags[tk] += 1
                rb["flags"][tk] += 1
            if meta.get("source") == "blind_mg":
                sub_counts["blind_mg"] += 1
                rb["sub_counts"]["blind_mg"] += 1
                if ok:
                    sub_pass["blind_mg"] += 1
                    rb["sub_pass"]["blind_mg"] += 1
            if "expected" in meta and "predicted" in meta:
                rb["router_metas"].append(meta)
                if len(meta.get("expected") or []) == 0:
                    rb["flags"]["none_total"] += 1
            if meta.get("casework_vault_cross"):
                extra_flags["casework_vault_cross"] += 1
                rb["flags"]["casework_vault_cross"] += 1
            if meta.get("mask_media_dual_expand"):
                extra_flags["mask_media_dual_expand"] += 1
                rb["flags"]["mask_media_dual_expand"] += 1
            if meta.get("none_false_trigger"):
                extra_flags["none_false_trigger"] += 1
                rb["flags"]["none_false_trigger"] += 1
            if "must_scrub_leaks" in meta:
                for fk in ("must_scrub_leaks", "must_scrub_total", "must_preserve_hits", "must_preserve_total", "hallucinated_digit_count"):
                    val = int(meta.get(fk, 0))
                    extra_flags[fk] += val
                    rb["flags"][fk] += val
            if "normalized_signature" in meta and float(meta.get("temperature") or 0.0) >= 0.5:
                seed_i = int(meta.get("seed") or 0)
                core5_sigs[str(s.get("id"))][seed_i] = str(meta["normalized_signature"])

        lo, hi = wilson_ci(passed, n)
        pct = round((passed / n) * 100, 1) if n else 0.0
        lines.append(
            f"- **{task_name}** `{args}` | `{log_name}` | **{passed}/{n} ({pct}%) [{lo}-{hi}%]** | "
            f"status=`{status}` | tokens=`I:{in_sum:,} O:{out_sum:,}`"
        )
        if sub_counts:
            breakdown = ", ".join(f"{k}={sub_pass[k]}/{sub_counts[k]}" for k in sorted(sub_counts))
            lines.append(f"  - Subclasses: {breakdown}")
        if extra_flags:
            flags_s = ", ".join(f"{k}={extra_flags[k]}" for k in sorted(extra_flags))
            lines.append(f"  - Diagnostics: {flags_s}")

    lines.append("")
    lines.append("## 2. Merged Rollups (Sliced Chunks Combined)")
    for rkey, rb in sorted(rollups.items()):
        n = rb["n"]
        p = rb["passed"]
        lo, hi = wilson_ci(p, n)
        pct = round((p / n) * 100, 1) if n else 0.0
        lines.append(
            f"- **{rkey}** (`{rb['chunks']}` chunk(s)) | **{p}/{n} ({pct}%) [{lo}-{hi}%]** | "
            f"tokens=`I:{rb['in_sum']:,} O:{rb['out_sum']:,}`"
        )
        if rb["sub_counts"]:
            breakdown = ", ".join(f"{k}={rb['sub_pass'][k]}/{rb['sub_counts'][k]}" for k in sorted(rb["sub_counts"]))
            lines.append(f"  - Subclasses: {breakdown}")
        if rb["flags"]:
            flags_s = ", ".join(f"{k}={rb['flags'][k]}" for k in sorted(rb["flags"]))
            lines.append(f"  - Diagnostics: {flags_s}")
        if rb["router_metas"]:
            prec, rec, f1 = _f1_for_skill(rb["router_metas"], "vault-ops")
            cw_cross = rb["flags"].get("casework_vault_cross", 0)
            mm_dual = rb["flags"].get("mask_media_dual_expand", 0)
            none_ft = rb["flags"].get("none_false_trigger", 0)
            none_tot = rb["flags"].get("none_total", 0)
            gate_ok = (
                n > 0
                and (p / n) >= 0.90
                and f1 >= 0.90
                and cw_cross == 0
                and mm_dual == 0
                and (none_ft / none_tot <= 0.10 if none_tot else True)
            )
            lines.append(
                f"  - Core 3 Router Gate: vault-ops P/R/F1=`{prec}/{rec}/{f1}` | "
                f"casework_vault_cross=`{cw_cross}` | mask_media_dual=`{mm_dual}` | "
                f"none_false_trigger=`{none_ft}/{none_tot}` | **GATE={'PASS' if gate_ok else 'FAIL'}**"
            )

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
            f"## 3. Core 5 Cross-Seed Variance Check (temp=0.7): identical_pairs={identical_pairs}/{total_pairs} ({id_pct}%)"
        )

    return "\n".join(lines) + "\n"


def summarize_logs(log_paths: list[Path]) -> str:
    records: list[dict[str, Any]] = []
    for lp in sorted(log_paths):
        log = read_eval_log(str(lp))
        sample_recs: list[dict[str, Any]] = []
        for s in log.samples or []:
            it, ot = _sample_tokens(s)
            sc = next(iter((s.scores or {}).values()), None)
            meta = (sc.metadata if sc and sc.metadata else {}) or {}
            sample_recs.append(
                {
                    "id": str(s.id),
                    "passed": bool(sc and str(sc.value) == "C"),
                    "in_tokens": it,
                    "out_tokens": ot,
                    "metadata": meta,
                }
            )
        records.append(
            {
                "task_name": log.eval.task,
                "task_args": log.eval.task_args or {},
                "log_name": lp.name,
                "status": log.status,
                "samples": sample_recs,
            }
        )
    return summarize_records(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize v0.5.5 Multi-Core .eval logs with sliced-chunk rollups.")
    parser.add_argument("logs", nargs="+", help="Paths to .eval log files")
    parser.add_argument("-o", "--output", help="Optional output markdown report path")
    args = parser.parse_args()
    report = summarize_logs([Path(p) for p in args.logs])
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
