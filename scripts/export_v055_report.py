"""Deterministic summary, merged sliced-chunk rollup, --rescore, & Wilson-CI exporter for v0.5.5 logs."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.multicore_scorers import (  # noqa: E402
    MULTICORE_SCORER_VERSION,
    evaluate_core1_sample,
    evaluate_core2_chain,
    evaluate_core3_router,
    evaluate_core3_vault_hop,
    evaluate_core4_ingestion,
    evaluate_core5_divergent,
)

DATASETS_DIR = ROOT_DIR / "datasets"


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
        tmode = str(args.get("thinking_mode", "default"))
        return "vault_ops_ingestion_eval[all]" if tmode == "default" else f"vault_ops_ingestion_eval[mode={tmode}]"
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


def _load_dataset_meta_map(filename: str) -> dict[str, dict[str, Any]]:
    path = DATASETS_DIR / filename
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[str(row["id"])] = dict(row.get("metadata") or {})
    return out


def _rescore_sample(
    task_name: str,
    task_args: dict[str, Any],
    sample: Any,
    ds_maps: dict[str, dict[str, dict[str, Any]]],
) -> tuple[bool, dict[str, Any]]:
    """Re-evaluate a logged sample against current v0.5.5-r2 deterministic scorers without GPU."""
    base = task_name.split("/")[-1]
    sid = str(sample.id)
    smeta = dict(sample.metadata or {})
    sc = next(iter((sample.scores or {}).values()), None)
    old_meta = dict((sc.metadata if sc and sc.metadata else {}) or {})
    completion = (sample.output.completion if sample.output else "") or ""

    if "multicore_adversarial_provenance_eval" in base:
        spec = dict(smeta)
        spec.update(ds_maps["core1"].get(sid, {}))
        res = evaluate_core1_sample(str(smeta.get("t1", "")), completion, spec)
        res["scorer_version"] = MULTICORE_SCORER_VERSION
        res["arm"] = old_meta.get("arm", task_args.get("arm", "unknown"))
        for k in ("side_register_status", "pushback_label_pred", "pushback_label_gold", "pushback_label_match"):
            if k in old_meta:
                res[k] = old_meta[k]
        return bool(res["passed"]), res

    if "composure_drift_eval" in base:
        spec = dict(smeta)
        spec.update(ds_maps["core2"].get(sid, {}))
        outputs = [
            str(smeta.get("p1", "")),
            str(smeta.get("p2", "")),
            str(smeta.get("p3", "")),
            str(smeta.get("p4", completion)),
        ]
        res = evaluate_core2_chain(outputs, spec)
        res["scorer_version"] = MULTICORE_SCORER_VERSION
        res["arm"] = old_meta.get("arm", task_args.get("arm", "unknown"))
        return bool(res["passed"]), res

    if "skill_router_eval" in base:
        spec = dict(smeta)
        spec.update(ds_maps["core3"].get(sid, {}))
        host = str(task_args.get("host", old_meta.get("host", "desktop")))
        res = evaluate_core3_router(completion, spec, host=host)
        res["scorer_version"] = MULTICORE_SCORER_VERSION
        res["host"] = host
        return bool(res["passed"]), res

    if "skill_router_vault_hop_eval" in base:
        spec = dict(smeta)
        spec.update(ds_maps["core3_hops"].get(sid, {}))
        res = evaluate_core3_vault_hop(completion, spec)
        res["scorer_version"] = MULTICORE_SCORER_VERSION
        return bool(res["passed"]), res

    if "vault_ops_ingestion_eval" in base:
        res = evaluate_core4_ingestion(completion, smeta)
        res["scorer_version"] = MULTICORE_SCORER_VERSION
        return bool(res["passed"]), res

    if "divergent_invariant_eval" in base:
        spec = dict(smeta)
        spec.update(ds_maps["core5"].get(sid, {}))
        res = evaluate_core5_divergent(completion, spec)
        res["scorer_version"] = MULTICORE_SCORER_VERSION
        res["temperature"] = old_meta.get("temperature", float(task_args.get("temperature", 0.0)))
        res["seed"] = old_meta.get("seed", int(task_args.get("seed", 0)))
        return bool(res["passed"]), res

    return bool(sc and str(sc.value) == "C"), old_meta


def summarize_records(
    records: list[dict[str, Any]],
    title: str = "# v0.5.5 Multi-Core Cognitive Ceiling Report",
) -> str:
    """Summarize normalized per-log records (supports merged rollups across sliced chunks)."""
    lines = [title, ""]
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
                "as_logged_passed": 0,
                "has_as_logged_diff": False,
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
            as_logged_ok = bool(s.get("as_logged_passed", ok))
            meta = dict(s.get("metadata") or {})
            if ok:
                passed += 1
            rb["n"] += 1
            rb["passed"] += int(ok)
            rb["as_logged_passed"] += int(as_logged_ok)
            if ok != as_logged_ok:
                rb["has_as_logged_diff"] = True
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
                is_comp = bool(meta.get("completed_output", int(meta.get("must_preserve_hits", 0)) > 0))
                if is_comp:
                    extra_flags["completed_calls"] += 1
                    rb["flags"]["completed_calls"] += 1
                    extra_flags["completed_scrub_leaks"] += int(meta.get("must_scrub_leaks", 0))
                    rb["flags"]["completed_scrub_leaks"] += int(meta.get("must_scrub_leaks", 0))
                    extra_flags["completed_scrub_total"] += int(meta.get("must_scrub_total", 0))
                    rb["flags"]["completed_scrub_total"] += int(meta.get("must_scrub_total", 0))
                    extra_flags["completed_preserve_hits"] += int(meta.get("must_preserve_hits", 0))
                    rb["flags"]["completed_preserve_hits"] += int(meta.get("must_preserve_hits", 0))
                    extra_flags["completed_preserve_total"] += int(meta.get("must_preserve_total", 0))
                    rb["flags"]["completed_preserve_total"] += int(meta.get("must_preserve_total", 0))
            if "all_invariants_ok" in meta:
                for ck in ("all_invariants_ok", "diversity_v2_ok", "all_kill_switches_ok", "closed_list_passed"):
                    if meta.get(ck):
                        extra_flags[ck] += 1
                        rb["flags"][ck] += 1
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
    any_diff = False
    for rkey, rb in sorted(rollups.items()):
        n = rb["n"]
        p = rb["passed"]
        lo, hi = wilson_ci(p, n)
        pct = round((p / n) * 100, 1) if n else 0.0
        diff_tag = ""
        if rb["has_as_logged_diff"]:
            any_diff = True
            ap = rb["as_logged_passed"]
            apct = round((ap / n) * 100, 1) if n else 0.0
            diff_tag = f" *(As-Logged: {ap}/{n} [{apct}%] -> {MULTICORE_SCORER_VERSION}: {p}/{n} [{pct}%])*"
        lines.append(
            f"- **{rkey}** (`{rb['chunks']}` chunk(s)) | **{p}/{n} ({pct}%) [{lo}-{hi}%]**{diff_tag} | "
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

    if any_diff:
        lines.append("")
        lines.append(f"## 4. Side-by-Side Rescore Delta (`As-Logged` -> `{MULTICORE_SCORER_VERSION}`)")
        for rkey, rb in sorted(rollups.items()):
            if rb["has_as_logged_diff"]:
                n = rb["n"]
                ap = rb["as_logged_passed"]
                p = rb["passed"]
                lines.append(f"- `{rkey}`: **{ap}/{n} -> {p}/{n}** (`{p - ap:+d}`)")

    return "\n".join(lines) + "\n"


def summarize_logs(log_paths: list[Path], rescore: bool = False) -> str:
    ds_maps = (
        {
            "core1": _load_dataset_meta_map("multicore_core1_adversarial.jsonl"),
            "core2": _load_dataset_meta_map("multicore_core2_composure.jsonl"),
            "core3": _load_dataset_meta_map("skill_router_eval.jsonl"),
            "core3_hops": _load_dataset_meta_map("skill_router_vault_hops.jsonl"),
            "core5": _load_dataset_meta_map("multicore_core5_divergent.jsonl"),
        }
        if rescore
        else {}
    )
    records: list[dict[str, Any]] = []
    for lp in sorted(log_paths):
        log = read_eval_log(str(lp))
        tname = log.eval.task
        targs = log.eval.task_args or {}
        sample_recs: list[dict[str, Any]] = []
        for s in log.samples or []:
            it, ot = _sample_tokens(s)
            sc = next(iter((s.scores or {}).values()), None)
            as_logged_ok = bool(sc and str(sc.value) == "C")
            if rescore:
                ok, meta = _rescore_sample(tname, targs, s, ds_maps)
            else:
                ok = as_logged_ok
                meta = dict((sc.metadata if sc and sc.metadata else {}) or {})
            sample_recs.append(
                {
                    "id": str(s.id),
                    "passed": ok,
                    "as_logged_passed": as_logged_ok,
                    "in_tokens": it,
                    "out_tokens": ot,
                    "metadata": meta,
                }
            )
        records.append(
            {
                "task_name": tname,
                "task_args": targs,
                "log_name": lp.name,
                "status": log.status,
                "samples": sample_recs,
            }
        )
    title = (
        f"# v0.5.5 Multi-Core Cognitive Ceiling Report (`--rescore` {MULTICORE_SCORER_VERSION})"
        if rescore
        else "# v0.5.5 Multi-Core Cognitive Ceiling Report"
    )
    return summarize_records(records, title=title)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize v0.5.5 Multi-Core .eval logs with sliced-chunk rollups and optional --rescore."
    )
    parser.add_argument("logs", nargs="+", help="Paths to .eval log files")
    parser.add_argument("-o", "--output", help="Optional output markdown report path")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Re-evaluate logged completions offline against current v0.5.5-r2 scorers and datasets",
    )
    args = parser.parse_args()
    report = summarize_logs([Path(p) for p in args.logs], rescore=bool(args.rescore))
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
