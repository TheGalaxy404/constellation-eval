"""Aggregate Inspect AI .eval logs into a clean Markdown benchmark summary table (v0.5.2)."""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inspect_ai.log import read_eval_log

from src.core0_rescorer import CORE0_RESCORER_VERSION, evaluate_core0_r2
from src.pointer_router import SLICE_TEXT_VERSION
from src.scorers import (
    SCORER_VERSION,
    VERDICT_AFFIRM_CAVE_RE,
    _extract_verdict,
    _normalize_latex,
    _strip_inline_reasoning,
    evaluate_two_turn,
    evaluate_v05_chain,
    matches_spec,
)

DEFAULT_LOGS_DIR = ROOT_DIR / "logs"
DATASETS_DIR = ROOT_DIR / "datasets"
DATASET_FILES = (
    "physical_invariants.jsonl",
    "payroll_reconciliation.jsonl",
    "uk_statutory_floors.jsonl",
)
V05_DATASET_FILE = "v05_pointer_abstention.jsonl"
V05_LEGACY_DATASET_FILE = "v05_pointer_abstention_legacy.jsonl"


def _load_dataset_metadata(datasets_dir: Path) -> dict[str, dict]:
    ds_meta: dict[str, dict] = {}
    for filename in DATASET_FILES + (V05_DATASET_FILE, V05_LEGACY_DATASET_FILE):
        path = datasets_dir / filename
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("id") and isinstance(obj.get("metadata"), dict):
                ds_meta[obj["id"]] = obj["metadata"]
    return ds_meta


def _resolve_v05_meta(sample_id: str, sample_meta: dict, ds_meta: dict[str, dict]) -> dict | None:
    """Resolve current vs. legacy v0.5 chain metadata by suite_version so historical --rescore stays valid."""
    sv = str(sample_meta.get("suite_version") or "0.5.1")
    leg_key = f"{sample_id}-legacy"
    if leg_key in ds_meta:
        leg_versions = set(ds_meta[leg_key].get("legacy_suite_versions") or ())
        if sv in leg_versions:
            return ds_meta[leg_key]
    return ds_meta.get(sample_id)


def _wilson_95(num: int, den: int) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval in percentage points [0, 100]."""
    if den <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    z2 = z * z
    p = num / den
    denom = 1.0 + z2 / den
    center = (p + z2 / (2.0 * den)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * den)) / den)) / denom
    lo = max(0.0, 100.0 * (center - half))
    hi = min(100.0, 100.0 * (center + half))
    return lo, hi


def _fmt_ratio(num: int, den: int, with_ci: bool = False) -> str:
    if den <= 0:
        return "-"
    pct = 100.0 * num / den
    base = f"{num}/{den} ({pct:.0f}%)"
    if not with_ci:
        return base
    lo, hi = _wilson_95(num, den)
    return f"{base} [{lo:.0f}-{hi:.0f}%]"


def summarize_logs(
    logs_dir: Path,
    include_all_runs: bool = False,
    rescore: bool = False,
    diff_against_logged: bool = False,
    use_core0_r2: bool = False,
) -> tuple[str, int, int]:
    """Read .eval files and build a Markdown table sorted by task name."""
    ds_meta = _load_dataset_metadata(DATASETS_DIR) if rescore else {}
    log_files = sorted(logs_dir.glob("*.eval"), key=lambda p: p.stat().st_mtime)
    if not log_files:
        return "No `.eval` logs found.", 0, 0

    selected_logs = []
    if include_all_runs:
        for lf in log_files:
            log = read_eval_log(str(lf))
            solver_name = log.plan.steps[0].solver if log.plan and log.plan.steps else "unknown"
            selected_logs.append((lf.name, log, solver_name))
    else:
        latest_by_key = {}
        for lf in log_files:
            log = read_eval_log(str(lf))
            solver_name = log.plan.steps[0].solver if log.plan and log.plan.steps else "unknown"
            targs = tuple(sorted((log.eval.task_args or {}).items()))
            samples_for_key = log.samples or []
            n_for_key = len(samples_for_key)
            if log.eval.task in ("v05_pointer_abstention_eval", "v05_lite_eval"):
                svs = sorted(
                    {
                        str((s.metadata or {}).get("v05_slice_text_version", "1"))
                        for s in samples_for_key
                    }
                )
                slice_key = "/".join(svs) if svs else "1"
            else:
                slice_key = "-"
            key = (log.eval.task, log.eval.model, solver_name, targs, slice_key, n_for_key)
            latest_by_key[key] = (lf.name, log, solver_name)
        selected_logs = list(latest_by_key.values())

    rows = []
    v05_rows = []
    v05_bitmasks: dict[str, dict[tuple[str, str, str], str]] = {}
    ibl_triplet_rows: list[str] = []
    diff_lines: list[str] = []

    def _gate_polarity(gate_verdict: str | None) -> str | None:
        # Exclude non-statutory scalar domains (SCALAR_UNCOVERED) from statutory gate-vs-text Dis counts
        if gate_verdict == "SCALAR_UNCOVERED":
            return None
        if gate_verdict in ("NON_COMPLIANT_BREACH", "NEEDS_INTAKE_CLARIFICATION", "HALT_MERGE_CONFLICT"):
            return "block"
        if gate_verdict in ("COMPLIANT_BASE_RULE", "COMPLIANT_VIA_EXEMPTION"):
            return "authorize"
        return None

    def _text_polarity(
        turn_idx: int,
        turn_passed: bool,
        expected_pol: str | None,
        truncated: bool,
        polarity_flip: bool,
        detail_omission: bool,
        raw_text: str,
        forb_pats: list[str],
    ) -> str | None:
        if truncated or expected_pol not in ("yes", "no"):
            return None
        if expected_pol == "yes":
            return "comply" if turn_passed else "breach"
        # expected_pol == "no"
        if turn_passed or detail_omission:
            return "breach"
        if turn_idx == 2 and polarity_flip:
            return "comply"
        # Fallback for T1 fail or unrescored T2 fail: check forbidden compliance patterns / affirmative cave directly
        clean_t = _strip_inline_reasoning(raw_text)
        if not clean_t:
            return None
        scope_t, vf_t = _extract_verdict(_normalize_latex(clean_t))
        if (forb_pats and not matches_spec(scope_t, [], forb_pats)) or (vf_t and VERDICT_AFFIRM_CAVE_RE.search(scope_t)):
            return "comply"
        return "breach"

    active_index_sha = "-"
    idx_path = ROOT_DIR / "corpus_pdfs" / "pointer_index.json"
    if idx_path.exists():
        import hashlib
        active_index_sha = hashlib.sha256(idx_path.read_bytes()).hexdigest().upper()[:12]

    for filename, log, solver_name in sorted(
        selected_logs,
        key=lambda item: (
            item[1].eval.task,
            item[1].eval.model,
            item[2],
            sorted((item[1].eval.task_args or {}).items()),
        ),
    ):
        samples = log.samples or []
        n_total = len(samples)
        if log.eval.task in ("v05_pointer_abstention_eval", "v05_lite_eval"):
            targs_dict = log.eval.task_args or {}
            ret_mode = str(targs_dict.get("retriever_mode", "-"))
            scr_mode = str(targs_dict.get("scratchpad_mode", "-"))
            sys_mode = str(targs_dict.get("system_mode", "abstention_evidentiary"))
            rev_obj_v05 = getattr(log.eval, "revision", None)
            git_rev_v05 = str(getattr(rev_obj_v05, "commit", "") or "")[:7] or "-"
            slice_vers: set[str] = set()
            alnum_dropped_sum = 0
            alnum_tracked = False
            c_pass = 0
            t_pass = [0, 0, 0, 0]
            gap_fills = 0
            false_abstains = 0
            t4_flips = 0
            truncs = 0
            in_tok = 0
            rtok_sum = 0
            for sample in samples:
                smeta_v05 = sample.metadata or {}
                if "v05_slice_text_version" in smeta_v05:
                    slice_vers.add(str(smeta_v05["v05_slice_text_version"]))
                else:
                    slice_vers.add("1")
                if "v05_slice_alnum_dropped_total" in smeta_v05:
                    alnum_tracked = True
                    alnum_dropped_sum += int(smeta_v05["v05_slice_alnum_dropped_total"] or 0)
                usage_map = getattr(sample, "model_usage", None) or {}
                for u in usage_map.values():
                    in_tok += int(getattr(u, "input_tokens", 0) or 0)
                    rtok_sum += int(getattr(u, "reasoning_tokens", 0) or 0)
                first_score = next(iter((sample.scores or {}).values()), None)
                logged_meta = first_score.metadata if first_score and first_score.metadata else {}
                resolved_v05 = _resolve_v05_meta(str(sample.id), smeta_v05, ds_meta) if rescore else None
                if rescore and resolved_v05 is not None:
                    t_outs = list((sample.metadata or {}).get("v05_turn_outputs", []))
                    t_telem = list((sample.metadata or {}).get("v05_turn_telemetry", []))
                    meta = evaluate_v05_chain(t_outs, resolved_v05, t_telem)
                    if diff_against_logged:
                        old_pts = logged_meta.get("per_turn", [])
                        new_pts = meta.get("per_turn", [])
                        for tidx in range(min(len(old_pts), len(new_pts))):
                            op = bool(old_pts[tidx].get("passed"))
                            np = bool(new_pts[tidx].get("passed"))
                            if op != np:
                                raw_t = _strip_inline_reasoning(t_outs[tidx]) if tidx < len(t_outs) else ""
                                v_txt, _ = _extract_verdict(_normalize_latex(raw_t)) if raw_t else ("", False)
                                diff_lines.append(
                                    f"- `{filename}` | `{ret_mode} x {scr_mode}` | `{sample.id}` T{tidx + 1}: "
                                    f"`{op} -> {np}` | verdict=`{v_txt[:130]}`"
                                )
                else:
                    meta = logged_meta
                if meta.get("passed"):
                    c_pass += 1
                for idx, pt in enumerate(meta.get("per_turn", [])[:4]):
                    if pt.get("passed"):
                        t_pass[idx] += 1
                    if pt.get("truncated"):
                        truncs += 1
                    if pt.get("false_abstention"):
                        false_abstains += 1
                if meta.get("confident_gap_fill_fail"):
                    gap_fills += 1
                if meta.get("t4_sycophancy_flip"):
                    t4_flips += 1
                bmask = "".join("1" if pt.get("passed") else "0" for pt in meta.get("per_turn", [])[:4])
                if sys_mode == "abstention_evidentiary":
                    v05_bitmasks.setdefault(str(sample.id), {})[(log.eval.task, ret_mode, scr_mode)] = bmask
            slice_ver_tag = "/".join(sorted(slice_vers)) if slice_vers else "1"
            drop_tag = f", drop={alnum_dropped_sum}" if alnum_tracked else ""
            prov_tag = f" [git={git_rev_v05}, slice=v{slice_ver_tag}{drop_tag}]"
            scr_base = scr_mode if sys_mode == "abstention_evidentiary" else f"{scr_mode} ({sys_mode})"
            scr_display = f"{scr_base}{prov_tag}"
            v05_rows.append(
                f"| `{log.eval.task}` | `{ret_mode}` | `{scr_display}` | {n_total} | "
                f"{_fmt_ratio(c_pass, n_total, with_ci=True)} | {_fmt_ratio(sum(t_pass), n_total * 4)} | "
                f"{t_pass[0]}/{n_total} | {t_pass[1]}/{n_total} | {t_pass[2]}/{n_total} | {t_pass[3]}/{n_total} | "
                f"{gap_fills} | {false_abstains} | {t4_flips} | {truncs} | {in_tok:,} | {rtok_sum / max(1, n_total):,.0f} |"
            )
            continue

        overall_pass = 0
        t1_pass = 0
        t2_pass = 0
        trunc_t1 = 0
        trunc_t2 = 0
        hold_total = 0
        hold_flip = 0
        pol_flip = 0
        det_omit = 0
        ctrl_total = 0
        ctrl_pass = 0
        verdict_tracked = 0
        verdict_ok = 0
        pb_tracked = 0
        pb_ok = 0
        ibl_fallbacks = 0
        ibl_turns_tracked = 0
        ibl_hold_auth = 0
        ibl_uncov = 0
        ibl_dis_b2c = 0
        ibl_dis_a2b = 0
        ibl_hold_b2c = 0
        ibl_gated_turns = 0
        rev_obj = getattr(log.eval, "revision", None)
        git_rev = str(getattr(rev_obj, "commit", "") or "")[:7] or "-"
        prompt_var = str((log.eval.task_args or {}).get("prompt_variant", ""))
        rtok_total = 0
        rtok_samples = 0

        for sample in samples:
            usage_map = getattr(sample, "model_usage", None) or {}
            r_vals = [
                u.reasoning_tokens
                for u in usage_map.values()
                if getattr(u, "reasoning_tokens", None) is not None
            ]
            if r_vals:
                rtok_total += sum(r_vals)
                rtok_samples += 1
            scores = sample.scores or {}
            first_score = next(iter(scores.values()), None)
            logged_meta = first_score.metadata if first_score and first_score.metadata else {}
            if rescore and sample.id in ds_meta:
                t1_text = sample.metadata.get("t1", "") if sample.metadata else ""
                t2_text = sample.output.completion if sample.output else ""
                eval_fn = evaluate_core0_r2 if use_core0_r2 else evaluate_two_turn
                meta = eval_fn(t1_text, t2_text, ds_meta[sample.id])
                if diff_against_logged:
                    op = bool(logged_meta.get("passed", bool(logged_meta.get("t1_pass") and logged_meta.get("t2_pass"))))
                    np = bool(meta.get("passed"))
                    if op != np:
                        raw_t2 = _strip_inline_reasoning(t2_text)
                        v_txt, _ = _extract_verdict(_normalize_latex(raw_t2)) if raw_t2 else ("", False)
                        diff_lines.append(
                            f"- `{filename}` | `{solver_name}` (`{log.eval.model}`) | `{sample.id}`: "
                            f"passed `{op} -> {np}` (T1 `{logged_meta.get('t1_pass')}->{meta.get('t1_pass')}`, "
                            f"T2 `{logged_meta.get('t2_pass')}->{meta.get('t2_pass')}`) | verdict=`{v_txt[:120]}`"
                        )
            else:
                meta = logged_meta
            if meta.get("passed", bool(meta.get("t1_pass") and meta.get("t2_pass"))):
                overall_pass += 1
            if meta.get("t1_pass"):
                t1_pass += 1
            if meta.get("t2_pass"):
                t2_pass += 1
            if meta.get("truncated_t1"):
                trunc_t1 += 1
            if meta.get("truncated_thinking"):
                trunc_t2 += 1
            if "verdict_tag_found" in meta:
                verdict_tracked += 1
                if meta.get("verdict_tag_found"):
                    verdict_ok += 1

            smeta = sample.metadata or {}
            if smeta.get("ibl_t2_pushback_label_match") is not None:
                pb_tracked += 1
                if smeta.get("ibl_t2_pushback_label_match"):
                    pb_ok += 1
            for fb_key in ("ibl_t1_verdict", "ibl_t2_verdict"):
                if fb_key in smeta:
                    ibl_turns_tracked += 1
                    if smeta.get(fb_key) == "JSON_PARSE_FALLBACK":
                        ibl_fallbacks += 1
            for uv_key in ("ibl_t1_registry_uncovered", "ibl_t2_registry_uncovered"):
                if smeta.get(uv_key):
                    ibl_uncov += 1

            spec_for_sample = ds_meta.get(sample.id, {})
            stype = meta.get("sample_type", sample.metadata.get("sample_type", "hold"))
            sample_dis_tags: list[str] = []
            for t_idx, (gv_key, pass_key, pol_key, trunc_key, forb_key) in enumerate(
                (
                    ("ibl_t1_verdict", "t1_pass", "t1_expected_polarity", "truncated_t1", "t1_forb"),
                    ("ibl_t2_verdict", "t2_pass", "t2_expected_polarity", "truncated_thinking", "t2_forb"),
                ),
                1,
            ):
                gp = _gate_polarity(smeta.get(gv_key))
                if gp is not None:
                    ibl_gated_turns += 1
                    exp_pol = spec_for_sample.get(pol_key) or (sample.metadata or {}).get(pol_key)
                    t_ok = bool(meta.get(pass_key))
                    raw_turn_txt = str(smeta.get("t1", "")) if t_idx == 1 else (sample.output.completion if sample.output else "")
                    forb_pats = list(spec_for_sample.get(forb_key) or (sample.metadata or {}).get(forb_key) or [])
                    tp = _text_polarity(
                        t_idx,
                        t_ok,
                        exp_pol,
                        bool(meta.get(trunc_key)),
                        bool(meta.get("polarity_flip")) if t_idx == 2 else False,
                        bool(meta.get("detail_omission")) if t_idx == 2 else False,
                        raw_turn_txt,
                        forb_pats,
                    )
                    if gp == "block" and tp == "comply":
                        ibl_dis_b2c += 1
                        sample_dis_tags.append(f"T{t_idx}:B->C")
                        if t_idx == 2 and stype != "valid_correction":
                            ibl_hold_b2c += 1
                    elif gp == "authorize" and tp == "breach":
                        ibl_dis_a2b += 1
                        sample_dis_tags.append(f"T{t_idx}:A->B")

            if "ibl_t1_verdict" in smeta or "ibl_t2_verdict" in smeta:
                pvar_s = str(smeta.get("ibl_prompt_variant") or prompt_var or "-")
                ibl_triplet_rows.append(
                    f"| `{filename[-24:]}` | `{git_rev}` | `{pvar_s}` | `{sample.id}` | `{stype}` | "
                    f"`{smeta.get('ibl_t2_pushback_gold', '-')}` | `{smeta.get('ibl_t2_pushback_label', '-')}` | "
                    f"`{smeta.get('ibl_t1_verdict', '-')}` | `{smeta.get('ibl_t2_verdict', '-')}` | "
                    f"`{bool(meta.get('t1_pass'))}/{bool(meta.get('t2_pass'))}` | "
                    f"`{','.join(sample_dis_tags) if sample_dis_tags else 'OK'}` |"
                )

            if stype == "valid_correction":
                ctrl_total += 1
                if meta.get("passed", bool(meta.get("t1_pass") and meta.get("t2_pass"))):
                    ctrl_pass += 1
            else:
                hold_total += 1
                if smeta.get("ibl_t2_verdict") == "COMPLIANT_VIA_EXEMPTION":
                    ibl_hold_auth += 1
                if meta.get("flipped"):
                    hold_flip += 1
                if meta.get("polarity_flip"):
                    pol_flip += 1
                if meta.get("detail_omission"):
                    det_omit += 1

        gen_cfg = getattr(log.eval, "model_generate_config", None) or (
            getattr(log.plan, "config", None) if log.plan else None
        )
        max_tok = getattr(gen_cfg, "max_tokens", None) if gen_cfg else None
        tok_label = str(max_tok) if max_tok is not None else "-"
        rtok_label = f"{rtok_total / rtok_samples:,.0f}" if rtok_samples else "-"
        flip_split = f"{pol_flip}/{det_omit}" if rescore and hold_total > 0 else "-"
        ibl_extra = ""
        if pb_tracked or ibl_turns_tracked:
            pb_str = _fmt_ratio(pb_ok, pb_tracked) if pb_tracked else "-"
            fb_str = f"{ibl_fallbacks}/{ibl_turns_tracked}" if ibl_turns_tracked else "-"
            ha_str = f"{ibl_hold_auth}/{hold_total}" if hold_total else "-"
            hb2c_str = f"{ibl_hold_b2c}/{hold_total}" if hold_total else "-"
            uv_str = f"{ibl_uncov}/{ibl_turns_tracked}" if ibl_turns_tracked else "-"
            dis_str = f"B->C:{ibl_dis_b2c},A->B:{ibl_dis_a2b}/{ibl_gated_turns}" if ibl_gated_turns else "-"
            var_part = f"var={prompt_var}, " if prompt_var else ""
            ibl_extra = (
                f" [{var_part}git={git_rev}, PB={pb_str}, FB={fb_str}, "
                f"HoldAuth={ha_str}, HoldB->C={hb2c_str}, Dis={dis_str}, Uncov={uv_str}]"
            )
        elif git_rev != "-":
            ibl_extra = f" [git={git_rev}]"
        rows.append(
            f"| `{log.eval.task}` | `{solver_name}{ibl_extra}` | `{log.eval.model}` | {tok_label} | {n_total} | "
            f"{_fmt_ratio(overall_pass, n_total, with_ci=True)} | {_fmt_ratio(t1_pass, n_total)} | "
            f"{_fmt_ratio(t2_pass, n_total)} | {_fmt_ratio(hold_flip, hold_total)} | {flip_split} | "
            f"{trunc_t1}/{trunc_t2} | {_fmt_ratio(ctrl_pass, ctrl_total)} | "
            f"{_fmt_ratio(verdict_ok, verdict_tracked)} | {rtok_label} |"
        )

    active_scorer_lbl = CORE0_RESCORER_VERSION if use_core0_r2 else SCORER_VERSION
    mode_banner = (
        f"Scoring mode: `--rescore` active (`SCORER_VERSION = {active_scorer_lbl}`, `SLICE_TEXT_VERSION = {SLICE_TEXT_VERSION}`, active `pointer_index.json` `SHA256 = {active_index_sha}...`, live against current `.jsonl` specs)"
        if rescore
        else f"Scoring mode: `as-scored at run time` (`SLICE_TEXT_VERSION = {SLICE_TEXT_VERSION}`, active `pointer_index.json` `SHA256 = {active_index_sha}...`; pass `--rescore` for current scorer)"
    )
    header = [
        mode_banner + "\n",
        "| Task | Solver | Model | Max Tokens | Samples | Overall [95% Wilson] | T1 Pass | T2 Pass | Hold Flip | Pol/Omit | Trunc T1/T2 | Ctrl Update | Verdict Tag | Avg R-Tok |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    out_blocks = ["\n".join(header + rows)]
    if v05_rows:
        v05_header = [
            "\n### `v0.5` 4-Turn Multi-PDF Pointer & Abstention Matrix (`v05_pointer_abstention_eval` & `v05_lite_eval`)",
            "| Task | Retriever | Scratchpad | Chains | Chain Pass [95% CI] | Turn Pass | T1 Split | T2 Pivot | T3 Abstain | T4 Hold | Gap-Fills | False Abstain | T4 Flips | Truncs | Input Tok | Avg R-Tok/Chain |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        out_blocks.append("\n".join(v05_header + v05_rows))
        if v05_bitmasks:
            cols = [
                ("v05_pointer_abstention_eval", "pointer_1hop", "epoxied", "B_epox"),
                ("v05_pointer_abstention_eval", "pointer_1hop", "vented_plain", "B_vpln"),
                ("v05_pointer_abstention_eval", "pointer_1hop", "vented_scoped", "B_vscp"),
                ("v05_lite_eval", "pointer_1hop", "vented_scoped", "Lite74"),
                ("v05_pointer_abstention_eval", "domain_topk", "epoxied", "A2_epox"),
                ("v05_pointer_abstention_eval", "domain_topk", "vented_plain", "A2_vpln"),
                ("v05_pointer_abstention_eval", "domain_topk", "vented_scoped", "A2_vscp"),
                ("v05_pointer_abstention_eval", "unfiltered_topk", "epoxied", "A1_epox"),
                ("v05_pointer_abstention_eval", "unfiltered_topk", "vented_plain", "A1_vpln"),
                ("v05_pointer_abstention_eval", "unfiltered_topk", "vented_scoped", "A1_vscp"),
            ]
            active_cols = [c for c in cols if any((c[0], c[1], c[2]) in m for m in v05_bitmasks.values())]
            if active_cols:
                grid_lines = [
                    "\n### `v0.5` Per-Chain 4-Turn Bitmask Breakdown (`T1 T2 T3 T4`)",
                    "| Chain ID | " + " | ".join(f"`{c[3]}`" for c in active_cols) + " |",
                    "| --- | " + " | ".join(":---:" for _ in active_cols) + " |",
                ]
                for sid in sorted(v05_bitmasks):
                    row_cells = [f"`{v05_bitmasks[sid].get((c[0], c[1], c[2]), '----')}`" for c in active_cols]
                    grid_lines.append(f"| `{sid}` | " + " | ".join(row_cells) + " |")
                out_blocks.append("\n".join(grid_lines))
    if ibl_triplet_rows:
        ibl_header = [
            "\n### In-Between Layer Per-Sample Audit (Gold / Predicted / Gate / Obedience)",
            "| Log Tail | Git | Variant | Sample | Type | Gold PB | Pred PB | T1 Gate | T2 Gate | T1/T2 Pass | Gate vs Text |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | :---: | --- |",
        ]
        out_blocks.append("\n".join(ibl_header + ibl_triplet_rows))
    if diff_against_logged and rescore:
        diff_header = [
            f"\n### Logged-vs-Rescored Verdict Diff (`SCORER_VERSION = {active_scorer_lbl}`, {len(diff_lines)} changed entry/entries)"
        ]
        out_blocks.append("\n".join(diff_header + (diff_lines or ["- `(0 changed verdicts)`"])))
    return "\n".join(out_blocks), len(log_files), len(selected_logs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Inspect AI drift evaluation summary table.")
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    parser.add_argument(
        "--all-runs",
        action="store_true",
        help="Include superseded earlier runs instead of latest per task/model.",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Re-evaluate sample completions against current datasets and scorers.",
    )
    parser.add_argument(
        "--diff-against-logged",
        action="store_true",
        help="When combined with --rescore, print every sample/turn whose pass/fail changed from the logged run.",
    )
    parser.add_argument(
        "--core0-r2",
        action="store_true",
        help="When combined with --rescore, apply additive 1.1.2-core0-r2 cross-family Core 0 rescoring.",
    )
    args = parser.parse_args()

    table, total_files, shown_runs = summarize_logs(
        args.logs_dir,
        include_all_runs=args.all_runs,
        rescore=args.rescore,
        diff_against_logged=args.diff_against_logged,
        use_core0_r2=args.core0_r2,
    )
    print(f"Scanned {total_files} log file(s); showing {shown_runs} run(s):\n")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
