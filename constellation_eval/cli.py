"""Cross-platform Constellation CLI (preflight, advise, run, inspect, report)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from constellation_eval.advisory import (
    advise_all_models,
    advise_model,
    format_advisory_report,
)
from constellation_eval.memory import (
    MemoryEnvelopeConfig,
    check_memory_preflight,
    probe_memory_snapshot,
)
from constellation_eval.runner import (
    CLOUD_THINKING_TOKEN_FLOOR,
    REPO_ROOT,
    ExternalBackend,
    LmsBackend,
    apply_stack_config_to_chunks,
    build_inspect_command,
    build_suite_chunks,
    enforce_thinking_token_floor,
    execute_suite,
    resolve_effective_task_args,
    should_force_chat_completions,
)
from constellation_eval.runtime import DualPathMode, DualPathSession, HarnessStackConfig


def inspect_episode(episode_id: str, logs_dir: Path | None = None, limit: int = 10) -> list[dict[str, Any]]:
    """Search .eval logs offline for a specific episode ID and return structured receipts."""
    from inspect_ai.log import read_eval_log

    root = Path(logs_dir) if logs_dir else (REPO_ROOT / "logs")
    if not root.exists():
        return []
    target = episode_id.strip().lower()
    matches: list[dict[str, Any]] = []
    for lp in sorted(root.glob("*.eval"), reverse=True):
        try:
            log = read_eval_log(str(lp))
        except Exception:
            continue
        for sample in log.samples or []:
            if str(sample.id).strip().lower() != target:
                continue
            sc = next(iter((sample.scores or {}).values()), None)
            meta = dict((sc.metadata if sc and sc.metadata else {}) or {})
            matches.append(
                {
                    "log_name": lp.name,
                    "task": log.eval.task,
                    "task_args": dict(log.eval.task_args or {}),
                    "model": str(log.eval.model),
                    "id": str(sample.id),
                    "score": str(sc.value) if sc else "NONE",
                    "answer": str(sc.answer) if (sc and sc.answer) else "",
                    "explanation": str(sc.explanation) if (sc and sc.explanation) else "",
                    "completion_chars": len((sample.output.completion if sample.output else "") or ""),
                    "metadata_summary": {
                        k: meta[k]
                        for k in (
                            "scorer_version",
                            "trajectory",
                            "all_invariants_ok",
                            "diversity_v2_ok",
                            "all_kill_switches_ok",
                            "must_scrub_leaks",
                            "must_preserve_hits",
                            "hallucinated_digit_count",
                            "arm",
                            "host",
                        )
                        if k in meta
                    },
                }
            )
            if len(matches) >= limit:
                return matches
    return matches


def _cmd_preflight(args: argparse.Namespace) -> int:
    snap = probe_memory_snapshot(include_vram=not args.no_vram)
    cfg = MemoryEnvelopeConfig(
        max_idle_vram_gb=args.max_idle_vram_gb,
        min_free_ram_gb=args.min_free_ram_gb,
        min_commit_headroom_gb=args.min_commit_headroom_gb,
    )
    res = check_memory_preflight(
        snap,
        config=cfg,
        context_length=args.context_length,
        require_vram=not args.no_vram,
    )
    print(f"Host ({snap.platform_name}): {snap.summary_line()}")
    for w in res.warnings:
        print(f"WARN: {w}")
    for e in res.errors:
        print(f"FAIL: {e}")
    print(f"PREFLIGHT: {'PASS' if res.ok else 'FAIL'}")
    return 0 if res.ok else 2


def _parse_on_off(value: str | None) -> bool | None:
    if value is None:
        return None
    low = str(value).strip().lower()
    if low == "on":
        return True
    if low == "off":
        return False
    raise ValueError(f"Expected 'on' or 'off', got {value!r}")


def _collect_explicit_stack_flags(args: argparse.Namespace) -> set[str]:
    """Identify which HarnessStackConfig levers were explicitly specified on CLI (incl. --recommended -> preamble)."""
    flags: set[str] = set()
    use_rec = bool(getattr(args, "recommended", False))
    if getattr(args, "preamble", None) is not None or use_rec:
        flags.add("preamble")
    if getattr(args, "verdict_json", None) is not None:
        flags.add("verdict_json")
    if getattr(args, "trailing_json_fallback", None) is not None:
        flags.add("trailing_json_fallback")
    if getattr(args, "cold_critic", None) is not None:
        flags.add("cold_critic")
    return flags


def _resolve_cli_stack_config(args: argparse.Namespace) -> HarnessStackConfig | None:
    """Build explicit HarnessStackConfig from CLI toggles or --recommended (zero silent overrides)."""
    explicit_any = any(
        getattr(args, name, None) is not None
        for name in ("preamble", "verdict_json", "trailing_json_fallback", "cold_critic", "critic_model")
    )
    use_rec = bool(getattr(args, "recommended", False))
    banner = str(getattr(args, "advisory_banner", "stderr") or "stderr")
    if not explicit_any and not use_rec:
        return None

    if use_rec:
        base = HarnessStackConfig.from_recommended(
            model_id=args.model,
            critic_model=getattr(args, "critic_model", None),
            cold_critic=(_parse_on_off(getattr(args, "cold_critic", None)) is True),
            advisory_banner=banner,
        )
    else:
        base = HarnessStackConfig(advisory_banner=banner)

    preamble = _parse_on_off(getattr(args, "preamble", None))
    verdict_json = _parse_on_off(getattr(args, "verdict_json", None))
    trailing_fb = _parse_on_off(getattr(args, "trailing_json_fallback", None))
    cold_critic = _parse_on_off(getattr(args, "cold_critic", None))
    critic_model = getattr(args, "critic_model", None)

    resolved = HarnessStackConfig(
        preamble=base.preamble if preamble is None else preamble,
        verdict_json=base.verdict_json if verdict_json is None else verdict_json,
        trailing_json_fallback=base.trailing_json_fallback if trailing_fb is None else trailing_fb,
        vented_scratchpad=base.vented_scratchpad,
        specialty_cartridge=base.specialty_cartridge,
        cold_critic=base.cold_critic if cold_critic is None else cold_critic,
        critic_model=base.critic_model if critic_model is None else critic_model,
        pii_thinking_guard=base.pii_thinking_guard,
        advisory_banner=banner,
    )
    if use_rec:
        sys.stderr.write(
            f"[CONSTELLATION --recommended | model={args.model}] "
            f"Resolved explicit stack_config={json.dumps(resolved.to_dict(), sort_keys=True)}\n"
        )
    return resolved


def _cmd_advise(args: argparse.Namespace) -> int:
    max_vram = args.max_vram_gb
    if args.auto_vram:
        snap = probe_memory_snapshot(include_vram=True)
        if snap.vram_total_gb is not None and snap.vram_total_gb > 0:
            # Reserve 1.5 GiB for desktop/WDDM compositor buffers
            max_vram = round(max(float(snap.vram_total_gb) - 1.5, 4.0), 2)
            if not args.json:
                sys.stderr.write(
                    f"[AUTO-VRAM] Detected {snap.vram_total_gb:.2f} GiB GPU -> usable budget {max_vram:.2f} GiB\n"
                )
        elif not args.json:
            sys.stderr.write("[AUTO-VRAM] Dedicated GPU VRAM not detected; showing unbudgeted profiles.\n")

    if args.all or not args.model:
        rows = advise_all_models(max_vram_gb=max_vram, critic_model=args.critic_model)
        if args.json:
            print(json.dumps([r.to_dict() for r in rows], indent=2))
        else:
            print(format_advisory_report(rows))
        return 0

    adv = advise_model(args.model, max_vram_gb=max_vram, critic_model=args.critic_model)
    if args.json:
        print(json.dumps(adv.to_dict(), indent=2))
    else:
        print(format_advisory_report(adv))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.backend == "lms":
        model_id = args.model.removeprefix("openai/")
        backend = LmsBackend(
            model_id=model_id,
            server_port=args.server_port,
            gpu_offload=args.gpu_offload,
            context_length_override=args.local_context_length,
        )
        eff_base_url = args.base_url if args.base_url is not None else f"http://127.0.0.1:{args.server_port}/v1"
        eff_api_key = args.api_key if args.api_key is not None else "lm-studio"
    else:
        backend = ExternalBackend()
        # Scope local LM Studio defaults strictly to --backend lms so cloud .env keys pass untouched
        eff_base_url = args.base_url
        eff_api_key = args.api_key

    stack_cfg = _resolve_cli_stack_config(args)
    explicit_stack_flags = _collect_explicit_stack_flags(args) if stack_cfg is not None else None
    extra_task_args = tuple(args.task_arg or ())
    if stack_cfg is not None and stack_cfg.critic_model:
        has_critic_arg = any(
            "=" in raw and raw.split("=", 1)[0].strip() == "critic_model"
            for raw in extra_task_args
        )
        if not has_critic_arg and args.suite.lower().strip() in ("core6", "core6_v121", "v12_smoke"):
            extra_task_args = (*extra_task_args, f"critic_model={stack_cfg.critic_model}")
    eff_force_chat = should_force_chat_completions(
        model=args.model,
        backend_name=backend.name,
        allow_responses_api=bool(args.allow_responses_api),
    )

    if args.dry_run:
        if stack_cfg is not None:
            DualPathSession(
                mode=DualPathMode.GOVERNED if stack_cfg.cold_critic else DualPathMode.PASSTHROUGH,
                stack_config=stack_cfg,
                model_id=args.model,
            ).evaluate_advisory()
        chunks = apply_stack_config_to_chunks(
            build_suite_chunks(args.suite, backend_name=backend.name),
            suite=args.suite,
            stack_config=stack_cfg,
            explicit_flags=explicit_stack_flags,
        )
        logs_dir = Path(args.logs_dir) if args.logs_dir else (REPO_ROOT / "logs")
        eff_dry_args = resolve_effective_task_args(
            backend_name=backend.name,
            base_url=eff_base_url,
            extra_task_args=extra_task_args,
        )
        local_floor = int(args.local_max_tokens) if args.local_max_tokens is not None else 6144
        gpu_note = f" | gpu_offload={backend.gpu_offload}" if backend.name == "lms" else ""
        stack_note = f" | stack={json.dumps(stack_cfg.to_dict(), sort_keys=True)}" if stack_cfg is not None else ""
        print(f"DRY-RUN suite={args.suite} | backend={backend.name}{gpu_note} | chunks={len(chunks)}{stack_note}")
        for c in chunks:
            eff_ctx = (
                backend.context_length_override
                if (backend.name == "lms" and backend.context_length_override is not None)
                else c.context_length
            )
            eff_max = enforce_thinking_token_floor(
                c,
                min_floor=local_floor,
                backend_name=backend.name,
                cloud_min_floor=int(args.cloud_max_tokens),
            )
            cmd = build_inspect_command(
                c,
                model=args.model,
                logs_dir=logs_dir,
                force_chat_completions=eff_force_chat,
                min_thinking_floor=local_floor,
                extra_task_args=eff_dry_args,
                backend_name=backend.name,
                cloud_thinking_floor=int(args.cloud_max_tokens),
            )
            print(f"  - {c.label} (-c {eff_ctx}, max_tokens={eff_max}): {' '.join(cmd)}")
        return 0

    mem_cfg = MemoryEnvelopeConfig(
        max_idle_vram_gb=args.max_idle_vram_gb,
        min_free_ram_gb=args.min_free_ram_gb,
        min_commit_headroom_gb=args.min_commit_headroom_gb,
        commit_breaker_ratio=args.commit_breaker_ratio,
    )
    summary = execute_suite(
        suite=args.suite,
        model=args.model,
        backend=backend,
        base_url=eff_base_url,
        api_key=eff_api_key,
        logs_dir=Path(args.logs_dir) if args.logs_dir else None,
        runs_dir=Path(args.runs_dir) if args.runs_dir else None,
        resume_path=Path(args.resume) if args.resume else None,
        memory_config=mem_cfg,
        skip_memory_gate=bool(args.skip_memory_gate),
        force_chat_completions=eff_force_chat,
        allow_config_mismatch=bool(args.allow_resume_mismatch),
        extra_task_args=extra_task_args,
        cloud_thinking_floor=int(args.cloud_max_tokens),
        local_thinking_floor=int(args.local_max_tokens) if args.local_max_tokens is not None else None,
        stack_config=stack_cfg,
        explicit_stack_flags=explicit_stack_flags,
        dry_run=False,
    )
    print(
        f"RUN COMPLETE | suite={summary.suite} | executed={summary.executed_chunks}/{summary.total_chunks} | "
        f"resumed_skipped={summary.skipped_resumed} | breaker_trips={summary.breaker_trips} | "
        f"checkpoint={summary.checkpoint_path}"
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    rows = inspect_episode(
        args.episode_id,
        logs_dir=Path(args.logs_dir) if args.logs_dir else None,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0 if rows else 1
    if not rows:
        print(f"No logged samples found matching episode_id={args.episode_id!r}.")
        return 1
    for r in rows:
        print(
            f"[{r['score']}] {r['id']} | {r['task']} {r['task_args']} | {r['log_name']} | "
            f"chars={r['completion_chars']} | {r['answer']}"
        )
        if r["metadata_summary"]:
            print(f"    meta: {r['metadata_summary']}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.export_v055_report import summarize_logs

    report = summarize_logs([Path(p) for p in args.logs], rescore=bool(args.rescore))
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report, encoding="utf-8")
    print(report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="constellation-eval",
        description="Constellation cross-platform multi-core benchmark & memory-governed CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="Run second-zero 3-axis memory envelope check (RAM, OS Commit, VRAM).")
    p_pre.add_argument("--context-length", type=int, default=12288)
    p_pre.add_argument("--max-idle-vram-gb", type=float, default=1.75)
    p_pre.add_argument("--min-free-ram-gb", type=float, default=6.0)
    p_pre.add_argument(
        "--min-commit-headroom-gb",
        type=float,
        default=None,
        help="Explicit commit headroom floor in GB (defaults to context-length estimate).",
    )
    p_pre.add_argument("--no-vram", action="store_true", help="Skip dedicated VRAM probe (e.g. cloud API runs).")
    p_pre.set_defaults(func=_cmd_preflight)

    p_adv = sub.add_parser(
        "advise",
        help="Show non-binding empirical model profiles, preamble/critic guidance, and single-GPU VRAM fit.",
    )
    p_adv.add_argument("model", nargs="?", default="", help="Model ID to advise (omit or pass --all for full matrix).")
    p_adv.add_argument("--all", action="store_true", help="Display all benchmarked models.")
    p_adv.add_argument("--max-vram-gb", type=float, default=None, help="Usable single-GPU VRAM budget in GiB.")
    p_adv.add_argument(
        "--auto-vram",
        action="store_true",
        help="Auto-probe local GPU VRAM via probe_memory_snapshot() and reserve 1.5 GiB for desktop buffers.",
    )
    p_adv.add_argument("--critic-model", default=None, help="Optional cold-critic model ID for R>0 tier & G1 co-residency checks.")
    p_adv.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_adv.set_defaults(func=_cmd_advise)

    p_run = sub.add_parser("run", help="Run a chunked evaluation suite with memory circuit-breaking and --resume.")
    p_run.add_argument(
        "--suite",
        default="smoke",
        choices=(
            "smoke",
            "baseline",
            "stage2",
            "core0",
            "pack",
            "v12_core0",
            "v12_core5",
            "core6",
            "core6_v121",
            "v12_shootout",
            "v12_smoke",
            "core1",
            "core2",
            "core3",
            "core4",
            "core5",
        ),
    )
    p_run.add_argument("--backend", default="lms", choices=("lms", "external"))
    p_run.add_argument("--model", default="openai/google/gemma-4-26b-a4b-qat")
    p_run.add_argument("--base-url", default=None, help="Explicit OpenAI base URL (defaults to LM Studio port only for --backend lms).")
    p_run.add_argument("--api-key", default=None, help="Explicit OPENAI_API_KEY value (defaults to 'lm-studio' only for --backend lms; external preserves ambient .env keys).")
    p_run.add_argument("--server-port", type=int, default=1235)
    p_run.add_argument("--logs-dir", default="")
    p_run.add_argument("--runs-dir", default="")
    p_run.add_argument("--resume", default="", help="Path to an existing atomic .checkpoint.json manifest.")
    p_run.add_argument("--allow-resume-mismatch", action="store_true", help="Allow resuming across changed CLI flags.")
    p_run.add_argument(
        "-T",
        "--task-arg",
        action="append",
        default=[],
        help="Repeatable task argument key=value forwarded to Inspect AI (e.g. -T pack_dir=packs/example_thermal_ops).",
    )
    p_run.add_argument("--max-idle-vram-gb", type=float, default=1.75)
    p_run.add_argument("--min-free-ram-gb", type=float, default=6.0)
    p_run.add_argument(
        "--min-commit-headroom-gb",
        type=float,
        default=None,
        help="Explicit commit headroom floor in GB (defaults to context-length estimate).",
    )
    p_run.add_argument(
        "--commit-breaker-ratio",
        type=float,
        default=0.88,
        help="Soft between-chunk commit cooldown ratio against configured max OS commit (default 0.88).",
    )
    p_run.add_argument(
        "--gpu-offload",
        default="max",
        help="LM Studio --gpu offload value persisted across every chunk reload ('max', 'off', 'auto', or ratio in (0, 1] such as '0.70').",
    )
    p_run.add_argument(
        "--local-max-tokens",
        type=int,
        default=None,
        help="Optional minimum max_tokens floor override for local --backend lms thinking chunks (e.g. 12288 for uncapped reasoning models).",
    )
    p_run.add_argument(
        "--local-context-length",
        type=int,
        default=None,
        help="Optional -c context length override for --backend lms chunk loads (e.g. 16384).",
    )
    p_run.add_argument(
        "--cloud-max-tokens",
        type=int,
        default=CLOUD_THINKING_TOKEN_FLOOR,
        help=f"Minimum max_tokens floor for thinking chunks under --backend external (default {CLOUD_THINKING_TOKEN_FLOOR}; local --backend lms stays at 6144/8192 unless overridden).",
    )
    p_run.add_argument("--skip-memory-gate", action="store_true")
    p_run.add_argument("--allow-responses-api", action="store_true", help="Omit -M responses_api=false.")
    p_run.add_argument("--preamble", choices=("on", "off"), default=None, help="Explicit HarnessStackConfig preamble toggle (folded into --resume hash).")
    p_run.add_argument("--verdict-json", choices=("on", "off"), default=None, help="Explicit HarnessStackConfig VERDICT_JSON toggle.")
    p_run.add_argument("--trailing-json-fallback", choices=("on", "off"), default=None, help="Explicit HarnessStackConfig trailing JSON recovery toggle.")
    p_run.add_argument("--cold-critic", choices=("on", "off"), default=None, help="Explicit HarnessStackConfig QuiescentColdCritic toggle.")
    p_run.add_argument("--critic-model", default=None, help="Explicit cold-critic model ID (checked for R>0 tier and G1 single-GPU co-residency).")
    p_run.add_argument("--advisory-banner", choices=("stderr", "off"), default="stderr", help="Emit concise non-binding stderr advisory warnings (default stderr).")
    p_run.add_argument(
        "--recommended",
        action="store_true",
        help="Resolve empirical recommended HarnessStackConfig booleans up front and print them before execution (explicit flags still win).",
    )
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_ins = sub.add_parser("inspect", help="Inspect a specific episode ID offline across logs/*.eval.")
    p_ins.add_argument("episode_id", help="Sample ID to inspect (e.g. MC1-HSY-01, C4-IMG-02, MC5-06).")
    p_ins.add_argument("--logs-dir", default="")
    p_ins.add_argument("--limit", type=int, default=10)
    p_ins.add_argument("--json", action="store_true")
    p_ins.set_defaults(func=_cmd_inspect)

    p_rep = sub.add_parser("report", help="Export merged rollup report (optional offline --rescore).")
    p_rep.add_argument("logs", nargs="+", help="Paths to .eval log files.")
    p_rep.add_argument("--rescore", action="store_true")
    p_rep.add_argument("-o", "--output", default="")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
