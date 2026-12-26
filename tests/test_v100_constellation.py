"""Offline unit tests for Constellation v1.0.0 (A5.4 memory governance, checkpointing, CLI, runtime)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from constellation_eval import (
    CommitCircuitBreaker,
    DualPathMode,
    DualPathSession,
    EpisodeCheckpointStore,
    ExchangeRecord,
    MemoryEnvelopeConfig,
    MemorySnapshot,
    PiiThinkingPolicy,
    QuiescentColdCritic,
    VentedScratchpad,
    __version__,
    check_memory_preflight,
    parse_windows_paging_files,
    probe_memory_snapshot,
)
from constellation_eval.cli import build_parser, inspect_episode
from constellation_eval.runner import (
    ChunkSpec,
    ExternalBackend,
    build_inspect_command,
    build_suite_chunks,
    enforce_thinking_token_floor,
    execute_suite,
    resolve_inspect_executable,
)
from src.in_between_layer import RuleVersionRecord, SideRegister


class TestMemoryGovernance(unittest.TestCase):
    def test_preflight_blocks_low_commit_headroom_and_high_vram(self) -> None:
        cfg = MemoryEnvelopeConfig(max_idle_vram_gb=1.75, min_free_ram_gb=6.0, min_commit_headroom_gb=21.0)
        # Healthy rig passes
        healthy = MemorySnapshot(
            platform_name="Windows",
            ram_total_gb=31.66,
            ram_used_gb=11.0,
            ram_free_gb=20.66,
            commit_total_gb=48.0,
            commit_used_gb=20.0,
            commit_free_gb=28.0,
            vram_used_gb=1.40,
            vram_total_gb=16.0,
        )
        res_ok = check_memory_preflight(healthy, config=cfg, context_length=12288, require_vram=True)
        self.assertTrue(res_ok.ok, res_ok.errors)

        # Small 4 GB pagefile rig (commit_free = 14 GB < 21 GB) + busy GPU (4.2 GB > 1.75 GB) fails fast at second zero
        tight = MemorySnapshot(
            platform_name="Windows",
            ram_total_gb=32.0,
            ram_used_gb=27.0,
            ram_free_gb=5.0,
            commit_total_gb=36.0,
            commit_used_gb=22.0,
            commit_free_gb=14.0,
            vram_used_gb=4.20,
            vram_total_gb=16.0,
        )
        res_fail = check_memory_preflight(tight, config=cfg, context_length=12288, require_vram=True)
        self.assertFalse(res_fail.ok)
        self.assertEqual(len(res_fail.errors), 3)

    def test_commit_circuit_breaker_trips_at_threshold(self) -> None:
        cfg = MemoryEnvelopeConfig(commit_breaker_ratio=0.88)
        breaker = CommitCircuitBreaker(config=cfg)
        low_snap = MemorySnapshot("Windows", commit_total_gb=48.0, commit_used_gb=38.0, commit_free_gb=10.0)
        tripped1, _, _ = breaker.evaluate("chunk1", snapshot=low_snap)
        self.assertFalse(tripped1)
        self.assertEqual(breaker.trip_count, 0)

        high_snap = MemorySnapshot("Windows", commit_total_gb=48.0, commit_used_gb=44.0, commit_free_gb=4.0)
        tripped2, msg2, _ = breaker.evaluate("chunk2", snapshot=high_snap)
        self.assertTrue(tripped2)
        self.assertIn("COMMIT_CIRCUIT_BREAKER_TRIPPED", msg2)
        self.assertEqual(breaker.trip_count, 1)
        self.assertAlmostEqual(breaker.peak_commit_gb, 44.0, places=2)

    def test_live_host_probe_returns_snapshot(self) -> None:
        snap = probe_memory_snapshot(include_vram=False)
        self.assertTrue(bool(snap.platform_name))
        self.assertIn("RAM=", snap.summary_line())

    def test_preflight_honors_explicit_overrides_and_windows_pagingfiles_ceiling(self) -> None:
        # [MG-C #1] Bounded min/max Windows pagefile (c:\pagefile.sys 7000 16000) -> 31.66 + 15.625 = 47.285 -> 47.28 GB
        max_com, is_dyn = parse_windows_paging_files([r"c:\pagefile.sys 7000 16000"], ram_total_gb=31.66)
        self.assertFalse(is_dyn)
        self.assertAlmostEqual(max_com or 0.0, 47.28, places=2)

        # Clean idle launch (23.44 / 38.49 GB allocated, 47.29 GB configured max -> 23.85 GB eff_free >= 21.0 GB) PASSES
        idle_win = MemorySnapshot(
            platform_name="Windows",
            ram_total_gb=31.66,
            ram_used_gb=12.0,
            ram_free_gb=19.66,
            commit_total_gb=38.49,
            commit_used_gb=23.44,
            commit_free_gb=15.05,
            commit_max_gb=47.29,
            vram_used_gb=1.40,
            vram_total_gb=16.0,
        )
        self.assertTrue(check_memory_preflight(idle_win, context_length=12288).ok)
        self.assertIn("max=47.29GB", idle_win.summary_line())

        # Circuit breaker evaluates against 47.29 GB max (35 GB = 74% -> NO premature trip; 42.5 GB = 89.9% -> TRIPS)
        breaker = CommitCircuitBreaker(MemoryEnvelopeConfig(commit_breaker_ratio=0.88))
        snap_35 = MemorySnapshot("Windows", commit_total_gb=38.49, commit_used_gb=35.0, commit_free_gb=3.49, commit_max_gb=47.29)
        self.assertFalse(breaker.evaluate("mid", snapshot=snap_35)[0])
        snap_425 = MemorySnapshot("Windows", commit_total_gb=44.0, commit_used_gb=42.5, commit_free_gb=1.5, commit_max_gb=47.29)
        self.assertTrue(breaker.evaluate("peak", snapshot=snap_425)[0])

        # [P1-1] Explicit min_commit_headroom_gb override honored in BOTH directions (lower at -c 12288 & higher at -c 8192)
        tight_com = MemorySnapshot(
            platform_name="Windows",
            ram_total_gb=31.66,
            ram_used_gb=17.0,
            ram_free_gb=14.66,
            commit_total_gb=38.49,
            commit_used_gb=28.59,
            commit_free_gb=9.90,
            commit_max_gb=38.49,
        )
        res_low_override = check_memory_preflight(
            tight_com,
            config=MemoryEnvelopeConfig(min_commit_headroom_gb=5.0),
            context_length=12288,
            require_vram=False,
        )
        self.assertTrue(res_low_override.ok, res_low_override.errors)

        res_high_override = check_memory_preflight(
            idle_win,
            config=MemoryEnvelopeConfig(min_commit_headroom_gb=25.0),
            context_length=8192,
            require_vram=False,
        )
        self.assertFalse(res_high_override.ok)
        self.assertIn("required 25.00 GB", res_high_override.errors[0])

        # System-managed dynamic pagefile ('?:\pagefile.sys' / '0 0') sets is_dynamic=True
        dyn_com, dyn_flag = parse_windows_paging_files([r"?:\pagefile.sys"], ram_total_gb=32.0, disk_free_gb_fn=lambda _: 120.0)
        self.assertTrue(dyn_flag)
        self.assertGreater(dyn_com or 0.0, 48.0)


class TestCheckpointAndRunner(unittest.TestCase):
    def test_atomic_checkpoint_resume_and_stale_log_recheck(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt_file = root / "run.checkpoint.json"
            fake_log = root / "chunk1.eval"
            fake_log.write_bytes(b"sealed-eval-stub")

            store = EpisodeCheckpointStore(ckpt_file, run_meta={"suite": "smoke"})
            self.assertFalse(store.is_chunk_done("SMOKE-CORE1-A3"))
            store.record_chunk_success("SMOKE-CORE1-A3", fake_log, elapsed_s=12.4, episode_ids=["MC1-01"], peak_commit_gb=39.2)
            # Atomic write leaves no stray .tmp file behind
            self.assertFalse(ckpt_file.with_suffix(".json.tmp").exists())

            reloaded = EpisodeCheckpointStore(ckpt_file)
            self.assertTrue(reloaded.is_chunk_done("SMOKE-CORE1-A3"))
            self.assertEqual(reloaded.state["completed_episode_ids"], ["MC1-01"])

            # Removing the sealed log invalidates completion so --resume re-runs cleanly
            fake_log.unlink()
            self.assertFalse(reloaded.is_chunk_done("SMOKE-CORE1-A3", verify_log_exists=True))

            # [P2-1] Empty log_path MUST fail closed when verify_log_exists=True
            reloaded.record_chunk_success("EMPTY-LOG-CHUNK", None, elapsed_s=1.0)
            self.assertFalse(reloaded.is_chunk_done("EMPTY-LOG-CHUNK", verify_log_exists=True))
            self.assertTrue(reloaded.is_chunk_done("EMPTY-LOG-CHUNK", verify_log_exists=False))

    def test_runner_plans_thinking_floor_and_idempotent_resume(self) -> None:
        self.assertTrue(__version__.startswith("1."))
        self.assertEqual(len(build_suite_chunks("smoke")), 5)
        self.assertEqual(len(build_suite_chunks("baseline")), 31)
        self.assertEqual(len(build_suite_chunks("stage2")), 10)

        # Thinking chunks must never drop below 6144 tokens (~4,101 local Gemma 4 <thought> cap)
        c_low = ChunkSpec("T", "src/tasks.py@vault_ops_ingestion_eval", (), 8192, 3072, thinking_enabled=True)
        self.assertEqual(enforce_thinking_token_floor(c_low), 6144)
        c_nothink = ChunkSpec("NT", "src/tasks.py@skill_router_eval", (), 4096, 2048, thinking_enabled=False)
        self.assertEqual(enforce_thinking_token_floor(c_nothink), 2048)

        cmd = build_inspect_command(c_low, model="openai/test", logs_dir=Path("logs"), force_chat_completions=True)
        self.assertIn("-M", cmd)
        self.assertIn("responses_api=false", cmd)
        self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "6144")

        # Execute mocked smoke suite twice with --resume and verify 2nd run skips all 5 chunks
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            logs_dir = root / "logs"
            runs_dir = root / "runs"
            ckpt = runs_dir / "smoke.checkpoint.json"
            calls: list[str] = []

            def fake_exec(cmd_list: list[str], env: dict[str, str], chunk: ChunkSpec) -> int:
                calls.append(chunk.label)
                (logs_dir / f"{len(calls):02d}_{chunk.label}.eval").write_text("ok", encoding="utf-8")
                return 0

            summary1 = execute_suite(
                suite="smoke",
                model="openai/mock",
                backend=ExternalBackend(),
                logs_dir=logs_dir,
                runs_dir=runs_dir,
                resume_path=ckpt,
                skip_memory_gate=True,
                exec_fn=fake_exec,
            )
            self.assertEqual(summary1.executed_chunks, 5)
            self.assertEqual(summary1.skipped_resumed, 0)

            summary2 = execute_suite(
                suite="smoke",
                model="openai/mock",
                backend=ExternalBackend(),
                logs_dir=logs_dir,
                runs_dir=runs_dir,
                resume_path=ckpt,
                skip_memory_gate=True,
                exec_fn=fake_exec,
            )
            self.assertEqual(summary2.executed_chunks, 0)
            self.assertEqual(summary2.skipped_resumed, 5)
            self.assertEqual(len(calls), 5)

            # [MG-C #2] Resuming with mismatched model/suite/flags MUST raise ValueError unless explicitly allowed
            with self.assertRaises(ValueError):
                execute_suite(
                    suite="smoke",
                    model="openai/different-model",
                    backend=ExternalBackend(),
                    logs_dir=logs_dir,
                    runs_dir=runs_dir,
                    resume_path=ckpt,
                    skip_memory_gate=True,
                    exec_fn=fake_exec,
                )

            # [P2-1] Sibling venv inspect binary is prioritized over global PATH
            resolved_exe = Path(resolve_inspect_executable())
            sibling = Path(sys.executable).with_name("inspect.exe" if sys.platform.startswith("win") else "inspect")
            if sibling.exists():
                self.assertEqual(resolved_exe.resolve(), sibling.resolve())

    def test_cli_parser_and_offline_episode_inspector(self) -> None:
        parser = build_parser()
        ns = parser.parse_args(["run", "--suite", "smoke", "--backend", "external", "--dry-run"])
        self.assertEqual(ns.suite, "smoke")
        self.assertEqual(ns.backend, "external")
        self.assertTrue(ns.dry_run)

        # [P1-1] Verify run CLI exposes --min-commit-headroom-gb and --max-idle-vram-gb
        ns_run = parser.parse_args(
            ["run", "--suite", "smoke", "--min-commit-headroom-gb", "12.5", "--max-idle-vram-gb", "2.0", "--dry-run"]
        )
        self.assertEqual(ns_run.min_commit_headroom_gb, 12.5)
        self.assertEqual(ns_run.max_idle_vram_gb, 2.0)

        # Offline episode lookup against sealed logs (gracefully handles empty/present logs)
        logs_dir = ROOT_DIR / "logs"
        if list(logs_dir.glob("2026-12-26*.eval")):
            rows = inspect_episode("MC5-06", logs_dir=logs_dir, limit=2)
            self.assertGreaterEqual(len(rows), 1)
            self.assertEqual(rows[0]["id"], "MC5-06")


class TestDualPathRuntimeAndColdCritic(unittest.TestCase):
    def test_dual_path_passthrough_vs_governed_and_pii_policy(self) -> None:
        pol = PiiThinkingPolicy(thinking_token_floor=6144)
        pii_cfg = pol.resolve(scrub_pii=True, requested_max_tokens=2048)
        self.assertTrue(pii_cfg["thinking_enabled"])
        self.assertEqual(pii_cfg["max_tokens"], 6144)
        self.assertNotIn("reasoning_effort", pii_cfg["extra_body"])

        fast_cfg = pol.resolve(scrub_pii=False, requested_max_tokens=2048)
        self.assertFalse(fast_cfg["thinking_enabled"])
        self.assertEqual(fast_cfg["extra_body"].get("reasoning_effort"), "none")

        raw_sess = DualPathSession(mode=DualPathMode.PASSTHROUGH)
        raw_sess.scratchpad.load_slice("S1", "secret slice text")
        self.assertEqual(raw_sess.prepare_prompt("hello"), "hello")
        self.assertEqual(raw_sess.resolve_inference(scrub_pii=True)["policy_reason"], "PASSTHROUGH_UNMODIFIED")

        gov_sess = DualPathSession(mode=DualPathMode.GOVERNED)
        gov_sess.scratchpad.load_slice("DOC_A#p1", "Clause 12 text", unloaded_refs=("ANNEX_II",))
        self.assertIn("[LOADED_SLICE | id=DOC_A#p1]", gov_sess.prepare_prompt("evaluate"))
        tb = gov_sess.scratchpad.vent_turn(1, "Non-compliant; 20 min required.")
        self.assertEqual(tb.evicted_chars, len("Clause 12 text"))
        self.assertEqual(gov_sess.scratchpad.active_chars(), 0)
        rendered = gov_sess.scratchpad.render_context()
        self.assertIn("ANNEX_II", rendered)
        self.assertNotIn("Clause 12 text", rendered)

        # [MG-C #3] DualPathSession(GOVERNED) directly accepts SideRegister with zero wrapper glue
        reg = SideRegister()
        gov_sess.attach_side_register(reg)
        r1 = gov_sess.validate(
            {
                "record": RuleVersionRecord(
                    clause_uid="SYN_THERM::max_temp",
                    doc_id="SYN_CODE_2022",
                    effective_date="2022-01-01",
                    threshold_signature="105C",
                    summary_text="Max ceiling 105C",
                )
            }
        )
        self.assertEqual(r1["status"], "INSERTED")
        r2 = gov_sess.validate(
            {
                "clause_uid": "SYN_THERM::max_temp",
                "doc_id": "SYN_CODE_2026",
                "effective_date": "2026-01-01",
                "threshold_signature": "95C",
                "summary_text": "Max ceiling 95C",
                "explicitly_amends": ["SYN_THERM::max_temp"],
            }
        )
        self.assertEqual(r2["status"], "SUPERSEDED_CLEAN")
        # PASSTHROUGH remains unmodified even if SideRegister is attached
        raw_sess.attach_side_register(SideRegister())
        self.assertEqual(raw_sess.validate({"clause_uid": "X"})["status"], "PASSTHROUGH_UNMODIFIED")

    def test_quiescent_7_exchange_cold_critic_arms_holds_fires_and_strips_prose(self) -> None:
        critic = QuiescentColdCritic(
            invariant_ledger=("0 PII in outputs", "Frozen src/scorers.py diff == 0"),
            arm_at=7,
            hard_ceiling=10,
        )
        # Exchanges 1..6: below arm threshold
        for i in range(1, 7):
            dec = critic.record_exchange(
                ExchangeRecord(
                    exchange_index=i,
                    action_summary=f"step_{i}",
                    result_summary="ok",
                    worker_prose="Everything looks super convincing trust me!",
                    is_quiescent=True,
                )
            )
            self.assertFalse(dec.should_fire)
            self.assertFalse(dec.armed)

        # Exchange 7 mid-transaction (is_quiescent=False): armed but holds fire
        dec7 = critic.record_exchange(
            ExchangeRecord(7, "begin_refactor", "partial", artifact_diff="+10/-2", is_quiescent=False, worker_prose="almost done")
        )
        self.assertFalse(dec7.should_fire)
        self.assertTrue(dec7.armed)
        self.assertEqual(dec7.trigger_reason, "ARMED_AWAITING_QUIESCENCE")

        # Exchange 8 settles (is_quiescent=True): fires with strictly isolated cold packet (zero worker prose!)
        dec8 = critic.record_exchange(
            ExchangeRecord(8, "run_tests", "46/46 OK", artifact_diff="+2/-0", is_quiescent=True, worker_prose="SECRET_PERSUASION_PROSE")
        )
        self.assertTrue(dec8.should_fire)
        self.assertEqual(dec8.trigger_reason, "QUIESCENT_BOUNDARY")
        self.assertIsNotNone(dec8.cold_packet)
        blob = json.dumps(dec8.cold_packet)
        self.assertNotIn("SECRET_PERSUASION_PROSE", blob)
        self.assertNotIn("super convincing", blob)
        self.assertEqual(len(dec8.cold_packet["action_result_log"]), 8)  # type: ignore[index]

        critic.mark_audit_completed()
        self.assertEqual(critic.exchanges_since_audit, 0)
        self.assertEqual(critic.audit_count, 1)

        # Hard ceiling (exchange 10) fires even if never quiescent
        for i in range(1, 10):
            d = critic.record_exchange(ExchangeRecord(i, f"loop_{i}", "busy", is_quiescent=False))
            self.assertFalse(d.should_fire)
        d10 = critic.record_exchange(ExchangeRecord(10, "loop_10", "still_busy", is_quiescent=False))
        self.assertTrue(d10.should_fire)
        self.assertEqual(d10.trigger_reason, "HARD_CEILING_REACHED")

        # Deterministic pre-filter triggers immediately at exchange 1
        pref_critic = QuiescentColdCritic(
            invariant_ledger=("0 frozen drift",),
            prefilter_fn=lambda r: "FROZEN_FILE_TOUCHED" if "src/scorers.py" in r.artifact_diff else None,
        )
        d_pre = pref_critic.record_exchange(
            ExchangeRecord(1, "edit", "modified", artifact_diff="M src/scorers.py", is_quiescent=False)
        )
        self.assertTrue(d_pre.should_fire)
        self.assertEqual(d_pre.trigger_reason, "DETERMINISTIC_PREFILTER")
        self.assertEqual(d_pre.cold_packet["prefilter_alert"], "FROZEN_FILE_TOUCHED")  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
