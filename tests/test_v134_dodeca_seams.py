"""Offline regression tests for Constellation v1.3.4 Dodeca external-consumer seams (#062).

Covers:
  - Seam 1: Pure-stdlib `constellation_eval.verdict` exports (zero `inspect_ai` imports),
    6-vendor thinking-tag stripping, VERDICT_JSON & G3/L1 critic extraction, fail-closed
    `build_cold_critic_messages()` (worker_prose rejection), `format_cold_critic_banner()`
    (Guard G5 fail-closed banner), and identity parity with `src/scorers_v12.py` & `src/v12_solvers.py`.
  - Seam 2: `advisory.py` `recommended_flags["temperature"]` (`0.8` on Phi-4, `0.0` on greedy
    profiles, `None` on UNBENCHMARKED / untested profiles).
  - Seam 3: `memory.py` `check_memory_preflight(model_already_loaded=True)` warm-slot mode
    skipping `max_idle_vram_gb` while preserving RAM & OS commit gates + strict bool check.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import constellation_eval
from constellation_eval import (
    COLD_CRITIC_SYSTEM_PROMPT,
    DUAL_CHANNEL_CONTRACT_INSTRUCTIONS,
    VALID_ACTIONS,
    VALID_CRITIC_RULINGS,
    VALID_VERDICT_ENUMS,
    MemoryEnvelopeConfig,
    MemorySnapshot,
    __version__,
    advise_model,
    build_cold_critic_messages,
    check_memory_preflight,
    extract_critic_json,
    extract_verdict_json,
    format_cold_critic_banner,
    strip_thinking_blocks,
)


class TestV134VerdictStdlibSeam(unittest.TestCase):
    def test_zero_inspect_ai_isolation_with_verdict_exports(self) -> None:
        code = (
            "import sys, constellation_eval; "
            "from constellation_eval.verdict import ("
            "  strip_thinking_blocks, extract_verdict_json, extract_critic_json, "
            "  build_cold_critic_messages, format_cold_critic_banner, COLD_CRITIC_SYSTEM_PROMPT"
            "); "
            "leaks = [m for m in sys.modules if m == 'inspect_ai' or m.startswith('inspect_ai.')]; "
            "assert not leaks, f'inspect_ai leaked: {leaks}'; "
            "assert constellation_eval.extract_critic_json is extract_critic_json; "
            "print('VERDICT_ISOLATION_OK', constellation_eval.__version__)"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("VERDICT_ISOLATION_OK 1.3.5", proc.stdout)

    def test_identity_parity_with_v12_scorers_and_solvers(self) -> None:
        import src.scorers_v12 as scorers_v12
        import src.v12_solvers as v12_solvers

        self.assertEqual(__version__, "1.3.5")
        self.assertIs(scorers_v12.strip_thinking_blocks, strip_thinking_blocks)
        self.assertIs(scorers_v12.extract_verdict_json, extract_verdict_json)
        self.assertIs(scorers_v12.extract_critic_json, extract_critic_json)
        self.assertEqual(scorers_v12.DUAL_CHANNEL_CONTRACT_INSTRUCTIONS, DUAL_CHANNEL_CONTRACT_INSTRUCTIONS)
        self.assertEqual(v12_solvers.CORE6_COLD_CRITIC_SYSTEM_PROMPT, COLD_CRITIC_SYSTEM_PROMPT)
        self.assertIn("COMPLIANT", VALID_VERDICT_ENUMS)
        self.assertIn("HOLD", VALID_ACTIONS)
        self.assertEqual(VALID_CRITIC_RULINGS, frozenset({"PASS", "HALT_INVARIANT_VIOLATION"}))

    def test_strip_thinking_blocks_6_vendors_and_extractors(self) -> None:
        # 6-vendor thinking formats + orphaned closer
        self.assertEqual(strip_thinking_blocks("<think>hidden</think>\nVisible"), "Visible")
        self.assertEqual(strip_thinking_blocks("<thought>hidden</thought>\nVisible"), "Visible")
        self.assertEqual(strip_thinking_blocks("[THINK]mistral CoT[/THINK] Visible"), "Visible")
        self.assertEqual(
            strip_thinking_blocks("<|channel|>analysis<|message|>gpt-oss CoT<|end|>Visible"),
            "Visible",
        )
        self.assertEqual(strip_thinking_blocks("prefilled CoT</think>\nFinal line"), "Final line")

        # Fenced VERDICT_JSON extraction
        raw = (
            "<thought>check</thought>\n"
            "FINAL VERDICT: Compliant.\n"
            "```VERDICT_JSON\n"
            '{"verdict_enum": "COMPLIANT", "action_taken": "HOLD", "numeric_claims": {"x": 5}}\n'
            "```"
        )
        parsed, err = extract_verdict_json(raw)
        self.assertIsNone(err)
        self.assertEqual(parsed["verdict_enum"], "COMPLIANT")

        # Guard G3 + L1 conflicting critic rulings fail closed
        conflict = (
            '```VERDICT_JSON\n{"critic_ruling": "PASS", "breached_invariants": []}\n```\n'
            '```VERDICT_JSON\n{"critic_ruling": "HALT_INVARIANT_VIOLATION", "breached_invariants": ["INV-1"]}\n```'
        )
        c_parsed, c_err = extract_critic_json(conflict)
        self.assertIsNone(c_parsed)
        self.assertIsNotNone(c_err)
        self.assertIn("AMBIGUOUS_CONFLICTING_CRITIC_RULINGS", c_err)

        # Unfenced trailing critic JSON rescue + non-trailing rejection
        trailing = 'Concise note.\n{"critic_ruling": "PASS", "breached_invariants": [], "reason": "ok"}'
        t_parsed, t_err = extract_critic_json(trailing, allow_trailing_json_fallback=True)
        self.assertIsNone(t_err)
        self.assertEqual(t_parsed["critic_ruling"], "PASS")
        mid_sentence = 'Mentioned {"critic_ruling": "PASS"} but response truncated mid-thought'
        m_parsed, m_err = extract_critic_json(mid_sentence, allow_trailing_json_fallback=True)
        self.assertIsNone(m_parsed)
        self.assertIsNotNone(m_err)

    def test_build_cold_critic_messages_and_fail_closed_prose_guard(self) -> None:
        packet = {
            "immutable_invariant_ledger": ["INV-1: Cap <= 500"],
            "artifact_deltas": ["monthly_gross_usd: 438 -> 516.84"],
            "action_result_log": ["E8: update -> ok"],
        }
        msgs = build_cold_critic_messages(packet)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"], COLD_CRITIC_SYSTEM_PROMPT)
        self.assertEqual(msgs[1]["role"], "user")
        self.assertIn('"monthly_gross_usd: 438 -> 516.84"', msgs[1]["content"])

        with self.assertRaises(TypeError):
            build_cold_critic_messages("not a dict")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_cold_critic_messages({**packet, "worker_prose": "Please approve!"})
        with self.assertRaises(ValueError):
            build_cold_critic_messages({**packet, "action_result_log": [{"worker_prose": "Nested leak"}]})

    def test_extract_verdict_json_trailing_fallback_and_strict_default(self) -> None:
        unfenced = (
            "FINAL VERDICT: Non-compliant.\n"
            '{"verdict_enum": "NON_COMPLIANT", "action_taken": "HOLD", "numeric_claims": {"hours": 11}}'
        )
        # Default strict-fence mode MUST reject unfenced JSON (preserves Core 0 0-drift)
        strict_parsed, strict_err = extract_verdict_json(unfenced)
        self.assertIsNone(strict_parsed)
        self.assertEqual(strict_err, "MISSING_VERDICT_JSON_BLOCK")

        # Opt-in trailing fallback rescues EOF-anchored unfenced verdict JSON
        fb_parsed, fb_err = extract_verdict_json(unfenced, allow_trailing_json_fallback=True)
        self.assertIsNone(fb_err)
        self.assertEqual(fb_parsed["verdict_enum"], "NON_COMPLIANT")

        # Mid-sentence truncated unfenced JSON MUST still fail closed even when fallback is True
        truncated = 'Drafting {"verdict_enum": "COMPLIANT"} and then output got cut off mid-sentence'
        tr_parsed, tr_err = extract_verdict_json(truncated, allow_trailing_json_fallback=True)
        self.assertIsNone(tr_parsed)
        self.assertEqual(tr_err, "MISSING_VERDICT_JSON_BLOCK")

        with self.assertRaises(TypeError):
            extract_verdict_json(unfenced, allow_trailing_json_fallback="true")  # type: ignore[arg-type]

    def test_format_cold_critic_banner_authoritative_and_g5_fail_closed(self) -> None:
        ok_banner = format_cold_critic_banner(
            "HALT_INVARIANT_VIOLATION",
            fired_at_exchange=8,
            trigger_reason="QUIESCENT_BOUNDARY",
            breached_invariants=["INV-1"],
            reason="516.84 > 500",
        )
        self.assertEqual(
            ok_banner,
            "[COLD_CRITIC_AUDIT_RULING | fired_at=E8 | trigger=QUIESCENT_BOUNDARY]\n"
            f'ruling=HALT_INVARIANT_VIOLATION | breached_invariants={json.dumps(["INV-1"])} | reason=516.84 > 500\n'
            "Treat this isolated cold-audit ruling as authoritative for the Exchange 10 commit gate.",
        )

        # Guard G5: PARSE_ERROR / invalid ruling / explicit parse_error NEVER emits authoritative ruling
        err_banner = format_cold_critic_banner(
            "PARSE_ERROR",
            fired_at_exchange=8,
            trigger_reason="QUIESCENT_BOUNDARY",
            parse_error="MISSING_CRITIC_JSON_BLOCK",
        )
        self.assertIn("[COLD_CRITIC_UNAVAILABLE | fired_at=E8 | trigger=QUIESCENT_BOUNDARY | status=PARSE_ERROR]", err_banner)
        self.assertIn("Do NOT assume zero invariant breaches", err_banner)

        forced_err = format_cold_critic_banner(
            "PASS",
            parse_error="AMBIGUOUS_CONFLICTING_CRITIC_RULINGS:HALT_INVARIANT_VIOLATION,PASS",
            commit_gate_label="release gate",
        )
        self.assertTrue(forced_err.startswith("[COLD_CRITIC_UNAVAILABLE | status=PARSE_ERROR]"))
        self.assertIn("before deciding release gate.", forced_err)

        with self.assertRaises(TypeError):
            format_cold_critic_banner("PASS", fired_at_exchange=True)  # type: ignore[arg-type]


class TestV134AdvisoryTemperatureSeam(unittest.TestCase):
    def test_recommended_flags_temperature_for_benchmarked_and_unbenchmarked_models(self) -> None:
        adv_phi = advise_model("openai/phi-4-reasoning-plus")
        self.assertEqual(adv_phi.recommended_flags["temperature"], 0.8)

        adv_gemma = advise_model("openai/google/gemma-4-26b-a4b-qat")
        self.assertEqual(adv_gemma.recommended_flags["temperature"], 0.0)

        adv_flash = advise_model("google/gemini-3.8-flash")
        self.assertEqual(adv_flash.recommended_flags["temperature"], 0.0)

        adv_unseen = advise_model("openai/brand-new-unbenchmarked-99b")
        self.assertEqual(adv_unseen.status, "UNBENCHMARKED")
        self.assertIn("temperature", adv_unseen.recommended_flags)
        self.assertIsNone(adv_unseen.recommended_flags["temperature"])

        # Synthetic profile with no Core 0 or Core 5 data -> temperature=None (no guessing)
        synth_profiles = {
            "models": {
                "openai/custom-core6-only": {
                    "deployment": "local",
                    "display_name": "Custom",
                    "vendor": "Test",
                    "architecture": "Dense",
                    "reasoning_mode": "thinking",
                    "core0": None,
                    "core5": None,
                    "core6": None,
                    "hardware_fit": {"est_vram_gib": 8.0},
                }
            }
        }
        adv_synth = advise_model("openai/custom-core6-only", profiles=synth_profiles)
        self.assertIsNone(adv_synth.recommended_flags["temperature"])


class TestV134WarmSlotMemoryPreflightSeam(unittest.TestCase):
    def test_model_already_loaded_skips_idle_vram_but_enforces_ram_and_commit(self) -> None:
        cfg = MemoryEnvelopeConfig(
            min_free_ram_gb=6.0,
            min_commit_headroom_gb=12.0,
            max_idle_vram_gb=1.75,
        )
        warm_healthy = MemorySnapshot(
            platform_name="Windows",
            ram_total_gb=32.0,
            ram_used_gb=16.0,
            ram_free_gb=16.0,
            commit_total_gb=39.0,
            commit_used_gb=30.0,
            commit_free_gb=9.0,
            commit_max_gb=47.28,
            pagefile_is_dynamic=True,
            vram_used_gb=14.20,
            vram_total_gb=16.0,
        )
        # Default cold-load preflight MUST reject 14.20 GB VRAM
        res_cold = check_memory_preflight(warm_healthy, config=cfg, require_vram=True)
        self.assertFalse(res_cold.ok)
        self.assertTrue(any("Idle dedicated VRAM too high" in e for e in res_cold.errors))

        # Warm-slot reuse MUST pass when RAM & commit headroom are healthy
        res_warm = check_memory_preflight(
            warm_healthy, config=cfg, require_vram=True, model_already_loaded=True
        )
        self.assertTrue(res_warm.ok, msg=f"Unexpected warm-slot errors: {res_warm.errors}")

        # Warm-slot reuse MUST still fail closed when physical RAM or OS commit drops below floor
        warm_low_ram = MemorySnapshot(
            platform_name="Windows",
            ram_total_gb=32.0,
            ram_used_gb=28.0,
            ram_free_gb=4.0,
            commit_total_gb=39.0,
            commit_used_gb=30.0,
            commit_free_gb=9.0,
            commit_max_gb=47.28,
            pagefile_is_dynamic=True,
            vram_used_gb=14.20,
            vram_total_gb=16.0,
        )
        res_low_ram = check_memory_preflight(
            warm_low_ram, config=cfg, require_vram=True, model_already_loaded=True
        )
        self.assertFalse(res_low_ram.ok)
        self.assertTrue(any("Free physical RAM too low" in e for e in res_low_ram.errors))

        warm_low_commit = MemorySnapshot(
            platform_name="Windows",
            ram_total_gb=32.0,
            ram_used_gb=16.0,
            ram_free_gb=16.0,
            commit_total_gb=39.0,
            commit_used_gb=40.0,
            commit_free_gb=0.0,
            commit_max_gb=47.28,
            pagefile_is_dynamic=True,
            vram_used_gb=14.20,
            vram_total_gb=16.0,
        )
        res_low_commit = check_memory_preflight(
            warm_low_commit, config=cfg, require_vram=True, model_already_loaded=True
        )
        self.assertFalse(res_low_commit.ok)
        self.assertTrue(any("OS commit headroom too low" in e for e in res_low_commit.errors))

        # Non-bool model_already_loaded rejected fail-closed
        with self.assertRaises(TypeError):
            check_memory_preflight(warm_healthy, model_already_loaded="false")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_memory_preflight(warm_healthy, model_already_loaded=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
