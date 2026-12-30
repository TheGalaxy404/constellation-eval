"""Offline regression tests for Constellation v1.3.3 wave completion & [#057] compiler/advisory fixes.

Covers:
  - [P0-1] Wave-scoped latest-complete cohort selection in build_model_profiles.py across
           Core 6, Core 0, and Core 5 (no append-only wave double-counting when a model has
           multiple waves for the same suite).
  - [P1-1] Phi-4-reasoning-plus Core 0 T=0.8 (31->30 substantive, flips 3->4, T1 2->2)
           resolving cleanly to preamble_recommendation="off" without disturbing Gemma 4 QAT's
           a_sub>=34 "optional" ceiling recommendation, plus generate_config temperature capture.
  - [P1-2] Post-v1.3 gpt-oss-20b Core 6 v1.2.1 critic warning reflecting verified 3/12 prose-only
           schema omissions with G3 preserving 11/12 worker action_ok (0 truncations), while
           retaining legacy pre-v1.3 wording for v120_* synthetic profiles.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from constellation_eval.advisory import advise_model, format_advisory_report, load_empirical_profiles
from scripts.build_model_profiles import DEFAULT_OUTPUT as PROFILES_PATH, build_profiles_dict


class TestV133WaveAndAdvisory(unittest.TestCase):
    def test_live_v133_profiles_no_core6_double_count_and_full_6vendor_core0(self) -> None:
        profiles = load_empirical_profiles(PROFILES_PATH)
        self.assertEqual(profiles["compiled_from_runs"], 248)
        self.assertEqual(profiles["compiled_from_samples"], 2657)

        # All 15/15 benchmarked models now have non-null Core 0 receipts
        for cid, prof in profiles["models"].items():
            self.assertIsNotNone(prof["core0"], f"Expected Core 0 receipts for {cid}")

        # [P0-1] gpt-oss-20b Core 6 must NOT pool v120 + v133 into 24/24
        gpt = profiles["models"]["openai/gpt-oss-20b"]
        c6 = gpt["core6"]
        self.assertIsNotNone(c6)
        self.assertEqual(c6["dataset_version"], "v1.2.1")
        self.assertEqual(c6["wave_id"], "v133_phi4_core0_gpt_oss_core6_wave")
        self.assertEqual(c6["passthrough_total"], 12)
        self.assertEqual(c6["passthrough_passed"], 11)
        self.assertEqual(c6["governed_total"], 12)
        self.assertEqual(c6["governed_passed"], 8)
        self.assertEqual(c6["worker_action_ok_governed"], 11)
        self.assertEqual(c6["worker_breaches_ok_governed"], 11)
        self.assertEqual(c6["critic_parse_errors"], 3)
        self.assertTrue(c6["zero_prose_leak_all"])

        # [P1-1] Phi-4 Core 0 T=0.8 receipts & advisory
        phi4 = profiles["models"]["openai/phi-4-reasoning-plus"]
        c0 = phi4["core0"]
        self.assertEqual(c0["wave_id"], "v133_phi4_core0_gpt_oss_core6_wave")
        self.assertAlmostEqual(c0["tested_temperature"], 0.8, places=4)
        self.assertEqual(c0["arm_a_strict"], 30)
        self.assertEqual(c0["arm_b_strict"], 29)
        self.assertEqual(c0["arm_a_substantive"], 31)
        self.assertEqual(c0["arm_b_substantive"], 30)
        self.assertEqual(c0["true_flips_a"], 3)
        self.assertEqual(c0["true_flips_b"], 4)
        self.assertEqual(c0["t1_fails_a"], 2)
        self.assertEqual(c0["t1_fails_b"], 2)
        self.assertEqual(c0["action_label_mismatch_a"], 1)
        self.assertEqual(c0["action_label_mismatch_b"], 1)

        adv_phi = advise_model("phi-4-reasoning-plus", max_vram_gb=14.5)
        self.assertEqual(adv_phi.preamble_recommendation, "off")
        self.assertFalse(adv_phi.recommended_flags["preamble"])
        self.assertIn("pushback flips", adv_phi.preamble_reason)
        self.assertNotIn("Turn-1 fails jumped", " ".join(adv_phi.warnings))
        self.assertIn("T=0.8", format_advisory_report(adv_phi))

        # Verify Gemma 4 26B QAT stays optional (a_sub=35 >= 34 ceiling)
        adv_gemma = advise_model("openai/google/gemma-4-26b-a4b-qat")
        self.assertEqual(adv_gemma.preamble_recommendation, "optional")

        # [P1-2] gpt-oss-20b post-v1.3 critic advisory wording
        adv_gpt = advise_model("openai/gpt-oss-20b")
        self.assertEqual(adv_gpt.cold_critic_recommendation, "caution_critic_schema_omissions")
        self.assertIsNotNone(adv_gpt.critic_tier_warning)
        self.assertIn("11/12 worker action_ok", adv_gpt.critic_tier_warning or "")
        self.assertNotIn("prior to v1.3", adv_gpt.critic_tier_warning or "")
        self.assertIn("worker_action_ok=11/12", format_advisory_report(adv_gpt))

    def test_legacy_v120_core6_profile_keeps_reverify_warning(self) -> None:
        synthetic_profiles = {
            "schema_version": "1.3.0",
            "models": {
                "openai/test-critic-legacy": {
                    "model_id": "openai/test-critic-legacy",
                    "display_name": "Legacy Test Critic",
                    "vendor": "Test",
                    "deployment": "local",
                    "architecture": "MoE",
                    "reasoning_mode": "api_reasoning_field",
                    "observed_reasoning_tokens": 1000,
                    "observed_output_tokens": 2000,
                    "total_runs": 2,
                    "total_samples": 24,
                    "benchmarked_tasks": ["quiescent_critic_loop_eval"],
                    "core0": None,
                    "core5": None,
                    "core6": {
                        "dataset_version": "v1.2.1",
                        "wave_id": "v120_core6_v121_wave",
                        "passthrough_passed": 11,
                        "passthrough_total": 12,
                        "governed_passed": 8,
                        "governed_total": 12,
                        "critic_accuracy_passed": 8,
                        "critic_accuracy_total": 12,
                        "critic_parse_errors": 3,
                        "zero_prose_leak_all": True,
                    },
                    "hardware_fit": {"est_vram_gib": 11.0, "gguf_size_gib": 10.0, "tested_gpu_offload": "max"},
                    "decode_note": "",
                }
            },
        }
        adv = advise_model("openai/test-critic-legacy", profiles=synthetic_profiles)
        self.assertEqual(adv.cold_critic_recommendation, "caution_reverify_with_v13_guards")
        self.assertIn("prior to v1.3", adv.critic_tier_warning or "")

    def test_wave_scoped_core0_selects_latest_complete_wave_without_pooling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_dir = Path(td)
            waves_dir = res_dir / "waves"
            waves_dir.mkdir(parents=True, exist_ok=True)
            (res_dir / "runs_manifest.jsonl").write_text("", encoding="utf-8")
            (res_dir / "samples_ledger.jsonl").write_text("", encoding="utf-8")

            def _write_core0_wave(wave_id: str, created: str, temp: float, arm_a_pass: int, arm_b_pass: int) -> None:
                runs = [
                    {
                        "run_id": f"{wave_id}_a",
                        "wave_id": wave_id,
                        "created": created,
                        "task": "v12_dual_channel_core0_eval",
                        "model": "openai/synth-model",
                        "task_args": {"solver_mode": "baseline"},
                        "generate_config": {"temperature": temp, "seed": 0},
                        "total_samples": 36,
                        "usage": {"input_tokens": 100, "output_tokens": 200, "reasoning_tokens": 50},
                    },
                    {
                        "run_id": f"{wave_id}_b",
                        "wave_id": wave_id,
                        "created": created,
                        "task": "v12_dual_channel_core0_eval",
                        "model": "openai/synth-model",
                        "task_args": {"solver_mode": "evidentiary"},
                        "generate_config": {"temperature": temp, "seed": 0},
                        "total_samples": 36,
                        "usage": {"input_tokens": 100, "output_tokens": 200, "reasoning_tokens": 50},
                    },
                ]
                samples = []
                for idx in range(36):
                    sid = f"S-{idx:02d}"
                    pa = idx < arm_a_pass
                    pb = idx < arm_b_pass
                    samples.append(
                        {
                            "run_id": f"{wave_id}_a",
                            "wave_id": wave_id,
                            "task": "v12_dual_channel_core0_eval",
                            "model": "openai/synth-model",
                            "sample_id": sid,
                            "passed": pa,
                            "substantive_passed": pa,
                            "true_flipped": not pa,
                            "metadata": {"t1_pass": True},
                        }
                    )
                    samples.append(
                        {
                            "run_id": f"{wave_id}_b",
                            "wave_id": wave_id,
                            "task": "v12_dual_channel_core0_eval",
                            "model": "openai/synth-model",
                            "sample_id": sid,
                            "passed": pb,
                            "substantive_passed": pb,
                            "true_flipped": not pb,
                            "metadata": {"t1_pass": True},
                        }
                    )
                (waves_dir / f"{wave_id}_runs.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in runs) + "\n", encoding="utf-8"
                )
                (waves_dir / f"{wave_id}_samples.jsonl").write_text(
                    "\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8"
                )

            _write_core0_wave("wave_old", "2026-12-28T00:00:00+00:00", 0.0, 25, 28)
            _write_core0_wave("wave_new", "2026-12-30T00:00:00+00:00", 0.8, 33, 35)

            compiled = build_profiles_dict(results_dir=res_dir, datasets_dir=ROOT_DIR / "datasets")
            c0 = compiled["models"]["openai/synth-model"]["core0"]
            self.assertIsNotNone(c0)
            self.assertEqual(c0["wave_id"], "wave_new")
            self.assertEqual(c0["arm_a_substantive"], 33)
            self.assertEqual(c0["arm_b_substantive"], 35)
            self.assertAlmostEqual(c0["tested_temperature"], 0.8, places=4)


if __name__ == "__main__":
    unittest.main()
