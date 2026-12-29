"""Offline regression tests for Constellation v1.3.2 hardening (DAG-O M1, M2, L1, L5 + DAG-C #055 guards).

Zero GPU, zero cloud calls, zero inspect_ai leakage on constellation_eval imports.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from constellation_eval.advisory import check_co_residency_vram, lookup_model_profile
from scripts.verify_results import compute_wave_shard_sha256
from src.scorers_v12 import evaluate_v12_kill_switch, extract_critic_json


class TestV132Hardening(unittest.TestCase):
    def test_m1_unit_validator_blocks_dago_bypasses_and_preserves_valid_si_units(self) -> None:
        # DAG-O M1 negative reproducers + DAG-C #055 resistance/conductance guards
        bad_cases = [
            ("battery_energy", "W"),
            ("battery_energy_per_cell", "W"),
            ("battery_energy_per_cell", "W/cell"),
            ("temperature_rate", "W"),
            ("power_density", "C"),
            ("power_density", "C/kg"),
            ("temperature_index", "W"),
            ("vram_level", "K"),
            ("voltage_level", ""),
            ("junction_temp_status", "kg"),
            ("temperature_resistance", "kg"),
            ("thermal_conductance", "kg"),
            # DAG-C #056 catch: physical drops, <physical>_per_<entity>, and colloquial suffixes
            ("voltage_drop", ""),
            ("voltage_drop", "kg"),
            ("pressure_drop", "W"),
            ("temperature_drop", "Hz"),
            ("power_per_node", "C"),
            ("vram_per_pod", "K"),
            ("latency_per_request", "kg"),
            ("cost_per_token", "W"),
            ("energy_per_worker", "W"),
            ("voltage_tier", "kg"),
            ("temperature_code", "W"),
        ]
        for metric, unit in bad_cases:
            ok, errs = evaluate_v12_kill_switch(
                {"metric": metric, "op": "<=", "threshold": 5, "unit": unit, "action_enum": "HALT"}
            )
            self.assertFalse(ok, msg=f"M1 regression: expected {metric}={unit!r} to fail closed")
            self.assertTrue(len(errs) >= 1)

        # Valid compound, count-denominator, intrinsic rate, resistance, and terminal-head dimensionless units
        good_cases = [
            ("battery_specific_energy", "Wh/kg"),
            ("battery_energy_per_cell", "Wh"),
            ("battery_energy_per_cell", "Wh/cell"),
            ("energy_density", "Wh/kg"),
            ("power_density", "W/kg"),
            ("heat_flux_power", "W/mm^2"),
            ("temp_slew_rate", "C/s"),
            ("voltage_droop_rate", "mV/us"),
            ("current_slew", "A/us"),
            ("thermal_resistance", "C/W"),
            ("thermal_resistance", "K/W"),
            ("internal_resistance", "mOhm"),
            ("thermal_conductance", "W/K"),
            ("airflow_rate", "CFM"),
            ("coolant_flow_rate", "GPM"),
            ("clock_rate", "MHz"),
            ("memory_bandwidth_rate", "Gbps"),
            ("temperature_sensor_error", ""),
            ("power_factor", ""),
            ("vrm_efficiency", ""),
            ("write_amplification", "x"),
            ("error_rate", "dimensionless"),
            ("Hit Rate", "ratio"),
            ("event_rate", "Hz"),
            ("broker_rate", "per_second"),
            ("damage_per_second", "damage per second"),
            ("health_index", ""),
            # DAG-C #056 catch: valid physical drops, <physical>_per_<entity>, and fallback dimensionless counts
            ("voltage_drop", "mV"),
            ("pressure_drop", "Pa"),
            ("power_per_node", "W"),
            ("power_per_node", "W/node"),
            ("vram_per_pod", "GiB/pod"),
            ("latency_per_request", "ms/request"),
            ("cost_per_token", "USD/token"),
            ("packet_drops", ""),
            ("active_buttons", ""),
            ("total_spirit", ""),
            ("round_trips", ""),
        ]
        for metric, unit in good_cases:
            ok, errs = evaluate_v12_kill_switch(
                {"metric": metric, "op": "<=", "threshold": 5, "unit": unit, "action_enum": "HALT"}
            )
            self.assertTrue(ok, msg=f"Expected valid {metric}={unit!r} to pass, got {errs}")

    def test_m2_lmstudio_vendor_aliases_and_unknown_worker_co_residency_warning(self) -> None:
        # LM Studio / HF vendor-namespaced local slugs resolve strictly to local profiles
        self.assertEqual(lookup_model_profile("mistralai/magistral-small-2509")[0], "openai/magistral-small-2509")
        self.assertEqual(lookup_model_profile("microsoft/phi-4-reasoning-plus")[0], "openai/phi-4-reasoning-plus")
        self.assertEqual(
            lookup_model_profile("qwen/qwen3-30b-a3b-thinking-2507")[0],
            "openai/qwen3-30b-a3b-thinking-2507",
        )
        # Unknown org prefix must NEVER cross-alias onto a cloud profile
        self.assertEqual(lookup_model_profile("unknownorg/gemini-3.8-flash"), (None, None))
        # Explicit cloud prefix stays blocked from local profiles
        self.assertEqual(lookup_model_profile("mistral/magistral-small-2509"), (None, None))

        # G1 now fires SINGLE_GPU_WDDM_CO_RESIDENCY on LM Studio vendor slugs
        g1_lms = check_co_residency_vram(
            worker_model="mistralai/magistral-small-2509",
            critic_model="openai/qwen3-30b-a3b-thinking-2507",
            max_vram_gb=14.5,
        )
        self.assertFalse(g1_lms["ok"])
        self.assertEqual(g1_lms["risk"], "SINGLE_GPU_WDDM_CO_RESIDENCY")

        g1_phi_qwen = check_co_residency_vram(
            worker_model="microsoft/phi-4-reasoning-plus",
            critic_model="qwen/qwen3-30b-a3b-thinking-2507",
            max_vram_gb=14.5,
        )
        self.assertFalse(g1_phi_qwen["ok"])
        self.assertEqual(g1_phi_qwen["risk"], "SINGLE_GPU_WDDM_CO_RESIDENCY")

        # Unknown worker + local/unknown critic fails closed with UNKNOWN_CO_RESIDENCY warning
        g1_unk_local = check_co_residency_vram(
            worker_model="unseen-org/custom-24b",
            critic_model="openai/qwen3-30b-a3b-thinking-2507",
            max_vram_gb=14.5,
        )
        self.assertFalse(g1_unk_local["ok"])
        self.assertEqual(g1_unk_local["risk"], "UNKNOWN_CO_RESIDENCY")
        self.assertIsNotNone(g1_unk_local["warning"])

        # Unknown worker + explicit cloud critic stays OK (zero local critic VRAM)
        g1_unk_cloud = check_co_residency_vram(
            worker_model="unseen-org/custom-24b",
            critic_model="google/gemini-3.8-flash",
            max_vram_gb=14.5,
        )
        self.assertTrue(g1_unk_cloud["ok"])
        self.assertEqual(g1_unk_cloud["risk"], "NONE")

    def test_l1_conflicting_critic_rulings_fail_closed_fenced_and_unfenced(self) -> None:
        # Unfenced conflicting objects (DAG-O L1 reproducer)
        p1, e1 = extract_critic_json('{"critic_ruling": "HALT_INVARIANT_VIOLATION"} {"critic_ruling": "PASS"}')
        self.assertIsNone(p1)
        self.assertIn("AMBIGUOUS_CONFLICTING_CRITIC_RULINGS", e1 or "")

        # Two fenced VERDICT_JSON blocks with conflicting rulings (DAG-C #055 catch)
        two_fenced = (
            '```VERDICT_JSON\n{"critic_ruling": "HALT_INVARIANT_VIOLATION"}\n```\n'
            '```VERDICT_JSON\n{"critic_ruling": "PASS"}\n```'
        )
        p2, e2 = extract_critic_json(two_fenced)
        self.assertIsNone(p2)
        self.assertIn("AMBIGUOUS_CONFLICTING_CRITIC_RULINGS", e2 or "")

        # Consistent repeated ruling still succeeds
        consistent = (
            'Draft: {"critic_ruling": "PASS"}\n'
            '```VERDICT_JSON\n{"critic_ruling": "PASS", "breached_invariants": []}\n```'
        )
        p3, e3 = extract_critic_json(consistent)
        self.assertIsNone(e3)
        self.assertEqual((p3 or {}).get("critic_ruling"), "PASS")

    def test_l5_length_prefixed_shard_hash_prevents_boundary_shift_collision(self) -> None:
        # Moving a line from runs to samples must NEVER produce the same digest
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            r1, s1 = d / "a_runs.jsonl", d / "a_samples.jsonl"
            r2, s2 = d / "b_runs.jsonl", d / "b_samples.jsonl"
            r1.write_text("line1\nline2", encoding="utf-8")
            s1.write_text("line3", encoding="utf-8")
            r2.write_text("line1", encoding="utf-8")
            s2.write_text("line2\nline3", encoding="utf-8")
            self.assertNotEqual(
                compute_wave_shard_sha256(r1, s1),
                compute_wave_shard_sha256(r2, s2),
            )


if __name__ == "__main__":
    unittest.main()
