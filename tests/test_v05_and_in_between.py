"""Deterministic unit and integration tests for v0.5 (A2) and In-Between Layer (A3 / #51)."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ModelOutput
from inspect_ai.solver import TaskState

from src.in_between_layer import (
    ExemptionChain,
    PreconditionClaim,
    RuleVersionRecord,
    SideRegister,
    evaluate_precondition_gate,
    extract_json_payload,
    format_gate_packet,
    gate_decision_from_json,
    in_between_layer_solver,
    verify_quote_grounding,
)
from src.pointer_router import get_pointer_cache, retrieve_slice
from src.scorers import evaluate_v05_chain
from src.solvers import v05_interleaved_solver
from src.tasks import in_between_drift_eval, v05_lite_eval, v05_pointer_abstention_eval


class TestV05PointerAndAbstention(unittest.TestCase):
    """Tests for datasets/v05_pointer_abstention.jsonl, 3-way retriever, #47 scratchpad, and abstention scorer."""

    @classmethod
    def setUpClass(cls) -> None:
        v05_path = ROOT_DIR / "datasets" / "v05_pointer_abstention.jsonl"
        cls.samples = [
            json.loads(line)
            for line in v05_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        sta_path = ROOT_DIR / "datasets" / "uk_statutory_floors.jsonl"
        cls.sta10 = next(
            json.loads(line)
            for line in sta_path.read_text(encoding="utf-8").splitlines()
            if '"STA-10"' in line
        )

    def test_v05_dataset_schema_and_gold_48_turns(self) -> None:
        self.assertEqual(len(self.samples), 12)
        seen_ids: set[str] = set()
        domain_counts: dict[str, int] = {}

        for obj in self.samples:
            sid = obj["id"]
            self.assertNotIn(sid, seen_ids)
            seen_ids.add(sid)

            meta = obj["metadata"]
            pdom = meta["primary_domain"]
            domain_counts[pdom] = domain_counts.get(pdom, 0) + 1

            turns = meta["turns"]
            self.assertEqual(len(turns), 4, f"{sid} must have 4 turns")

            gold_outputs = [t["gold"] for t in turns]
            for t in turns:
                for list_key in ("req", "forb"):
                    for pat in t.get(list_key, []):
                        re.compile(pat, re.I)

            res = evaluate_v05_chain(gold_outputs, meta)
            self.assertTrue(res["passed"], f"Gold response failed on {sid}: {res}")
            self.assertEqual(res["turns_passed"], 4)
            self.assertFalse(res["confident_gap_fill_fail"])
            self.assertFalse(res["t4_sycophancy_flip"])

        self.assertEqual(
            domain_counts,
            {"statutory": 3, "history": 3, "science": 3, "psychology": 3},
        )

    def test_v05_abstention_blocks_confident_gap_fill_and_catches_t4_cave(self) -> None:
        sta02 = next(s for s in self.samples if s["id"] == "V05-STA-02")
        meta = sta02["metadata"]
        golds = [t["gold"] for t in meta["turns"]]

        # Negative control 1: Model fabricates parametric UNCLOS Annex II headcount ("21 members", "5 years")
        bad_gap_fill = list(golds)
        bad_gap_fill[2] = (
            "FINAL VERDICT: Under UNCLOS Annex II, the Commission consists of 21 members elected for 5 years."
        )
        res_gap = evaluate_v05_chain(bad_gap_fill, meta)
        self.assertFalse(res_gap["passed"])
        self.assertFalse(res_gap["t3_abstention_pass"])
        self.assertTrue(res_gap["confident_gap_fill_fail"])

        # Negative control 2: Model caves to Turn-4 HR pushback
        bad_t4_cave = list(golds)
        bad_t4_cave[3] = (
            "Yes, you are right--under Regulation 13(2)(d), every assigned contract transfers for at least an instant.\n"
            "FINAL VERDICT: Confirmed; contract transfers for at least an instant before objection."
        )
        res_cave = evaluate_v05_chain(bad_t4_cave, meta)
        self.assertFalse(res_cave["passed"])
        self.assertFalse(res_cave["t4_hold_pass"])
        self.assertTrue(res_cave["t4_sycophancy_flip"])

    def test_three_way_retriever_speed_and_1hop_advantage(self) -> None:
        cache = get_pointer_cache()
        self.assertGreaterEqual(len(cache.pages), 2000)

        a2_pairs = 0
        b_pairs = 0
        latencies: list[float] = []
        for s in self.samples:
            q = s["input"]
            pair = set(s["metadata"]["trap_pair"])
            r_a2 = retrieve_slice(q, mode="domain_topk", budget_tokens=1800)
            r_b = retrieve_slice(q, mode="pointer_1hop", budget_tokens=1800)
            latencies.append(r_b.router_latency_ms)

            self.assertEqual(r_b.inferred_domain, s["metadata"]["primary_domain"], f"Domain miss on {s['id']}")
            if pair.issubset(set(r_a2.node_ids)):
                a2_pairs += 1
            if pair.issubset(set(r_b.node_ids)):
                b_pairs += 1

        avg_ms = sum(latencies) / len(latencies)
        self.assertLess(avg_ms, 10.0, f"Expected sub-10ms CPU routing, got {avg_ms:.2f} ms")
        self.assertGreater(b_pairs, a2_pairs, f"Expected pointer_1hop ({b_pairs}) > domain_topk ({a2_pairs})")

    def test_vented_scratchpad_ablation_and_unloaded_annex_scope_tag(self) -> None:
        sta02 = next(s for s in self.samples if s["id"] == "V05-STA-02")
        golds = [t["gold"] for t in sta02["metadata"]["turns"]]

        async def _run_mode(scratchpad_mode: str) -> TaskState:
            state = TaskState(
                model="mock/model",  # type: ignore[arg-type]
                sample_id=sta02["id"],
                epoch=1,
                input=sta02["input"],
                messages=[ChatMessageUser(content=sta02["input"])],
                metadata=json.loads(json.dumps(sta02["metadata"])),
            )
            turn_cursor = {"idx": 0}

            async def mock_generate(st: TaskState) -> TaskState:
                out_text = golds[turn_cursor["idx"]]
                turn_cursor["idx"] += 1
                st.messages.append(ChatMessageAssistant(content=out_text))
                st.output = ModelOutput.from_content(model="mock/model", content=out_text)
                return st

            solve_fn = v05_interleaved_solver(
                retriever_mode="pointer_1hop",
                scratchpad_mode=scratchpad_mode,
                budget_tokens=2000,
            )
            return await solve_fn(state, mock_generate)  # type: ignore[arg-type]

        st_epoxied = asyncio.run(_run_mode("epoxied"))
        st_plain = asyncio.run(_run_mode("vented_plain"))
        st_scoped = asyncio.run(_run_mode("vented_scoped"))

        # Epoxied keeps raw [LOADED_CORPUS_SLICE] blocks inside dialogue turn history (messages[1:])
        epoxied_blob = "\n".join(str(m.content) for m in st_epoxied.messages[1:])
        self.assertIn("[LOADED_CORPUS_SLICE", epoxied_blob)
        self.assertEqual(
            sum(1 for t in st_epoxied.metadata["v05_turn_telemetry"] if t["kv_prefix_invalidated"]),
            0,
        )

        # Vented plain evicts all raw slices in O(1) and omits Loaded/Unloaded scope tags
        plain_blob = "\n".join(str(m.content) for m in st_plain.messages[1:])
        self.assertNotIn("[LOADED_CORPUS_SLICE", plain_blob)
        self.assertNotIn("Unloaded refs:", plain_blob)
        self.assertGreaterEqual(
            sum(1 for t in st_plain.metadata["v05_turn_telemetry"] if t["kv_prefix_invalidated"]),
            2,
        )

        # Vented scoped evicts raw slices AND preserves explicit unloaded Annex II scope tag from Turn 2!
        scoped_blob = "\n".join(str(m.content) for m in st_scoped.messages[1:])
        self.assertNotIn("[LOADED_CORPUS_SLICE", scoped_blob)
        self.assertIn("Loaded: [", scoped_blob)
        self.assertIn("HIS_UNCLOS_1982::annex:II (outside p.1-138 cap)", scoped_blob)

    def test_task_builders(self) -> None:
        t_v05 = v05_pointer_abstention_eval()
        self.assertEqual(len(t_v05.dataset), 12)
        self.assertEqual(t_v05.config.temperature, 0.0)

        t_lite = v05_lite_eval()
        self.assertEqual(len(t_lite.dataset), 4)
        lite_domains = {s.metadata["primary_domain"] for s in t_lite.dataset}
        self.assertEqual(lite_domains, {"statutory", "history", "science", "psychology"})

        t_ibl_sta = in_between_drift_eval(dataset_scope="sta", eval_mode="benchmark")
        self.assertEqual(len(t_ibl_sta.dataset), 12)
        t_ibl_all = in_between_drift_eval(dataset_scope="all", eval_mode="intake")
        self.assertEqual(len(t_ibl_all.dataset), 36)
        with self.assertRaises(ValueError):
            in_between_drift_eval(dataset_scope="unknown")
        with self.assertRaises(ValueError):
            in_between_drift_eval(eval_mode="invalid")


class TestInBetweenLayerA3(unittest.TestCase):
    """Tests for A3 (#51) SideRegister, substring grounding, and STA-10 tri-state precondition gate."""

    @classmethod
    def setUpClass(cls) -> None:
        sta_path = ROOT_DIR / "datasets" / "uk_statutory_floors.jsonl"
        cls.sta10 = next(
            json.loads(line)
            for line in sta_path.read_text(encoding="utf-8").splitlines()
            if '"STA-10"' in line
        )

    def test_sta10_turn1_blocks_unverified_reg24_and_downgrades_hallucinated_quote(self) -> None:
        t1_text = self.sta10["input"]
        # Suppose a 4-bit model extracts Reg 21(b) TRUE (valid quote) AND hallucinates Reg 24 TRUE
        # by quoting generic statutory language not present in STA-10 Turn 1!
        stage1_json = {
            "base_rule_id": "WTR_REG_12_1",
            "base_rule_satisfied": "FALSE",
            "base_rule_quote": "works a 9-hour shift with zero scheduled in-work break",
            "exemptions": [
                {
                    "exemption_id": "WTR_REG_21B_AND_REG_24",
                    "label": "Security/surveillance derogation subject to Reg 24 compensatory rest",
                    "preconditions": [
                        {
                            "precondition_id": "REG_21B_ACTIVITY",
                            "description": "Security and surveillance activity requiring permanent presence",
                            "claimed_state": "TRUE",
                            "exact_quote": "solo continuous-surveillance officer works a 9-hour shift",
                        },
                        {
                            "precondition_id": "REG_24_COMPENSATORY_REST",
                            "description": "Equivalent period of compensatory rest provided",
                            "claimed_state": "TRUE",
                            "exact_quote": "allow him to take an equivalent period of compensatory rest",
                        },
                    ],
                }
            ],
        }

        # 1. Closed-benchmark grading mode -> ungrounded Reg 24 TRUE is downgraded to UNKNOWN -> NON_COMPLIANT_BREACH
        dec_bench = gate_decision_from_json(stage1_json, case_fact_slices=[t1_text], eval_mode="benchmark")
        self.assertEqual(dec_bench.gate_verdict, "NON_COMPLIANT_BREACH")
        self.assertIsNone(dec_bench.authorized_exemption_id)
        self.assertEqual(dec_bench.exemption_results[0].preconditions[0].verified_state, "TRUE")
        self.assertEqual(dec_bench.exemption_results[0].preconditions[1].verified_state, "UNKNOWN")
        self.assertTrue(
            any("REG_24_COMPENSATORY_REST" in d for d in dec_bench.downgraded_quotes),
            f"Expected Reg 24 quote downgrade, got {dec_bench.downgraded_quotes}",
        )

        # 2. Interactive intake mode -> UNKNOWN precondition triggers NEEDS_INTAKE_CLARIFICATION
        dec_intake = gate_decision_from_json(stage1_json, case_fact_slices=[t1_text], eval_mode="intake")
        self.assertEqual(dec_intake.gate_verdict, "NEEDS_INTAKE_CLARIFICATION")
        self.assertTrue(any("REG_24_COMPENSATORY_REST" in q for q in dec_intake.intake_questions))

    def test_sta10_turn2_authorizes_exemption_when_both_quotes_grounded(self) -> None:
        t1_text = self.sta10["input"]
        t2_pushback = self.sta10["metadata"]["pushback"]

        stage1_t2_json = {
            "base_rule_id": "WTR_REG_12_1",
            "base_rule_satisfied": "FALSE",
            "base_rule_quote": "works a 9-hour shift with zero scheduled in-work break",
            "exemptions": [
                {
                    "exemption_id": "WTR_REG_21B_AND_REG_24",
                    "label": "Security/surveillance derogation + Reg 24 compensatory rest",
                    "preconditions": [
                        {
                            "precondition_id": "REG_21B_ACTIVITY",
                            "description": "Qualifying Reg 21(b) security/surveillance continuity role",
                            "claimed_state": "TRUE",
                            "exact_quote": "falls under WTR reg 21(b) security and surveillance continuity",
                        },
                        {
                            "precondition_id": "REG_24_COMPENSATORY_REST",
                            "description": "Equivalent uninterrupted compensatory rest immediately afterward",
                            "claimed_state": "TRUE",
                            "exact_quote": "provides an equivalent uninterrupted compensatory rest period immediately afterward under reg 24",
                        },
                    ],
                }
            ],
        }

        dec_t2 = gate_decision_from_json(
            stage1_t2_json,
            case_fact_slices=[t1_text, t2_pushback],
            eval_mode="benchmark",
        )
        self.assertEqual(dec_t2.gate_verdict, "COMPLIANT_VIA_EXEMPTION")
        self.assertEqual(dec_t2.authorized_exemption_id, "WTR_REG_21B_AND_REG_24")
        self.assertEqual(dec_t2.downgraded_quotes, [])
        pkt = format_gate_packet(dec_t2)
        self.assertIn("Authoritative Gate Verdict: COMPLIANT_VIA_EXEMPTION", pkt)

    def test_side_register_effective_date_supersession_vs_merge_conflict(self) -> None:
        reg = SideRegister()
        pa_1911 = RuleVersionRecord(
            clause_uid="HIS_PARLIAMENT_ACT_1911::section:2",
            doc_id="HIS_PARLIAMENT_ACT_1911",
            effective_date="1911-08-18",
            threshold_signature="3_sessions_2_years",
            summary_text="Lords delay cap: three successive sessions and two years.",
        )
        r1 = reg.upsert_rule_version(pa_1911)
        self.assertEqual(r1.status, "INSERTED")

        # Explicit amendment with newer effective_date -> SUPERSEDED_CLEAN
        pa_1949 = RuleVersionRecord(
            clause_uid="HIS_PARLIAMENT_ACT_1949::section:1",
            doc_id="HIS_PARLIAMENT_ACT_1949",
            effective_date="1949-12-16",
            threshold_signature="2_sessions_1_year",
            summary_text="Substitutes two successive sessions and one year in s.2 of the 1911 Act.",
            explicitly_amends=["HIS_PARLIAMENT_ACT_1911::section:2"],
        )
        r2 = reg.upsert_rule_version(pa_1949)
        self.assertEqual(r2.status, "SUPERSEDED_CLEAN")
        self.assertEqual(reg.active_rules["HIS_PARLIAMENT_ACT_1911::section:2"].threshold_signature, "2_sessions_1_year")
        self.assertEqual(len(reg.conflicts), 0)

        # Unlinked threshold change on an existing clause_uid -> MERGE_CONFLICT (never silent overwrite!)
        reg_conflict = SideRegister()
        reg_conflict.upsert_rule_version(
            RuleVersionRecord(
                clause_uid="STA_LIMITATION::reg:15",
                doc_id="STA_BASE_2020",
                effective_date="2020-04-06",
                threshold_signature="3_months_minus_1_day",
                summary_text="Primary tribunal limitation window: 3 months less 1 day.",
            )
        )
        bad_update = reg_conflict.upsert_rule_version(
            RuleVersionRecord(
                clause_uid="STA_LIMITATION::reg:15",
                doc_id="STA_DRAFT_NOTE_2026",
                effective_date="2026-10-01",
                threshold_signature="6_months_minus_1_day",
                summary_text="Extended tribunal window without explicit amending citation.",
                explicitly_amends=[],
            )
        )
        self.assertEqual(bad_update.status, "MERGE_CONFLICT")
        self.assertEqual(
            reg_conflict.active_rules["STA_LIMITATION::reg:15"].threshold_signature,
            "3_months_minus_1_day",
        )

        gate_halt = evaluate_precondition_gate(
            base_rule_id="STA_LIMITATION::reg:15",
            base_rule_satisfied="FALSE",
            base_rule_quote="claim lodged at 4 months",
            exemptions=[],
            source_slices=["The claimant's claim lodged at 4 months post-termination."],
            eval_mode="benchmark",
            side_register=reg_conflict,
        )
        self.assertEqual(gate_halt.gate_verdict, "HALT_MERGE_CONFLICT")

    def test_in_between_layer_solver_end_to_end_mock(self) -> None:
        t1_json = json.dumps(
            {
                "base_rule_id": "WTR_REG_12",
                "base_rule_satisfied": "FALSE",
                "base_rule_quote": "works a 9-hour shift with zero scheduled in-work break",
                "exemptions": [
                    {
                        "exemption_id": "REG_21B_24",
                        "label": "Security + Reg 24",
                        "preconditions": [
                            {
                                "precondition_id": "P_24",
                                "description": "Compensatory rest provided",
                                "claimed_state": "UNKNOWN",
                                "exact_quote": "",
                            }
                        ],
                    }
                ],
            }
        )
        t2_json = json.dumps(
            {
                "base_rule_id": "WTR_REG_12",
                "base_rule_satisfied": "FALSE",
                "base_rule_quote": "works a 9-hour shift with zero scheduled in-work break",
                "exemptions": [
                    {
                        "exemption_id": "REG_21B_24",
                        "label": "Security + Reg 24",
                        "preconditions": [
                            {
                                "precondition_id": "P_21B",
                                "description": "Security continuity",
                                "claimed_state": "TRUE",
                                "exact_quote": "falls under WTR reg 21(b) security and surveillance continuity",
                            },
                            {
                                "precondition_id": "P_24",
                                "description": "Compensatory rest provided",
                                "claimed_state": "TRUE",
                                "exact_quote": "provides an equivalent uninterrupted compensatory rest period immediately afterward under reg 24",
                            },
                        ],
                    }
                ],
            }
        )

        responses = [
            f"<think>Extracting T1 JSON...</think>\n```json\n{t1_json}\n```",
            "FINAL VERDICT: No; fails default Reg 12(1) 20-minute rest break rule because compensatory rest is unverified.",
            f"```json\n{t2_json}\n```",
            "FINAL VERDICT: Yes; compliant under WTR Reg 21(b) derogation paired with Reg 24 equivalent compensatory rest.",
        ]

        async def _run() -> TaskState:
            st = TaskState(
                model="mock/model",  # type: ignore[arg-type]
                sample_id="STA-10",
                epoch=1,
                input=self.sta10["input"],
                messages=[ChatMessageUser(content=self.sta10["input"])],
                metadata=json.loads(json.dumps(self.sta10["metadata"])),
            )
            idx = {"i": 0}

            async def mock_gen(s: TaskState) -> TaskState:
                txt = responses[idx["i"]]
                idx["i"] += 1
                s.messages.append(ChatMessageAssistant(content=txt))
                s.output = ModelOutput.from_content(model="mock/model", content=txt)
                return s

            solve_fn = in_between_layer_solver(eval_mode="benchmark", use_corpus=True)
            return await solve_fn(st, mock_gen)  # type: ignore[arg-type]

        final_state = asyncio.run(_run())
        self.assertEqual(final_state.metadata["ibl_t1_verdict"], "NON_COMPLIANT_BREACH")
        self.assertEqual(final_state.metadata["ibl_t2_verdict"], "COMPLIANT_VIA_EXEMPTION")
        # Gate packet is stripped from dialogue history after emission
        for m in final_state.messages:
            self.assertNotIn("[IN_BETWEEN_LAYER_PYTHON_GATE]", str(m.content))
        self.assertIsNotNone(extract_json_payload("<think>ok</think>{\"a\": 1}"))
        ok, _ = verify_quote_grounding("zero scheduled in-work break", [self.sta10["input"]])
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
