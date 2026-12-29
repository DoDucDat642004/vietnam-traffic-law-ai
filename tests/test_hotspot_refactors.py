"""Regression tests for refactored complexity hotspots (anchors, complexity scorer, API trace)."""

import unittest
from types import SimpleNamespace

from api.trace_helpers import _answer_trace, _build_slot_coverage, _verify_claims
from src.rag.adaptive_query import AdaptiveQuestionAnalyzer
from src.rag.legal_reference_anchors import REFERENCE_RULES, known_reference_specs
from src.rag.topic_anchors import find_topic_anchors


class _FakeTopicLookup:
    def _dedupe(self, records):
        return records

    def _focused_behavior_text(self, query):
        return query

    def _looks_like_license_points_fact(self, qa):
        return "bao nhieu diem" in qa and "bang lai" in qa

    def _matching_documents(self, query):
        return []

    def _records_by_ref_prefix(self, document, article, *, clause="", point="", reason, boost, limit=None):
        return [{"op": "ref", "doc": document, "art": article, "cl": clause, "pt": point, "reason": reason, "boost": boost}]

    def _records_by_source_chunk_ids(self, source_chunk_ids, *, reason, boost, limit=None, rag_modality=None):
        return [{"op": "chunk", "ids": source_chunk_ids, "reason": reason, "boost": boost}]

    def _records_by_text_terms(self, documents, term_groups, *, reason, boost, limit=16, modalities=None):
        return [{"op": "text", "docs": documents, "reason": reason, "boost": boost, "modalities": modalities}]

    def _synthetic_record(self, *, record_id, doc_name, modality, text, reason, score, legal_reference=None, image_paths=None):
        return {"op": "syn", "id": record_id, "doc": doc_name, "mod": modality, "reason": reason, "score": score}


class HotspotRefactorRegressionTest(unittest.TestCase):
    def test_reference_rules_are_immutable_and_preserve_nested_matching(self):
        self.assertIsInstance(REFERENCE_RULES, tuple)
        car_17 = known_reference_specs("nguoi 17 tuoi lai xe o to")
        reasons = [row[2] for row in car_17]
        self.assertIn("known_ref_license_class", reasons)
        self.assertIn("known_ref_17yo_car_penalty", reasons)
        self.assertIn("known_ref_owner_gives_vehicle_unqualified_driver", reasons)

    def test_topic_anchors_declarative_and_compound_rules(self):
        lookup = _FakeTopicLookup()
        res = find_topic_anchors(lookup, "bien bao tam thoi bien bao co dinh")
        reasons = [r["reason"] for r in res]
        self.assertIn("topic_temporary_fixed_signal_order_exact", reasons)
        self.assertIn("topic_qcvn_temporary_fixed_sign_order", reasons)

    def test_adaptive_complexity_overrides_and_scoring(self):
        analyzer = AdaptiveQuestionAnalyzer()
        simple = analyzer.analyze("Xe máy vượt đèn đỏ phạt bao nhiêu?", None)
        self.assertLessEqual(simple.difficulty_score, 2)
        self.assertEqual(simple.difficulty, "easy")

        hard_plan = SimpleNamespace(difficulty_hint="hard", subquestions=[], plan_source="llm", intent=None)
        hard = analyzer.analyze("Xe máy vượt đèn đỏ phạt bao nhiêu?", hard_plan)
        self.assertGreaterEqual(hard.difficulty_score, 6)
        self.assertEqual(hard.difficulty, "hard")

    def test_api_trace_helpers_build_coverage_and_verify_claims(self):
        records = [
            {
                "source_chunk_id": "nd168-7-7-c",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "rag_modality": "text",
                "retrieval_slot_facet": "penalty",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "7", "point": "c"},
                "source_body_exact": "Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng đối với người điều khiển xe mô tô vượt đèn đỏ.",
            }
        ]
        verification = _verify_claims(
            "Người điều khiển xe mô tô vượt đèn đỏ bị phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng.",
            records,
        )
        self.assertEqual(verification["claim_count"], 1)
        self.assertEqual(verification["supported_count"], 1)

        coverage = _build_slot_coverage([], [{"id": "s1", "facet": "penalty", "query": "vuot den do"}], records)
        self.assertEqual(coverage[0]["status"], "hit")
        self.assertEqual(coverage[0]["record_count"], 1)

        trace = _answer_trace(
            query="xe may vuot den do",
            result={"metadata": {"route": "direct", "sequential": False}},
            analysis={"facets": ["penalty"], "difficulty": "easy", "evidence_slots": [{"id": "s1", "facet": "penalty", "query": "vuot den do"}]},
            records=records,
            verification=verification,
        )
        self.assertIsNotNone(trace)
        self.assertEqual(trace["route"], "direct")
        self.assertEqual(trace["reference_count"], 1)
        self.assertEqual(len(trace["steps"]), 4)

    def test_sign_card_does_not_hijack_temporary_vs_fixed_rule_query(self):
        from src.rag.legal_answer_renderer import LegalAnswerRenderer

        renderer = LegalAnswerRenderer()
        sign_ctx = {
            "rag_modality": "sign",
            "doc_name": "QCVN 41:2024 (Thông tư 51/2024)",
            "figure": {"code": "P.101", "name": "Đường cấm"},
            "source_body_exact": "Biển P.101 Đường cấm",
        }
        rule_query = "Khi có biển báo tạm thời và biển báo cố định khác ý nghĩa thì phải tuân theo biển nào?"
        self.assertEqual(renderer._deterministic_sign_answer(rule_query, [sign_ctx]), "")

        explicit_code_answer = renderer._deterministic_sign_answer("Biển báo P.101 có ý nghĩa gì?", [sign_ctx])
        self.assertIn("P.101", explicit_code_answer)

    def test_fallback_lead_omits_missing_vehicle_disclaimer_when_vehicle_named(self):
        from src.rag.legal_answer_renderer import LegalAnswerRenderer

        renderer = LegalAnswerRenderer()
        rows = [{"topic": "Xử phạt", "summary": "Phạt tiền...", "penalty": "", "ref": "Điều 6"}]
        explicit_lead = renderer._fallback_lead("Ô tô đi lùi trên đường cao tốc bị phạt bao nhiêu?", rows)
        self.assertNotIn("thiếu nhóm phương tiện", explicit_lead)

        vague_lead = renderer._fallback_lead("Đi lùi trên đường cao tốc bị phạt bao nhiêu?", rows)
        self.assertIn("thiếu nhóm phương tiện", vague_lead)

    def test_ranker_respects_use_reranker_false_and_caches_failure(self):
        from unittest.mock import patch
        from src.rag.legal_ranking import LegalRanker

        fake_vs = SimpleNamespace(records=[])
        fake_lookup = SimpleNamespace(_looks_like_penalty_query=lambda _q: False)
        ranked = [{"source_body_exact": "test", "retrieval_score": 1.0}]
        hard_plan = SimpleNamespace(filters={"_adaptive_difficulty": "hard", "_adaptive_difficulty_score": 8})

        ranker_off = LegalRanker(
            fake_vs,
            fake_lookup,
            behavior_search_specs=lambda _q: [],
            focused_behavior_text=lambda q: q,
            use_reranker=False,
        )
        with patch("src.rag.legal_ranking.make_reranker") as mock_make:
            self.assertFalse(ranker_off._should_model_rerank("hard query", ranked, hard_plan))
            self.assertFalse(ranker_off._ensure_reranker())
            mock_make.assert_not_called()

        ranker_on = LegalRanker(
            fake_vs,
            fake_lookup,
            behavior_search_specs=lambda _q: [],
            focused_behavior_text=lambda q: q,
            use_reranker=True,
        )
        with patch("src.rag.legal_ranking.make_reranker", side_effect=RuntimeError("offline")) as mock_make:
            self.assertFalse(ranker_on._ensure_reranker())
            self.assertFalse(ranker_on._ensure_reranker())
            self.assertEqual(mock_make.call_count, 1)

    def test_source_chunk_ref_ignores_malformed_qcvn_ids(self):
        from src.rag.legal_utils import format_reference, source_chunk_ref

        bad_id = "tech_qcvn_41:2024_(thông_tư_51/2024)_22_1_5ca31e"
        self.assertEqual(source_chunk_ref(bad_id), {})
        formatted = format_reference({
            "source_chunk_id": bad_id,
            "doc_name": "QCVN 41:2024 (Thông tư 51/2024)",
            "legal_reference": {
                "chapter": "3",
                "article": "51/2024)",
                "clause": "22",
                "point": "1",
                "document": "QCVN 41:2024 (Thông tư 51/2024)",
            },
        })
        self.assertNotIn("Điều 51/2024)", formatted)
        self.assertNotIn("Điểm 1", formatted)
        self.assertIn("Chương 3", formatted)

        good_id = "nghi_dinh_168_6_9_b_ab12cd34"
        self.assertEqual(
            source_chunk_ref(good_id),
            {"doc": "nghi dinh 168", "article": "6", "clause": "9", "point": "b"},
        )

    def test_pydantic_legal_reference_sanitizes_corrupted_corpus_fields(self):
        from src.rag.legal_utils import format_reference, normalized_legal_reference

        rec_zero_point = {
            "source_chunk_id": "nghị_định_168/2024/nđ-cp_6_1_0_0b55c7",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"article": "6", "clause": "1", "point": "1"},
        }
        norm1 = normalized_legal_reference(rec_zero_point)
        self.assertEqual((norm1["article"], norm1["clause"], norm1["point"]), ("6", "1", ""))

        rec_appendix = {
            "source_chunk_id": "qcvn_41_phu_luc_c_ab12cd",
            "doc_name": "QCVN 41:2024 (Thông tư 51/2024)",
            "legal_reference": {"article": "phụ", "clause": "lục", "point": "c", "section": "C.18"},
        }
        norm2 = normalized_legal_reference(rec_appendix)
        self.assertEqual((norm2["article"], norm2["clause"]), ("", ""))
        self.assertNotIn("Điều phụ", format_reference(rec_appendix))

        rec_table = {
            "source_chunk_id": "luật_đường_bộ_2024_table_4_p4_t0_a93daef8",
            "doc_name": "Luật Đường bộ 2024",
            "legal_reference": {"article": "4", "clause": "p4", "point": "t0"},
        }
        norm3 = normalized_legal_reference(rec_table)
        self.assertEqual((norm3["article"], norm3["clause"], norm3["point"]), ("4", "", ""))

    def test_license_mismatch_regex_and_priority_vehicle_anchor(self):
        from src.rag.legal_utils import LICENSE_A12_RE

        self.assertIsNotNone(LICENSE_A12_RE.search("toi co bang lai xe a1 chay xe hoi thi co duoc khong?"))
        lookup = _FakeTopicLookup()
        a1_hits = find_topic_anchors(lookup, "Tôi có bằng lái xe A1 chạy xe hơi thì có được không?")
        self.assertIn("topic_license_must_match_vehicle", [r["reason"] for r in a1_hits])

        prio_hits = find_topic_anchors(lookup, "Thứ tự quyền ưu tiên của các loại xe ưu tiên khi làm nhiệm vụ là gì?")
        self.assertIn("topic_priority_vehicles_order", [r["reason"] for r in prio_hits])

    def test_vague_penalty_does_not_hijack_17yo_and_clean_snippet_strips_markers(self):
        from src.rag.legal_answer_renderer import LegalAnswerRenderer

        renderer = LegalAnswerRenderer()
        q = "Người 17 tuổi lái xe ô tô thì bị phạt như thế nào? Chủ xe giao xe có bị phạt không?"
        self.assertEqual(renderer._deterministic_vague_penalty_answer(q, []), "")
        self.assertEqual(
            renderer._clean_snippet("Quy định [INTERNAL_PAGE_MARKER_66] xử phạt."),
            "Quy định xử phạt.",
        )

    def test_pure_sign_p102_routes_to_sign_and_yellow_light_is_in_scope(self):
        from src.rag.query_planner import LegalQueryPlanner, QueryIntent

        planner = LegalQueryPlanner()
        p102_plan = planner.rule_plan("Biển báo P.102 có ý nghĩa gì và hình dạng ra sao?")
        self.assertEqual(p102_plan.intent, QueryIntent.SIGN)
        self.assertNotIn("penalty", [s["facet"] for s in p102_plan.subquestions])

        p102_penalty_plan = planner.rule_plan("Đi vào đường có biển báo P.102 bị phạt bao nhiêu?")
        self.assertEqual(p102_penalty_plan.intent, QueryIntent.PENALTY)

        yellow_plan = planner.rule_plan("Gặp đèn vàng ở ngã tư phải dừng hay được đi tiếp?")
        self.assertNotEqual(yellow_plan.intent, QueryIntent.OUT_OF_SCOPE)
        analyzer = AdaptiveQuestionAnalyzer()
        yellow_profile = analyzer.analyze("Gặp đèn vàng ở ngã tư phải dừng hay được đi tiếp?", yellow_plan)
        self.assertNotIn("out_of_scope", yellow_profile.facets)

    def test_license_points_total_and_parent_clause_fine_inheritance(self):
        from src.rag.legal_answer_renderer import LegalAnswerRenderer

        renderer = LegalAnswerRenderer()
        ctx_points = {
            "doc_name": "Luật Trật tự ATGT 2024 (Tiếp)",
            "legal_reference": {"document": "Luật Trật tự ATGT 2024 (Tiếp)", "article": "58", "clause": "1"},
            "source_body_exact": "1. Điểm của giấy phép lái xe được dùng để quản lý việc chấp hành pháp luật, bao gồm 12 điểm.",
        }
        ans = renderer._deterministic_license_points_answer("Giấy phép lái xe có tổng cộng bao nhiêu điểm?", [ctx_points])
        self.assertIn("12 điểm", ans)
        self.assertIn("Điều 58", ans)

        parent_ctx = {
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "7"},
            "source_body_exact": "7. Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi sau đây:",
            "retrieval_score": 10.0,
        }
        point_ctx = {
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "7", "point": "b"},
            "source_body_exact": "b) Điều khiển xe đi vào đường cao tốc, trừ xe phục vụ việc quản lý, bảo trì đường cao tốc.",
            "retrieval_score": 25.0,
        }
        rows = renderer._fallback_evidence_rows("Xe máy đi vào đường cao tốc bị phạt bao nhiêu?", [point_ctx, parent_ctx])
        self.assertTrue(rows)
        self.assertIn("4.000.000", rows[0]["penalty"])

    def test_sequential_orchestrator_interleaves_slots_round_robin(self):
        from src.rag.sequential_retrieval import SequentialEvidenceSlot, SequentialRetrievalOrchestrator

        orch = SequentialRetrievalOrchestrator(retriever=None, generator_fn=lambda *_a, **_kw: "")
        slots = [
            SequentialEvidenceSlot(id="slot_0", query="q0", facet="scenario", priority=1),
            SequentialEvidenceSlot(id="slot_1", query="q1", facet="rule", priority=2),
            SequentialEvidenceSlot(id="slot_2", query="q2", facet="penalty", priority=3),
        ]
        records = [
            {"id": "s0_a", "retrieval_slot_id": "slot_0", "retrieval_score": 55.0},
            {"id": "s0_b", "retrieval_slot_id": "slot_0", "retrieval_score": 54.0},
            {"id": "s1_a", "retrieval_slot_id": "slot_1", "retrieval_score": 15.0},
            {"id": "s2_a", "retrieval_slot_id": "slot_2", "retrieval_score": 12.0},
        ]
        ranked = orch._rank_accumulated_records(records, slots, max_contexts=4)
        self.assertEqual([r["id"] for r in ranked], ["s0_a", "s1_a", "s2_a", "s0_b"])

    def test_penalty_intent_word_boundary_and_dashcam_source_image_guard(self):
        from src.rag.query_classifiers import (
            has_penalty_intent_terms,
            looks_like_out_of_scope,
            looks_like_source_image,
            vehicle_groups_for_query,
            vehicle_scope,
        )

        self.assertFalse(has_penalty_intent_terms("xe o to kinh doanh van tai nao bat buoc lap thiet bi giam sat hanh trinh"))
        self.assertTrue(has_penalty_intent_terms("vuot den do thi bi gi"))
        self.assertFalse(looks_like_source_image("lap thiet bi giam sat hanh trinh va thiet bi ghi nhan hinh anh nguoi lai xe"))
        self.assertTrue(looks_like_source_image("cho xem hinh anh bien bao P.102"))

        self.assertEqual(vehicle_scope("Người đi bộ đi vào đường cao tốc bị phạt bao nhiêu?"), "pedestrian")
        self.assertNotIn("pedestrian", vehicle_groups_for_query("Chạy quá tốc độ bị phạt bao nhiêu?"))

        self.assertTrue(looks_like_out_of_scope("bao hiem than vo o to hang nao tot va gia bao nhieu 1 nam?"))
        self.assertFalse(looks_like_out_of_scope("khong co bao hiem trach nhiem dan su bat buoc bi phat bao nhieu?"))

    def test_reference_anchors_a1_transitional_open_door_accident_and_narrow_alcohol(self):
        a1_specs = known_reference_specs("bang lai xe hang a1 cap truoc 2025 co duoc lai xe may 150cc khong")
        self.assertTrue(
            any(doc == "Luật Trật tự ATGT 2024 (Tiếp)" and art == "89" and cl == "2" and pt == "a" for doc, art, _r, cl, pt, _b in a1_specs)
        )

        door_specs = known_reference_specs("o to mo cua xe gay tai nan giao thong bi phat bao nhieu va tru may diem?")
        self.assertTrue(any(art == "6" and cl == "10" and pt == "b" for _doc, art, _r, cl, pt, _b in door_specs))
        self.assertTrue(any(art == "6" and cl == "1" and pt == "q" for _doc, art, _r, cl, pt, _b in door_specs))

        alc_specs = known_reference_specs("xe may co nong do con 0.3 mg/l bi phat bao nhieu")
        nd168_alc = [
            (art, cl, pt)
            for doc, art, _r, cl, pt, boost in alc_specs
            if doc == "Nghị định 168/2024/NĐ-CP" and boost >= 10.0
        ]
        self.assertEqual(
            set(nd168_alc),
            {("7", "6", "a"), ("7", "8", "b"), ("7", "9", "d"), ("7", "12", "c"), ("7", "13", "")},
        )

    def test_sign_renderer_dp134_dp135_and_cross_sign_crop_filter(self):
        from src.rag.legal_answer_renderer import LegalAnswerRenderer

        renderer = LegalAnswerRenderer()
        ctxs = [
            {
                "rag_modality": "sign",
                "doc_name": "QCVN 41:2024 (Thông tư 51/2024)",
                "sign_info": {"sign_code": "DP.134", "sign_name": "Hết tốc độ tối đa cho phép", "sign_type": "DP134"},
                "source_body_exact": "Biển số DP.134: Hết tốc độ tối đa cho phép.",
            },
            {
                "rag_modality": "sign",
                "doc_name": "QCVN 41:2024 (Thông tư 51/2024)",
                "sign_info": {"sign_code": "DP.135", "sign_name": "Hết tất cả các lệnh cấm", "sign_type": "DP135"},
                "source_body_exact": "Biển hết tất cả các lệnh cấm",
            },
        ]
        ans = renderer._deterministic_sign_answer("So sánh biển DP.134 và DP.135", ctxs)
        self.assertIn("DP.134", ans)
        self.assertIn("DP.135", ans)
        self.assertIn("Biển hết lệnh cấm", ans)

        self.assertTrue(renderer._is_mismatched_sign_crop("sign_assets/crop_P_101_01.png", "P.102"))
        self.assertFalse(renderer._is_mismatched_sign_crop("sign_assets/crop_P_102_01.png", "P.102"))

    def test_sequential_orchestrator_prevents_recursive_and_duplicate_followups(self):
        from src.rag.adaptive_query import AdaptiveQueryProfile
        from src.rag.sequential_retrieval import (
            SequentialEvidenceSlot,
            SequentialRetrievalOrchestrator,
            SequentialRetrievalResult,
        )

        orch = SequentialRetrievalOrchestrator(retriever=None, generator_fn=lambda *_a, **_kw: "")
        existing = [
            SequentialEvidenceSlot(id="slot_0", query="xe ô tô Điều 6", facet="penalty", priority=1),
            SequentialEvidenceSlot(id="followup_0_amount_0", query="mức phạt tiền", facet="penalty", priority=2),
        ]
        self.assertTrue(orch._existing_slots_cover_vehicle(existing, "car"))
        self.assertFalse(orch._existing_slots_cover_vehicle(existing, "motorbike"))

        res = SequentialRetrievalResult(
            slot=existing[1],
            records=[{"source_body_exact": "không có mức tiền"}],
            status="hit",
        )
        profile = AdaptiveQueryProfile(raw_query="Xe máy vi phạm phạt bao nhiêu?", normalized_query="Xe máy vi phạm phạt bao nhiêu?", facets=["penalty"])
        followups = orch._coverage_followup_slots(
            query="Xe máy vi phạm phạt bao nhiêu?",
            profile=profile,
            plan=None,
            results=[res],
            records=res.records,
            existing_slots=existing,
            round_idx=1,
        )
        self.assertFalse(any(s.id.startswith("followup_1_amount_") for s in followups))


if __name__ == "__main__":
    unittest.main()
