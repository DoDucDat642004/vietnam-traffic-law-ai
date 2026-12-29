import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from src.rag.legal_utils import (
    SIGN_CODE_RE,
    ascii_lower,
    extract_explicit_legal_refs,
    looks_like_statutory_fine_cap_query,
)
from src.rag.query_classifiers import (
    focused_slot_query,
    has_penalty_intent_terms,
    is_non_driver_penalty_query,
    looks_like_aggregation,
    looks_like_definition_query,
    looks_like_document_overview,
    looks_like_legal_detail,
    looks_like_license_points_fact,
    looks_like_out_of_scope,
    looks_like_penalty_behavior,
    looks_like_priority_query,
    looks_like_procedure_query,
    looks_like_source_image,
    looks_like_speed_query,
    looks_like_table_query_norm,
    vehicle_article_hint,
    vehicle_groups_for_query,
    vehicle_label,
    vehicle_scope,
)

logger = logging.getLogger("AdaptiveQuestionAnalyzer")

@dataclass
class AdaptiveQueryProfile:
    """
    Holds the diagnostic profile of a user query.
    """
    raw_query: str
    normalized_query: str
    intent: str = "general"
    facets: List[str] = field(default_factory=list)
    difficulty: str = "easy"
    difficulty_label: str = "Dễ"
    difficulty_score: int = 0
    difficulty_reason: str = ""
    max_wait_seconds: int = 15
    evidence_slots: List[Dict[str, Any]] = field(default_factory=list)
    retrieval_budget: Dict[str, int] = field(default_factory=dict)
    decomposition_source: str = "rule"

    def public_summary(self) -> Dict[str, Any]:
        """Provides a safe dictionary representation for API responses."""
        return {
            "intent": self.intent,
            "facets": self.facets,
            "difficulty": self.difficulty,
            "difficulty_label": self.difficulty_label,
            "difficulty_score": self.difficulty_score,
            "difficulty_reason": self.difficulty_reason,
            "max_wait_seconds": self.max_wait_seconds,
            "retrieval_budget": self.retrieval_budget,
            "evidence_slots": self.evidence_slots,
            "decomposition_source": self.decomposition_source
        }

class AdaptiveQuestionAnalyzer:
    """
    Analyzes legal queries to optimize retrieval strategies.
    Supports Laws, Decrees, Circulars, and Technical Regulations (QCVN).
    """

    DOC_KEYWORDS = {
        "Nghị định 168/2024/NĐ-CP": ["phat", "xu phat", "muc phat", "tru diem", "tuoc bang"],
        "Luật Trật tự ATGT 2024": ["quy tac", "tin hieu", "lan duong", "bien bao", "giay phep", "bang lai"],
        "QCVN 41:2024 (Thông tư 51/2024)": ["hinh dang", "mau sac", "y nghia bien", "vach ke duong", "dao an toan"],
        "Thông tư 35/2024/TT-BGTVT": ["dao tao", "sat hach", "cap bang", "ly thuyet", "thuc hanh"],
        "Nghị định 336/2025/NĐ-CP": ["kinh doanh van tai", "ben xe", "taxi", "thu phi"],
    }

    def analyze(self, query: str, plan: Any) -> AdaptiveQueryProfile:
        """
        Performs a multi-faceted analysis of the query.
        """
        q_norm = query.strip()
        qa = ascii_lower(q_norm)

        slots = self._decompose(q_norm, qa, plan)
        facets = self._facets_from_slots(slots)
        score, reasons = self._calculate_complexity(q_norm, qa, plan, facets, len(slots))
        
        difficulty, label, wait, budget = self._determine_budget(score)
        intent = getattr(getattr(plan, "intent", None), "value", None) or self._intent_from_facets(facets)
        source = getattr(plan, "plan_source", "rule") if plan else "rule"
        
        return AdaptiveQueryProfile(
            raw_query=query,
            normalized_query=q_norm,
            intent=intent,
            facets=facets,
            difficulty=difficulty,
            difficulty_label=label,
            difficulty_score=score,
            difficulty_reason="; ".join(reasons) or "Câu hỏi rõ ràng.",
            max_wait_seconds=wait,
            evidence_slots=slots,
            retrieval_budget=budget,
            decomposition_source=source,
        )

    _VEHICLE_TERMS: Tuple[str, ...] = (
        "o to", "xe hoi", "xe con", "xe tai", "xe khach",
        "xe may", "mo to", "gan may", "may chuyen dung", "xe dap", "tho so",
        "nguoi di bo", "di bo",
    )

    _FACET_COMPLEXITY_WEIGHTS: Tuple[Tuple[str, int, str], ...] = (
        ("scenario", 2, "Có tình huống thực tế cần bóc tách theo diễn biến"),
        ("priority", 2, "Có yếu tố quyền ưu tiên/nhường đường"),
        ("source_image", 1, "Cần truy xuất ảnh căn cứ từ văn bản gốc"),
        ("document_overview", 2, "Cần thống kê cấu trúc văn bản thay vì tìm kiếm ngữ nghĩa thông thường"),
        ("legal_detail", 4, "Cần gom đầy đủ toàn bộ cấu trúc điều/khoản/điểm"),
    )

    def _calculate_complexity(
        self,
        q: str,
        qa: str,
        plan: Any,
        facets: List[str],
        slot_count: int,
    ) -> Tuple[int, List[str]]:
        """Heuristic complexity scoring based on length, entities, and keywords."""
        score, reasons = self._score_length_and_structure(q, facets, slot_count)
        sig_score, sig_reasons = self._score_query_signals(q, qa, facets)
        facet_score, facet_reasons = self._score_facet_weights(qa, facets)
        score += sig_score + facet_score
        reasons.extend(sig_reasons)
        reasons.extend(facet_reasons)
        if "out_of_scope" in facets:
            score = max(score, 1)
            reasons.append("Câu hỏi nằm ngoài phạm vi luật giao thông đường bộ")
        score, reasons = self._apply_complexity_overrides(q, qa, plan, facets, slot_count, score, reasons)
        return min(score, 12), list(dict.fromkeys(reasons))

    def _score_length_and_structure(
        self, q: str, facets: List[str], slot_count: int
    ) -> Tuple[int, List[str]]:
        score = 0
        reasons: List[str] = []
        word_count = len(q.split())
        if word_count > 35:
            score += 4
            reasons.append("Câu hỏi rất dài, nhiều dữ kiện")
        elif word_count > 22:
            score += 3
            reasons.append("Câu hỏi dài, nhiều chi tiết")
        elif word_count > 12:
            score += 1

        meaningful_facets = [facet for facet in facets if facet != "general"]
        if len(meaningful_facets) >= 3:
            score += 4
            reasons.append("Cần kết hợp nhiều loại căn cứ pháp lý")
        elif len(meaningful_facets) == 2:
            score += 2
            reasons.append("Câu hỏi có nhiều nhánh pháp lý")

        if slot_count >= 4:
            score += 3
            reasons.append("Planner đã tách thành nhiều câu hỏi con")
        elif slot_count >= 2:
            score += 2
            reasons.append("Cần truy vấn tuần tự nhiều câu hỏi con")
        return score, reasons

    def _score_query_signals(self, q: str, qa: str, facets: List[str]) -> Tuple[int, List[str]]:
        score = 0
        reasons: List[str] = []
        has_vehicle_scope = any(term in qa for term in self._VEHICLE_TERMS)
        penalty_like = "penalty" in facets or has_penalty_intent_terms(qa)
        if (
            penalty_like
            and "aggregation" not in facets
            and not has_vehicle_scope
            and not self._is_non_driver_penalty_query(qa)
            and any(term in qa for term in ("xe", "phuong tien", "chay", "toc do", "bien", "p127", "p.127", "tat ca", "toan bo"))
        ):
            score += 4
            reasons.append("Câu hỏi xử phạt chưa nêu loại phương tiện nên phải bao phủ nhiều nhóm xe")

        if any(term in qa for term in ("toc do", "qua toc", "p127", "p.127")) and not re.search(r"\d+(?:[.,]\d+)?\s*km/?h", qa):
            score += 2
            reasons.append("Câu hỏi tốc độ chưa nêu ngưỡng km/h cụ thể")

        signal_checks = (
            (bool(SIGN_CODE_RE.search(q)), 2, "Chứa mã hiệu biển báo"),
            (bool(extract_explicit_legal_refs(q)), 2, "Có tham chiếu điều/khoản pháp luật cụ thể"),
            (len(re.findall(r"\b\d+(?:[.,]\d+)?\b", qa)) >= 2, 1, "Có nhiều dữ kiện số cần đối chiếu"),
            (any(k in qa for k in ("tong hop", "tong cong", "tong hau qua", "cong don", "vua", "dong thoi", "cung luc")), 3, "Yêu cầu tổng hợp nhiều hành vi"),
            (any(k in qa for k in ("neu", "truong hop", "so sanh", "khac nhau", "ngoai ra", "trong khi")), 2, "Có điều kiện hoặc yêu cầu so sánh"),
        )
        for matched, delta, reason in signal_checks:
            if matched:
                score += delta
                reasons.append(reason)
        return score, reasons

    def _score_facet_weights(self, qa: str, facets: List[str]) -> Tuple[int, List[str]]:
        score = 0
        reasons: List[str] = []
        for facet, delta, reason in self._FACET_COMPLEXITY_WEIGHTS:
            if facet in facets:
                score += delta
                reasons.append(reason)
        if "aggregation" in facets:
            score += 3
            reasons.append("Cần thống kê/tổng hợp trên nhiều bản ghi thay vì trả lời một đoạn luật")
            if self._looks_like_sanction_catalog(qa):
                score += 2
                reasons.append("Cần quét danh mục chế tài trên toàn bộ bản ghi phù hợp")
        return score, reasons

    def _apply_complexity_overrides(
        self,
        q: str,
        qa: str,
        plan: Any,
        facets: List[str],
        slot_count: int,
        score: int,
        reasons: List[str],
    ) -> Tuple[int, List[str]]:
        if self._is_simple_vehicle_penalty_query(q, qa, facets, slot_count):
            score = min(score, 2)
            reasons = [
                reason for reason in reasons
                if reason not in {
                    "Câu hỏi có nhiều nhánh pháp lý",
                    "Cần truy vấn tuần tự nhiều câu hỏi con",
                }
            ]
            reasons.append("Câu hỏi xử phạt một hành vi, đã rõ nhóm phương tiện")

        if looks_like_statutory_fine_cap_query(qa):
            score = min(score, 2)
            reasons = ["Câu hỏi tra cứu trực tiếp trần phạt tiền được văn bản quy định"]

        difficulty_hint = str(getattr(plan, "difficulty_hint", "") or "").lower()
        if difficulty_hint == "hard":
            score = max(score, 6)
            reasons.append("AI planner đánh giá là câu hỏi khó")
        elif difficulty_hint == "medium":
            score = max(score, 3)
            reasons.append("AI planner đánh giá là câu hỏi trung bình")
        return score, reasons

    def _is_simple_vehicle_penalty_query(self, q: str, qa: str, facets: List[str], slot_count: int) -> bool:
        meaningful = {facet for facet in facets if facet != "general"}
        if not meaningful or not meaningful.issubset({"rule", "penalty"}):
            return False
        if not self._vehicle_scope(q):
            return False
        if slot_count > 2:
            return False
        behavior_count = len([
            code for code, terms, _description, facet in self._known_behavior_patterns()
            if facet == "penalty" and any(term in qa for term in terms)
        ])
        return behavior_count <= 1

    def _determine_budget(self, score: int) -> Tuple[str, str, int, Dict[str, int]]:
        """Maps complexity score to retrieval resource allocation."""
        profile = os.getenv("RAG_PROFILE", "balanced").strip().lower()
        if profile in {"fast", "speed", "lite"}:
            if score >= 5:
                return "hard", "Khó", 75, {"top_k": 28, "expand_depth": 2, "evidence_slot_top_k": 8, "max_contexts": 34, "max_images": 12}
            if score >= 3:
                return "medium", "Trung bình", 45, {"top_k": 18, "expand_depth": 1, "evidence_slot_top_k": 6, "max_contexts": 22, "max_images": 8}
            return "easy", "Dễ", 25, {"top_k": 12, "expand_depth": 1, "evidence_slot_top_k": 4, "max_contexts": 12, "max_images": 5}
        if profile in {"deep", "accurate", "accuracy"}:
            if score >= 5:
                return "hard", "Khó", 90, {"top_k": 64, "expand_depth": 5, "evidence_slot_top_k": 14, "max_contexts": 90, "max_images": 40}
            if score >= 3:
                return "medium", "Trung bình", 55, {"top_k": 24, "expand_depth": 3, "evidence_slot_top_k": 7, "max_contexts": 28, "max_images": 18}
            return "easy", "Dễ", 30, {"top_k": 14, "expand_depth": 2, "evidence_slot_top_k": 5, "max_contexts": 16, "max_images": 10}

        if score >= 5:
            return "hard", "Khó", 105, {"top_k": 44, "expand_depth": 3, "evidence_slot_top_k": 11, "max_contexts": 60, "max_images": 24}
        if score >= 3:
            return "medium", "Trung bình", 60, {"top_k": 24, "expand_depth": 2, "evidence_slot_top_k": 7, "max_contexts": 30, "max_images": 12}
        return "easy", "Dễ", 30, {"top_k": 14, "expand_depth": 1, "evidence_slot_top_k": 5, "max_contexts": 16, "max_images": 6}

    def _decompose(self, q: str, qa: str, plan: Any) -> List[Dict[str, Any]]:
        """Builds evidence slots from the planner, with rule fallback."""
        if looks_like_statutory_fine_cap_query(qa):
            return [{
                "facet": "definition",
                "query": q,
                "priority": 1,
                "reason": "Tra cứu trực tiếp điều khoản quy định trần phạt tiền.",
                "must_answer": True,
            }]
        plan_slots = self._sanitize_slots(getattr(plan, "subquestions", None), fallback_query=q)
        rule_slots = self._rule_decompose(q, qa)
        if plan_slots:
            return self._merge_slots(plan_slots, rule_slots, q=q, qa=qa)
        return rule_slots

    def _merge_slots(
        self,
        primary: List[Dict[str, Any]],
        secondary: List[Dict[str, Any]],
        *,
        q: str,
        qa: str,
    ) -> List[Dict[str, Any]]:
        """Keeps planner slots but adds high-recall rule slots for missed facets."""
        merged: List[Dict[str, Any]] = []
        for slot in [*primary, *secondary]:
            facet = str(slot.get("facet") or "general")
            if facet == "general" and any(str(existing.get("facet") or "") != "general" for existing in merged):
                continue
            if self._has_similar_slot(slot, merged):
                continue
            item = dict(slot)
            item["priority"] = self._safe_int(item.get("priority"), len(merged) + 1)
            merged.append(item)

        merged.sort(key=lambda item: int(item.get("priority") or 1))
        for idx, slot in enumerate(merged, start=1):
            slot["priority"] = idx
        return self._compact_simple_slots(merged, q=q, qa=qa)[:16]

    def _compact_simple_slots(self, slots: List[Dict[str, Any]], *, q: str, qa: str) -> List[Dict[str, Any]]:
        facets = {str(slot.get("facet") or "general") for slot in slots}
        complex_facets = {"scenario", "aggregation", "legal_detail", "document_overview", "table", "sign", "source_image", "priority", "procedure", "definition"}
        if facets & complex_facets:
            return slots
        if not self._vehicle_scope(q):
            return slots
        distinct_penalty_targets = {
            ascii_lower(focused_slot_query(str(slot.get("query") or "")))
            for slot in slots
            if str(slot.get("facet") or "general") == "penalty"
        }
        if len(distinct_penalty_targets) >= 2:
            return slots
        behavior_count = len([
            code for code, terms, _description, facet in self._known_behavior_patterns()
            if facet == "penalty" and any(term in qa for term in terms)
        ])
        if behavior_count > 1:
            return slots

        compacted: List[Dict[str, Any]] = []
        kept_rule = False
        kept_penalty = False
        for slot in slots:
            facet = str(slot.get("facet") or "general")
            if facet == "rule":
                if kept_rule:
                    continue
                kept_rule = True
            elif facet == "penalty":
                if kept_penalty:
                    continue
                kept_penalty = True
            compacted.append(slot)
        for idx, slot in enumerate(compacted, start=1):
            slot["priority"] = idx
        return compacted

    def _has_similar_slot(self, candidate: Dict[str, Any], slots: List[Dict[str, Any]]) -> bool:
        candidate_facet = str(candidate.get("facet") or "general")
        candidate_query = str(candidate.get("query") or "")
        candidate_focus = focused_slot_query(candidate_query)
        candidate_terms = set(re.findall(r"[a-z0-9đ]+", ascii_lower(candidate_focus)))
        candidate_vehicle = self._slot_vehicle_marker(candidate_focus)
        for slot in slots:
            if str(slot.get("facet") or "general") != candidate_facet:
                continue
            slot_query = str(slot.get("query") or "")
            slot_focus = focused_slot_query(slot_query)
            slot_vehicle = self._slot_vehicle_marker(slot_focus)
            if (candidate_vehicle or slot_vehicle) and candidate_vehicle != slot_vehicle:
                continue
            slot_terms = set(re.findall(r"[a-z0-9đ]+", ascii_lower(slot_focus)))
            if not candidate_terms or not slot_terms:
                continue
            overlap = len(candidate_terms & slot_terms) / max(1, len(candidate_terms | slot_terms))
            if overlap >= 0.62:
                return True
        return False

    def _slot_vehicle_marker(self, query: str) -> str:
        qa = ascii_lower(query)
        if "may chuyen dung" in qa:
            return "specialized"
        if any(term in qa for term in ["mo to", "xe mo to", "xe may", "gan may"]):
            return "motorbike"
        if any(term in qa for term in ["o to", "xe hoi", "xe con", "xe tai", "xe khach", "container"]):
            return "car"
        if any(term in qa for term in ["xe dap", "tho so"]):
            return "bicycle"
        return ""

    def _rule_decompose(self, q: str, qa: str) -> List[Dict[str, Any]]:
        """Rules-based decomposition into evidence slots."""
        slots: List[Dict[str, Any]] = []
        statutory_fine_cap = looks_like_statutory_fine_cap_query(qa)
        aggregation_like = self._looks_like_aggregation(qa)
        has_specific_behavior = any(
            term in qa
            for _code, terms, _description, _facet in self._known_behavior_patterns()
            for term in terms
        )

        if not SIGN_CODE_RE.search(q or "") and self._looks_like_out_of_scope(qa):
            return [{
                "facet": "out_of_scope",
                "query": f"Câu hỏi ngoài phạm vi luật giao thông đường bộ: {q}",
                "priority": 1,
                "reason": "Cần từ chối đúng phạm vi thay vì truy xuất nhầm nguồn.",
                "must_answer": True,
            }]

        if self._looks_like_document_overview(qa):
            slots.append({
                "facet": "document_overview",
                "query": q,
                "priority": 1,
                "reason": "Cần trả lời bằng thống kê cấu trúc văn bản, không chỉ tìm đoạn ngữ nghĩa.",
                "must_answer": True,
            })

        if aggregation_like:
            slots.append({
                "facet": "aggregation",
                "query": q,
                "priority": 1,
                "reason": "Cần tính toán trên nhiều bản ghi có cấu trúc, không ước lượng bằng ngôn ngữ.",
                "must_answer": True,
            })

        if self._looks_like_legal_detail(qa):
            slots.append({
                "facet": "legal_detail",
                "query": q,
                "priority": 1,
                "reason": "Cần lấy toàn bộ cấu trúc điều luật thay vì vài đoạn rời.",
                "must_answer": True,
            })

        if SIGN_CODE_RE.search(q or "") or ("bien" in qa and any(k in qa for k in ["hinh", "mau", "nhu the nao", "y nghia", "qcvn"])):
            slots.append({
                "facet": "sign",
                "query": q,
                "priority": 1,
                "reason": "Cần hiểu đúng biển báo/vạch kẻ trước khi kết luận."
            })

        if self._looks_like_table_query(qa):
            slots.append({
                "facet": "table",
                "query": q,
                "priority": 2,
                "reason": "Yêu cầu dữ liệu dạng bảng hoặc thông số"
            })

        if self._looks_like_source_image(qa):
            slots.append({
                "facet": "source_image",
                "query": f"Tìm ảnh trang gốc, hình, bảng hoặc phụ lục cho câu hỏi: {q}",
                "priority": 6,
                "reason": "Yêu cầu ảnh căn cứ từ văn bản gốc"
            })

        if looks_like_priority_query(qa):
            slots.append({
                "facet": "priority",
                "query": q,
                "priority": 2,
                "reason": "Yêu cầu xác định trường hợp ưu tiên"
            })

        if any(k in qa for k in ["tinh huong", "truong hop", "neu", "sau do", "dong thoi", "cung luc", "nga tu", "giao nhau", "vong xuyen"]):
            slots.append({
                "facet": "scenario",
                "query": q,
                "priority": 1,
                "reason": "Cần bóc tách diễn biến thực tế trước khi kết luận"
            })

        if any(k in qa for k in ["co duoc", "duoc phep", "quy dinh", "lan duong", "den do", "nguoc chieu"]):
            slots.append({
                "facet": "rule",
                "query": q,
                "priority": 3,
                "reason": "Yêu cầu xác định quy định nền"
            })

        if statutory_fine_cap or looks_like_definition_query(qa):
            slots.append({
                "facet": "definition",
                "query": q,
                "priority": 3,
                "reason": "Yêu cầu một quy định/khái niệm pháp lý tổng quát.",
                "must_answer": True,
            })

        penalty_like = has_penalty_intent_terms(qa, include_amount=True)
        if penalty_like and not statutory_fine_cap and not (aggregation_like and not has_specific_behavior):
            behavior_slots = self._known_behavior_slots(q, qa, start_priority=4)
            if not behavior_slots:
                behavior_slots = self._compound_penalty_slots(q, qa, start_priority=4)
            penalty_slots = behavior_slots or [{
                "facet": "penalty",
                "query": q,
                "priority": 4,
                "reason": "Yêu cầu tra cứu mức xử phạt",
                "must_answer": True,
            }]
            vehicle_slots = self._ambiguous_vehicle_penalty_slots(
                q,
                qa,
                start_priority=4 + len(penalty_slots),
            )
            slots.extend([*penalty_slots, *vehicle_slots])

        if self._looks_like_procedure_query(qa):
            slots.append({
                "facet": "procedure",
                "query": q,
                "priority": 5,
                "reason": "Yêu cầu thủ tục hành chính"
            })

        if not slots:
            slots.append({"facet": "general", "query": q, "priority": 1, "reason": "Truy xuất tổng hợp"})

        return sorted(slots, key=lambda item: int(item.get("priority") or 1))

    def _sanitize_slots(self, value: Any, *, fallback_query: str) -> List[Dict[str, Any]]:
        if not isinstance(value, list):
            return []
        allowed_facets = {
            "general",
            "rule",
            "penalty",
            "procedure",
            "sign",
            "table",
            "definition",
            "priority",
            "scenario",
            "source_image",
            "document_overview",
            "legal_detail",
            "aggregation",
            "out_of_scope",
        }
        slots: List[Dict[str, Any]] = []
        for idx, item in enumerate(value):
            if not isinstance(item, dict):
                continue
            query = str(item.get("query") or fallback_query).strip()
            if not query:
                continue
            facet = ascii_lower(str(item.get("facet") or "general")).replace(" ", "_")
            if facet not in allowed_facets:
                facet = "general"
            slots.append({
                "facet": facet,
                "query": query[:700],
                "priority": self._safe_int(item.get("priority"), idx + 1),
                "reason": str(item.get("reason") or "Nhánh truy vấn").strip()[:300],
                "must_answer": bool(item.get("must_answer", True)),
            })
        return sorted(slots, key=lambda item: int(item.get("priority") or 1))[:12]

    def _compound_penalty_slots(self, q: str, qa: str, *, start_priority: int) -> List[Dict[str, Any]]:
        if not any(marker in qa for marker in [" dong thoi ", " cung luc ", " vua ", " va "]):
            return []
        parts = [
            part.strip(" ,.;")
            for part in re.split(r"\s+(?:và|đồng thời|cùng lúc|kèm theo|rồi)\s+", q, flags=re.IGNORECASE)
            if part.strip(" ,.;")
        ]
        parts = [part for part in parts if self._looks_like_penalty_behavior(part)]
        if not (2 <= len(parts) <= 4):
            return []
        out = []
        for idx, part in enumerate(parts, start=start_priority):
            if len(part.split()) < 3:
                continue
            out.append({
                "facet": "penalty",
                "query": f"Tra cứu mức phạt, trừ điểm và biện pháp bổ sung cho riêng hành vi: {part}. Ngữ cảnh câu hỏi gốc: {q}",
                "priority": idx,
                "reason": "Tách riêng hành vi để tránh bỏ sót mức xử phạt",
                "must_answer": True,
            })
        return out[:4]

    _is_non_driver_penalty_query = staticmethod(is_non_driver_penalty_query)

    def _known_behavior_slots(self, q: str, qa: str, *, start_priority: int) -> List[Dict[str, Any]]:
        if self._is_non_driver_penalty_query(qa):
            return []
        matched = [
            (code, description, facet)
            for code, terms, description, facet in self._known_behavior_patterns()
            if any(term in qa for term in terms)
        ]
        if len(matched) < 2:
            return []
        slots: List[Dict[str, Any]] = []
        for code, description, facet in matched:
            if facet == "rule":
                subquery = f"Riêng vấn đề: {description}. Ngữ cảnh: {q}"
                reason = "Tách riêng điều kiện nền để không trộn với phần xử phạt."
            elif code == "accident":
                subquery = f"Riêng hành vi: {description}. Ngữ cảnh: {q}"
                reason = "Tách riêng hậu quả tai nạn vì có thể kéo theo nhiều nhánh trách nhiệm."
            else:
                subquery = f"Riêng hành vi: {description}. Ngữ cảnh: {q}"
                reason = "Tách riêng từng hành vi để không bỏ sót hoặc cộng sai mức xử phạt."
            slots.append({
                "facet": facet,
                "query": subquery,
                "priority": start_priority + len(slots),
                "reason": reason,
                "must_answer": True,
            })
        return slots[:8]

    def _known_behavior_patterns(self) -> List[Tuple[str, List[str], str, str]]:
        return [
            (
                "underage_license",
                ["chua du tuoi", "khong du tuoi", "chua du 18", "duoi 18", "duoi 16", "14 tuoi", "15 tuoi", "16 tuoi", "17 tuoi", "nguoi 17", "gplx hang a", "giay phep lai xe hang a"],
                "độ tuổi của người lái xe, điều kiện giấy phép lái xe và điều khiển phương tiện",
                "rule",
            ),
            (
                "underage_penalty",
                ["chua du tuoi", "khong du tuoi", "chua du 18", "duoi 18", "duoi 16", "14 tuoi", "15 tuoi", "16 tuoi", "17 tuoi", "nguoi 17"],
                "người chưa đủ tuổi điều khiển xe mô tô, xe gắn máy hoặc xe ô tô tham gia giao thông",
                "penalty",
            ),
            (
                "owner_handover",
                ["giao xe", "chu xe giao", "de nguoi khong du dieu kien", "chu phuong tien giao", "dung ten xe", "phat lay"],
                "chủ phương tiện giao xe hoặc để người không đủ điều kiện điều khiển xe tham gia giao thông",
                "penalty",
            ),
            (
                "red_light",
                ["vuot den do", "khong chap hanh tin hieu den", "den tin hieu giao thong", "den do"],
                "vượt đèn đỏ hoặc không chấp hành tín hiệu đèn giao thông",
                "penalty",
            ),
            (
                "alcohol",
                ["say xin", "hoi con", "nong do con", "ruou bia", "co con cao"],
                "điều khiển xe khi trong máu hoặc hơi thở có nồng độ cồn",
                "penalty",
            ),
            (
                "helmet",
                ["khong doi mu", "mu bao hiem"],
                "không đội mũ bảo hiểm khi tham gia giao thông bằng xe mô tô/xe máy",
                "penalty",
            ),
            (
                "wrong_way",
                ["nguoc chieu", "duong nguoc chieu", "duong cam", "cam di nguoc chieu", "p102", "p.102"],
                "đi vào đường ngược chiều, đường một chiều hoặc đường cấm",
                "penalty",
            ),
            (
                "speed",
                ["vi pham toc do", "qua toc do", "chay qua toc", "vuot toc", "p127", "p.127", "toc do toi da"],
                "chạy quá tốc độ quy định hoặc vượt trị số tốc độ tối đa ghi trên biển P.127",
                "penalty",
            ),
            (
                "phone",
                ["dung tay cam", "su dung dien thoai", "nghe dien thoai", "goi dien thoai", "bam dien thoai", "xem dien thoai", "cam dien thoai", "thiet bi am thanh", "tai nghe"],
                "dùng tay cầm và sử dụng điện thoại khi đang điều khiển phương tiện",
                "penalty",
            ),
            (
                "drug",
                ["ma tuy", "chat ma tuy", "chat kich thich"],
                "điều khiển xe khi trong cơ thể có chất ma túy hoặc chất kích thích bị cấm",
                "penalty",
            ),
            (
                "accident",
                ["gay tai nan", "tai nan cho nguoi khac", "tai nan giao thong"],
                "gây tai nạn giao thông cho người khác",
                "penalty",
            ),
        ]

    def _ambiguous_vehicle_penalty_slots(self, q: str, qa: str, *, start_priority: int) -> List[Dict[str, Any]]:
        if self._vehicle_scope(q) or self._is_non_driver_penalty_query(qa):
            return []
        if not has_penalty_intent_terms(qa):
            return []
        if not any(term in qa for term in ["xe", "phuong tien", "chay", "toc do", "bien", "p127", "p.127", "tat ca", "toan bo"]):
            return []

        speed_query = self._looks_like_speed_query(qa)
        slots: List[Dict[str, Any]] = []
        for vehicle in self._vehicle_groups_for_query(q):
            label = self._vehicle_label(vehicle)
            article_hint = self._vehicle_article_hint(vehicle)
            query = f"{q} ({label}, {article_hint})"
            reason = (
                "Câu hỏi tốc độ chưa nêu loại phương tiện nên phải tách riêng từng nhóm xe."
                if speed_query
                else "Câu hỏi xử phạt chưa nêu loại phương tiện nên phải bao phủ từng nhóm xe."
            )
            slots.append({
                "facet": "penalty",
                "query": query,
                "priority": start_priority + len(slots),
                "reason": reason,
                "must_answer": True,
            })
        return slots[:6]

    _vehicle_scope = staticmethod(vehicle_scope)
    _vehicle_groups_for_query = staticmethod(vehicle_groups_for_query)
    _vehicle_label = staticmethod(vehicle_label)
    _vehicle_article_hint = staticmethod(vehicle_article_hint)
    _looks_like_speed_query = staticmethod(looks_like_speed_query)
    _looks_like_penalty_behavior = staticmethod(looks_like_penalty_behavior)
    _looks_like_table_query = staticmethod(looks_like_table_query_norm)
    _looks_like_procedure_query = staticmethod(looks_like_procedure_query)

    def _facets_from_slots(self, slots: List[Dict[str, Any]]) -> List[str]:
        facets = [str(slot.get("facet") or "general") for slot in slots]
        return list(dict.fromkeys(facets)) or ["general"]

    def _intent_from_facets(self, facets: List[str]) -> str:
        for facet in ["out_of_scope", "document_overview", "legal_detail", "aggregation", "penalty", "priority", "scenario", "procedure", "sign", "table", "definition"]:
            if facet in facets:
                return facet
        return "general"

    _looks_like_aggregation = staticmethod(looks_like_aggregation)
    _looks_like_source_image = staticmethod(looks_like_source_image)
    _looks_like_license_points_fact = staticmethod(looks_like_license_points_fact)
    _looks_like_out_of_scope = staticmethod(looks_like_out_of_scope)
    _looks_like_document_overview = staticmethod(looks_like_document_overview)
    _looks_like_legal_detail = staticmethod(looks_like_legal_detail)

    def _looks_like_sanction_catalog(self, qa: str) -> bool:
        catalog_terms = ("cac hanh vi", "nhung hanh vi", "hanh vi nao", "danh sach hanh vi", "toan bo hanh vi")
        sanction_terms = ("tuoc", "tru diem", "tich thu", "tam giu", "hinh phat bo sung")
        return any(term in qa for term in catalog_terms) and any(term in qa for term in sanction_terms)

    def _safe_int(self, value: Any, default: int) -> int:
        try:
            parsed = int(value)
        except Exception:
            parsed = default
        return max(1, parsed)
