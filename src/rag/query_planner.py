"""
Legal Query Planner for Multi-Document RAG.

This module determines the intent of a user query and generates optimized 
search variations to cover different legal terminologies and document types.
"""

import logging
import json
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from src.rag.legal_utils import (
    SIGN_CODE_RE,
    ascii_lower,
    looks_like_statutory_fine_cap_query,
    normalize_sign_code,
)
from src.rag.model_policy import generate_content_with_fallback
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

logger = logging.getLogger("LegalQueryPlanner")

class QueryIntent(Enum):
    """Enumerates possible legal question intents."""
    GENERAL = "general"
    PENALTY = "penalty"
    PROCEDURE = "procedure"
    SIGN = "sign"
    TABLE = "table"
    DEFINITION = "definition"
    PRIORITY = "priority"
    SCENARIO = "scenario"
    DOCUMENT_OVERVIEW = "document_overview"
    LEGAL_DETAIL = "legal_detail"
    AGGREGATION = "aggregation"
    OUT_OF_SCOPE = "out_of_scope"

@dataclass
class QueryPlan:
    """
    Holds the plan for executing a retrieval task.
    """
    intent: QueryIntent = QueryIntent.GENERAL
    confidence: float = 0.5
    sign_codes: List[str] = field(default_factory=list)
    filters: Dict[str, Any] = field(default_factory=dict)
    expected_modalities: List[str] = field(default_factory=list)
    subquestions: List[Dict[str, Any]] = field(default_factory=list)
    plan_source: str = "rule"
    difficulty_hint: Optional[str] = None
    analysis_notes: List[str] = field(default_factory=list)

    def search_queries(self) -> List[str]:
        """Returns specific queries generated for this plan."""
        queries = self.filters.get("search_queries", [])
        if queries:
            return queries
        return [slot.get("query", "") for slot in self.subquestions if slot.get("query")]

    def public_summary(self) -> Dict[str, Any]:
        """Returns client-safe plan diagnostics."""
        return {
            "intent": self.intent.value,
            "confidence": self.confidence,
            "sign_codes": self.sign_codes,
            "expected_modalities": self.expected_modalities,
            "subquestions": self.subquestions,
            "plan_source": self.plan_source,
            "difficulty_hint": self.difficulty_hint,
            "analysis_notes": self.analysis_notes,
        }

class LegalQueryPlanner:
    """
    Strategic component that plans the retrieval path based on query intent.
    """

    DEFAULT_DOCUMENTS = [
        "Nghị định 168/2024/NĐ-CP",
        "Luật Đường bộ 2024",
        "Luật Trật tự ATGT 2024",
        "Luật Trật tự ATGT 2024 (Tiếp)",
        "QCVN 41:2024 (Thông tư 51/2024)",
        "Thông tư 35/2024/TT-BGTVT",
        "Nghị định 336/2025/NĐ-CP",
    ]

    def __init__(self, documents: Optional[List[str]] = None):
        self.documents = documents or self.DEFAULT_DOCUMENTS

    def plan(self, query: str, client: Any = None) -> QueryPlan:
        """Determines intent and generates a structured plan."""
        fallback = self.rule_plan(query)
        if looks_like_statutory_fine_cap_query(query):
            return fallback
        enabled = os.getenv("RAG_ENABLE_AI_PLANNER", "true").lower() in {"1", "true", "yes", "on"}
        if not client or not enabled:
            return fallback
        always = os.getenv("RAG_AI_PLANNER_ALWAYS", "false").lower() in {"1", "true", "yes", "on"}
        min_rule_confidence = self._env_float("RAG_AI_PLANNER_MIN_RULE_CONFIDENCE", 0.72)
        if (
            not always
            and fallback.confidence >= min_rule_confidence
            and not self._should_escalate_to_ai(query, fallback)
        ):
            return fallback
        return self.ai_plan(query, client, fallback=fallback) or fallback

    def _should_escalate_to_ai(self, query: str, fallback: QueryPlan) -> bool:
        facets = {str(slot.get("facet") or "general") for slot in fallback.subquestions}
        complex_facets = {
            "scenario",
            "aggregation",
            "legal_detail",
            "document_overview",
            "priority",
            "source_image",
        }
        if facets & complex_facets:
            return True
        if len([facet for facet in facets if facet != "general"]) >= 3:
            return True
        if len(fallback.subquestions) >= 5:
            return True
        qa = ascii_lower(query)
        if len(query.split()) >= 24:
            return True
        if len(self._known_behavior_hits(qa)) >= 2:
            return True
        return any(term in qa for term in ["dong thoi", "cung luc", "sau do", "truong hop", "tinh huong", "so sanh"])

    def rule_plan(self, query: str) -> QueryPlan:
        """Applies heuristic rules to categorize the query and build a plan."""
        qa = ascii_lower(query)
        sign_codes = [normalize_sign_code(m.group(0)) for m in SIGN_CODE_RE.finditer(query)]
        facets = self._detect_facets(qa, has_sign_code=bool(sign_codes))
        if ("sign" in facets or "table" in facets) and "source_image" not in facets:
            facets.append("source_image")
        intent = self._primary_intent(facets)
        confidence = 0.9 if facets != ["general"] else 0.65
        subquestions = self._rule_subquestions(query, facets)
        expected_modalities = self._modalities_for_facets(facets)
        documents = self._documents_for_facets(facets)

        return QueryPlan(
            intent=intent,
            confidence=confidence,
            sign_codes=sign_codes,
            filters={
                "documents": documents,
                "search_queries": [slot["query"] for slot in subquestions],
            },
            expected_modalities=expected_modalities,
            subquestions=subquestions,
            plan_source="rule",
            analysis_notes=["rule_based_classification"],
        )

    def ai_plan(self, query: str, client: Any, *, fallback: QueryPlan) -> Optional[QueryPlan]:
        """
        Uses an LLM to split a complex legal question into sequential retrieval units.

        The rule plan remains the safety net: AI output is accepted only when it
        returns valid JSON with actionable subquestions.
        """
        prompt = (
            "Bạn là query planner cho hệ thống RAG pháp luật giao thông Việt Nam.\n"
            "Hãy phân tích câu hỏi người dùng thành các câu hỏi con để truy vấn TUẦN TỰ, "
            "không truy vấn song song. Mỗi câu hỏi con phải đủ ngữ cảnh và có facet phù hợp.\n"
            "Chỉ trả về JSON object, không markdown.\n"
            "Schema:\n"
            "{\n"
            '  "intent": "general|penalty|procedure|sign|table|definition|priority|scenario|document_overview|legal_detail|aggregation|out_of_scope",\n'
            '  "confidence": 0.0,\n'
            '  "difficulty_hint": "easy|medium|hard",\n'
            '  "expected_modalities": ["text"],\n'
            '  "sign_codes": ["P.102"],\n'
            '  "subquestions": [\n'
            '    {"facet": "sign|rule|penalty|procedure|table|definition|priority|scenario|source_image|document_overview|legal_detail|aggregation|out_of_scope|general", '
            '"query": "câu hỏi con đầy đủ ngữ cảnh", "priority": 1, '
            '"reason": "vì sao cần truy vấn nhánh này", "must_answer": true}\n'
            "  ]\n"
            "}\n"
            "Quy tắc zero-shot:\n"
            "- Luôn suy luận nội bộ trước, nhưng KHÔNG xuất chain-of-thought; chỉ xuất JSON.\n"
            "- Câu dễ vẫn phải có ít nhất 1 nhánh truy vấn đủ ngữ cảnh.\n"
            "- Nếu hỏi vừa ý nghĩa/quy tắc vừa mức phạt thì tách thành các nhánh riêng.\n"
            "- Nếu hỏi biển báo, ưu tiên nhánh sign trước rule/penalty; nếu cần ảnh/căn cứ gốc thêm source_image.\n"
            "- Nếu hỏi P.127/tốc độ và xử phạt, tách nhánh ý nghĩa biển, quy tắc tốc độ, và mức phạt quá tốc độ theo từng nhóm phương tiện.\n"
            "- Nếu hỏi bảng/phụ lục/kích thước/tốc độ tối đa hoặc dòng dữ liệu GPLX trong bảng thì dùng table và giữ mã bảng/phụ lục.\n"
            "- Nếu hỏi định nghĩa/khái niệm thì dùng definition.\n"
            "- Nếu hỏi văn bản có bao nhiêu điều/chương hoặc danh sách điều thì dùng document_overview.\n"
            "- Nếu hỏi chi tiết/toàn văn/nội dung một Điều/Khoản/Điểm cụ thể thì dùng legal_detail.\n"
            "- Nếu hỏi cao nhất/thấp nhất/top/thống kê mức phạt hoặc điều có nhiều chế tài thì dùng aggregation.\n"
            "- Nếu hỏi danh sách/toàn bộ/các hành vi nào bị tước GPLX, trừ điểm, tịch thu hoặc chịu một chế tài chung thì dùng aggregation.\n"
            "- Nếu hỏi GPLX có bao nhiêu điểm ban đầu thì dùng definition/rule và tra Điều 58 Luật Trật tự ATGT 2024; không coi đây là câu hỏi xử phạt.\n"
            "- Nếu hỏi 'điều nào hay vi phạm nhất' phải dùng aggregation và ghi rõ chỉ thống kê được theo dữ liệu văn bản, không có dữ liệu vi phạm thực tế nếu nguồn không cung cấp.\n"
            "- Nếu câu hỏi rõ ràng ngoài luật giao thông đường bộ thì dùng out_of_scope, không cố truy xuất văn bản luật giao thông.\n"
            "- Nếu hỏi xử phạt nhưng không nêu loại phương tiện, không được đoán; truy vấn lần lượt ô tô, mô tô/xe gắn máy, xe máy chuyên dùng, và xe thô sơ nếu hành vi có thể liên quan.\n"
            "- Nếu câu hỏi rất mơ hồ kiểu 'chạy xe vi phạm', tạo nhánh bao quát theo nhóm phương tiện và yêu cầu lấy mức tiền/trừ điểm/tước GPLX cụ thể, không chỉ lấy tên điều khoản.\n"
            "- Nếu hỏi xe ưu tiên/quyền ưu tiên/nhường đường/giao nhau thì dùng priority.\n"
            "- Nếu mô tả diễn biến thực tế nhiều bước thì dùng scenario rồi rule/penalty theo từng hành vi.\n"
            "Few-shot:\n"
            "Q: 'Xe cứu thương bật còi ở ngã tư, xe máy không nhường thì sao?'\n"
            "A facets: priority -> rule -> penalty.\n"
            "Q: 'Bảng tốc độ tối đa trên cao tốc là bao nhiêu?'\n"
            "A facets: table -> rule -> source_image.\n"
            "Q: 'Biển P.102 có hình gì và đi vào bị phạt không?'\n"
            "A facets: sign -> rule -> penalty -> source_image.\n"
            f"Câu hỏi: {query}"
        )
        try:
            config = None
            try:
                from google.genai import types

                config = types.GenerateContentConfig(temperature=0.0, max_output_tokens=2048)
            except (ImportError, AttributeError):
                config = None
            response, _model = generate_content_with_fallback(
                client,
                contents=[prompt],
                config=config,
                env_names=("RAG_PLANNER_MODEL", "RAG_AI_PLANNER_MODEL"),
                task="planner",
                logger=logger,
                label="AI query planning",
            )
            data = self._parse_json_object(response.text or "")
            return self._plan_from_ai_payload(data, fallback=fallback)
        except Exception as exc:
            logger.warning("AI query planning failed; falling back to rules: %s", exc)
            return None

    def _parse_json_object(self, text: str) -> Dict[str, Any]:
        cleaned = re.sub(r"```(?:json)?", "", text or "").replace("```", "").strip()
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, TypeError, ValueError):
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not match:
                return {}
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except (json.JSONDecodeError, TypeError, ValueError):
                return {}

    def _plan_from_ai_payload(self, data: Dict[str, Any], *, fallback: QueryPlan) -> Optional[QueryPlan]:
        if not data:
            return None
        subquestions = self._sanitize_subquestions(data.get("subquestions"))
        if not subquestions:
            return None

        for slot in fallback.subquestions:
            facet = slot.get("facet")
            if facet and facet != "general" and not self._has_similar_slot(slot, subquestions):
                subquestions.append(dict(slot))

        max_queries = int(os.getenv("RAG_MAX_PLANNED_QUERIES", "12"))
        subquestions = sorted(subquestions, key=lambda item: int(item.get("priority") or 1))[:max_queries]
        intent = self._intent_from_value(data.get("intent")) or fallback.intent
        confidence = self._bounded_float(data.get("confidence"), default=fallback.confidence)
        difficulty_hint = str(data.get("difficulty_hint") or "").lower()
        if difficulty_hint not in {"easy", "medium", "hard"}:
            difficulty_hint = fallback.difficulty_hint or None

        sign_codes = [
            normalize_sign_code(str(code))
            for code in (data.get("sign_codes") or [])
            if str(code or "").strip()
        ]
        sign_codes = list(dict.fromkeys([*fallback.sign_codes, *sign_codes]))
        modalities = self._sanitize_modalities(data.get("expected_modalities")) or fallback.expected_modalities
        documents = self._documents_for_facets([slot.get("facet", "general") for slot in subquestions])

        return QueryPlan(
            intent=intent,
            confidence=max(confidence, fallback.confidence),
            sign_codes=sign_codes,
            filters={
                "documents": documents,
                "search_queries": [slot["query"] for slot in subquestions],
            },
            expected_modalities=modalities,
            subquestions=subquestions,
            plan_source="ai",
            difficulty_hint=difficulty_hint,
            analysis_notes=["ai_decomposition", *fallback.analysis_notes],
        )

    def _has_similar_slot(self, candidate: Dict[str, Any], slots: List[Dict[str, Any]]) -> bool:
        candidate_facet = candidate.get("facet")
        candidate_focus = focused_slot_query(str(candidate.get("query") or ""))
        candidate_terms = set(re.findall(r"\w+", ascii_lower(candidate_focus)))
        if not candidate_terms:
            return False
        for slot in slots:
            if slot.get("facet") != candidate_facet:
                continue
            slot_focus = focused_slot_query(str(slot.get("query") or ""))
            slot_terms = set(re.findall(r"\w+", ascii_lower(slot_focus)))
            if not slot_terms:
                continue
            overlap = len(candidate_terms & slot_terms) / max(1, min(len(candidate_terms), len(slot_terms)))
            if overlap >= 0.72:
                return True
        return False

    def _sanitize_subquestions(self, value: Any) -> List[Dict[str, Any]]:
        if not isinstance(value, list):
            return []
        allowed_facets = self._allowed_facets()
        out: List[Dict[str, Any]] = []
        for idx, item in enumerate(value):
            if not isinstance(item, dict):
                continue
            query = str(item.get("query") or "").strip()
            if len(query) < 5:
                continue
            facet = ascii_lower(str(item.get("facet") or "general")).replace(" ", "_")
            if facet not in allowed_facets:
                facet = "general"
            out.append(
                {
                    "facet": facet,
                    "query": query[:700],
                    "priority": self._bounded_int(item.get("priority"), default=idx + 1, min_value=1, max_value=20),
                    "reason": str(item.get("reason") or "Nhánh truy vấn do AI planner tạo.").strip()[:300],
                    "must_answer": bool(item.get("must_answer", True)),
                }
            )
        return out

    def _detect_facets(self, qa: str, *, has_sign_code: bool) -> List[str]:
        facets: List[str] = []
        if not has_sign_code and self._looks_like_out_of_scope(qa):
            return ["out_of_scope"]
        explicit_penalty = has_penalty_intent_terms(qa, include_amount=True)
        sign_action = any(
            key in qa
            for key in ["di vao", "vuot", "chay qua", "chay vao", "khong chap hanh", "co tinh"]
        )
        pure_sign_lookup = has_sign_code and not explicit_penalty and not sign_action
        behavior_hits = [] if pure_sign_lookup else self._known_behavior_hits(qa)
        penalty_behavior_hits = [] if pure_sign_lookup else self._known_behavior_hits(qa, facets={"penalty"})
        statutory_fine_cap = looks_like_statutory_fine_cap_query(qa)
        aggregation_like = self._looks_like_aggregation(qa)
        if aggregation_like:
            facets.append("aggregation")
        if has_sign_code or any(
            key in qa
            for key in [
                "bien bao",
                "bien cam",
                "bien hieu lenh",
                "bien chi dan",
                "vach ke duong",
                "hinh dang",
                "mau sac",
                "qcvn 41",
            ]
        ):
            facets.append("sign")
        if self._looks_like_table_query(qa):
            facets.append("table")
        if self._looks_like_document_overview(qa):
            facets.append("document_overview")
        if self._looks_like_legal_detail(qa):
            facets.append("legal_detail")
        if self._looks_like_source_image(qa):
            facets.append("source_image")
        if looks_like_priority_query(qa):
            facets.append("priority")
        scenario_markers = [
            "tinh huong",
            "truong hop",
            "neu",
            "sau do",
            "dong thoi",
            "cung luc",
            "nga tu",
            "giao nhau",
            "vong xuyen",
        ]
        scenario_like = len(behavior_hits) >= 2 or any(key in qa for key in scenario_markers)
        if scenario_like and not ("sign" in facets and len(behavior_hits) < 2):
            facets.append("scenario")
        penalty_like = explicit_penalty or penalty_behavior_hits
        if penalty_like and not statutory_fine_cap and not (aggregation_like and not behavior_hits):
            facets.append("penalty")
        if self._looks_like_procedure_query(qa):
            facets.append("procedure")
        if statutory_fine_cap or looks_like_definition_query(qa):
            facets.append("definition")
        rule_like = any(
            key in qa
            for key in [
                "co duoc",
                "duoc phep",
                "quy dinh",
                "trach nhiem",
                "di vao",
                "lan duong",
                "den do",
                "nguoc chieu",
                "dung xe",
                "do xe",
                "vuot",
                "chua du tuoi",
                "khong du tuoi",
                "giay phep lai xe",
                "gplx",
                "phan khoi lon",
                "nong do con",
                "hoi con",
                "say xin",
                "mu bao hiem",
                "tai nan",
            ]
        ) or behavior_hits
        if (
            rule_like
            and not self._looks_like_license_points_fact(qa)
            and (len(penalty_behavior_hits) < 2 or "underage_license" in behavior_hits)
        ):
            facets.append("rule")
        return list(dict.fromkeys(facets)) or ["general"]

    def _rule_subquestions(self, query: str, facets: List[str]) -> List[Dict[str, Any]]:
        templates = {
            "out_of_scope": (
                "{query}",
                "Cần từ chối đúng phạm vi thay vì truy xuất nhầm nguồn.",
            ),
            "aggregation": (
                "{query}",
                "Cần tính toán từ toàn bộ nguồn phù hợp, không để LLM ước lượng.",
            ),
            "sign": (
                "{query}",
                "Cần hiểu đúng tín hiệu/biển báo trước khi kết luận.",
            ),
            "rule": (
                "{query}",
                "Cần xác định quy định nền trước khi trả lời.",
            ),
            "penalty": (
                "{query}",
                "Cần căn cứ xử phạt tương ứng với hành vi.",
            ),
            "procedure": (
                "{query}",
                "Cần căn cứ thủ tục hành chính.",
            ),
            "table": (
                "{query}",
                "Cần dữ liệu dạng bảng/phụ lục.",
            ),
            "definition": (
                "{query}",
                "Cần căn cứ định nghĩa.",
            ),
            "priority": (
                "{query}",
                "Cần xác định trường hợp ưu tiên trước khi kết luận.",
            ),
            "scenario": (
                "{query}",
                "Cần bóc tách diễn biến thực tế để đối chiếu từng căn cứ.",
            ),
            "source_image": (
                "Tìm ảnh trang gốc, hình, bảng hoặc phụ lục cho câu hỏi: {query}",
                "Người dùng cần căn cứ hình ảnh từ văn bản gốc.",
            ),
            "document_overview": (
                "{query}",
                "Cần trả lời bằng thống kê cấu trúc văn bản, không chỉ tìm đoạn ngữ nghĩa.",
            ),
            "legal_detail": (
                "{query}",
                "Cần lấy toàn bộ cấu trúc điều luật thay vì vài đoạn rời.",
            ),
            "general": (
                "{query}",
                "Truy vấn tổng hợp.",
            ),
        }
        priority_order = [
            "out_of_scope",
            "document_overview",
            "legal_detail",
            "aggregation",
            "scenario",
            "sign",
            "definition",
            "priority",
            "table",
            "penalty",
            "rule",
            "procedure",
            "source_image",
            "general",
        ]
        ordered_facets = [facet for facet in priority_order if facet in facets]
        slots = []
        priority = 1
        for facet in ordered_facets:
            if facet == "penalty":
                compound_slots = self._compound_penalty_subquestions(query, start_priority=priority)
                compound_slots.extend(self._ambiguous_vehicle_penalty_subquestions(
                    query,
                    start_priority=priority + len(compound_slots),
                ))
                if compound_slots:
                    slots.extend(compound_slots)
                    priority += len(compound_slots)
                    continue
            template, reason = templates[facet]
            slots.append(
                {
                    "facet": facet,
                    "query": template.format(query=query),
                    "priority": priority,
                    "reason": reason,
                    "must_answer": True,
                }
            )
            priority += 1
        return slots

    def _compound_penalty_subquestions(self, query: str, *, start_priority: int) -> List[Dict[str, Any]]:
        known_slots = self._known_behavior_subquestions(query, start_priority=start_priority)
        if known_slots:
            return known_slots

        qa = ascii_lower(query)
        if not any(marker in qa for marker in [" dong thoi ", " cung luc ", " vua ", " va "]):
            return []
        parts = [
            part.strip(" ,.;")
            for part in re.split(r"\s+(?:và|đồng thời|cùng lúc|kèm theo|rồi)\s+", query, flags=re.IGNORECASE)
            if part.strip(" ,.;")
        ]
        parts = [part for part in parts if self._looks_like_penalty_behavior(part)]
        if not (2 <= len(parts) <= 4):
            return []
        slots: List[Dict[str, Any]] = []
        for offset, part in enumerate(parts):
            if len(part.split()) < 3:
                continue
            slots.append(
                {
                    "facet": "penalty",
                    "query": (
                        "Tra cứu mức phạt tiền, trừ điểm giấy phép lái xe, tước giấy phép "
                        f"và biện pháp bổ sung cho riêng hành vi: {part}. "
                        f"Ngữ cảnh câu hỏi gốc: {query}"
                    ),
                    "priority": start_priority + offset,
                    "reason": "Tách riêng từng hành vi để không bỏ sót hoặc cộng sai mức xử phạt.",
                    "must_answer": True,
                }
            )
        return slots[:8]

    _is_non_driver_penalty_query = staticmethod(is_non_driver_penalty_query)

    def _ambiguous_vehicle_penalty_subquestions(self, query: str, *, start_priority: int) -> List[Dict[str, Any]]:
        qa = ascii_lower(query)
        if self._vehicle_scope(query) or self._is_non_driver_penalty_query(qa):
            return []
        if not has_penalty_intent_terms(qa):
            return []
        if not any(term in qa for term in ["xe", "phuong tien", "chay", "toc do", "bien", "p127", "p.127", "tat ca", "toan bo"]):
            return []

        speed_query = self._looks_like_speed_query(qa)
        slots: List[Dict[str, Any]] = []
        for vehicle in self._vehicle_groups_for_query(query):
            label = self._vehicle_label(vehicle)
            article_hint = self._vehicle_article_hint(vehicle)
            subquery = f"{query} ({label}, {article_hint})"
            reason = (
                "Câu hỏi tốc độ chưa nêu loại phương tiện nên phải tách riêng từng nhóm xe."
                if speed_query
                else "Câu hỏi xử phạt chưa nêu loại phương tiện nên phải bao phủ từng nhóm xe."
            )
            slots.append({
                "facet": "penalty",
                "query": subquery,
                "priority": start_priority + len(slots),
                "reason": reason,
                "must_answer": True,
            })
        return slots[:6]

    _vehicle_scope = staticmethod(vehicle_scope)
    _looks_like_speed_query = staticmethod(looks_like_speed_query)
    _looks_like_table_query = staticmethod(looks_like_table_query_norm)
    _looks_like_procedure_query = staticmethod(looks_like_procedure_query)
    _vehicle_groups_for_query = staticmethod(vehicle_groups_for_query)
    _vehicle_label = staticmethod(vehicle_label)
    _vehicle_article_hint = staticmethod(vehicle_article_hint)

    def _known_behavior_hits(self, qa: str, *, facets: Optional[set[str]] = None) -> List[str]:
        if self._is_non_driver_penalty_query(qa):
            return []
        hits = []
        for code, terms, _description, _facet in self._known_behavior_patterns():
            if facets is not None and _facet not in facets:
                continue
            if any(term in qa for term in terms):
                hits.append(code)
        return hits

    def _known_behavior_subquestions(self, query: str, *, start_priority: int) -> List[Dict[str, Any]]:
        qa = ascii_lower(query)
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
                subquery = f"Riêng vấn đề: {description}. Ngữ cảnh: {query}"
                reason = "Tách riêng điều kiện nền để không trộn với phần xử phạt."
            elif code == "accident":
                subquery = f"Riêng hành vi: {description}. Ngữ cảnh: {query}"
                reason = "Tách riêng hậu quả tai nạn vì có thể kéo theo trách nhiệm hành chính, dân sự hoặc hình sự."
            else:
                subquery = f"Riêng hành vi: {description}. Ngữ cảnh: {query}"
                reason = "Tách riêng từng hành vi để không bỏ sót hoặc cộng sai mức xử phạt."
            slots.append(
                {
                    "facet": facet,
                    "query": subquery,
                    "priority": start_priority + len(slots),
                    "reason": reason,
                    "must_answer": True,
                }
            )
        return slots[:8]

    def _known_behavior_patterns(self) -> List[tuple[str, List[str], str, str]]:
        return [
            (
                "underage_license",
                ["chua du tuoi", "khong du tuoi", "chua du 18", "duoi 18", "duoi 16", "14 tuoi", "15 tuoi", "16 tuoi", "17 tuoi", "nguoi 17", "phan khoi lon", "gplx hang a", "giay phep lai xe hang a"],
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
                "red_light",
                ["vuot den do", "khong chap hanh tin hieu den", "den tin hieu giao thong", "den do"],
                "vượt đèn đỏ hoặc không chấp hành tín hiệu đèn giao thông",
                "penalty",
            ),
            (
                "alcohol_refuse",
                ["khong chap hanh yeu cau kiem tra", "tu choi kiem tra nong do con", "khong thoi nong do con"],
                "không chấp hành yêu cầu kiểm tra về nồng độ cồn của người thi hành công vụ",
                "penalty",
            ),
            (
                "alcohol",
                ["say xin", "hoi con", "nong do con", "ruou bia", "co con cao"],
                "điều khiển xe khi trong máu hoặc hơi thở có nồng độ cồn cao",
                "penalty",
            ),
            (
                "helmet",
                ["khong doi mu", "mu bao hiem"],
                "không đội mũ bảo hiểm khi tham gia giao thông bằng xe mô tô/xe máy",
                "penalty",
            ),
            (
                "seatbelt",
                ["day an toan", "that day an toan", "khong that day"],
                "không thắt dây đai an toàn khi điều khiển xe ô tô",
                "penalty",
            ),
            (
                "owner_handover",
                ["giao xe", "chu xe giao", "de nguoi khong du dieu kien", "chu phuong tien giao", "dung ten xe", "phat lay"],
                "chủ phương tiện giao xe hoặc để người không đủ điều kiện điều khiển xe tham gia giao thông",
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
                ["vi pham toc do", "qua toc do", "chay qua toc", "vuot toc", "p127", "p.127"],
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
                "three_passengers",
                ["cho theo tu 03", "cho theo 03", "cho theo 3 nguoi", "cho theo ba nguoi", "cho 3 nguoi", "cho ba nguoi"],
                "chở theo từ 03 người trở lên trên xe mô tô, xe gắn máy",
                "penalty",
            ),
            (
                "accident",
                ["gay tai nan", "tai nan cho nguoi khac", "tai nan giao thong"],
                "gây tai nạn giao thông cho người khác",
                "penalty",
            ),
        ]

    _looks_like_penalty_behavior = staticmethod(looks_like_penalty_behavior)

    def _primary_intent(self, facets: List[str]) -> QueryIntent:
        for facet in ["out_of_scope", "document_overview", "legal_detail", "aggregation", "penalty", "priority", "scenario", "definition", "procedure", "sign", "table"]:
            if facet in facets:
                return QueryIntent(facet)
        return QueryIntent.GENERAL

    def _modalities_for_facets(self, facets: List[str]) -> List[str]:
        modalities = ["text"]
        if "sign" in facets:
            modalities.extend(["sign", "figure"])
        if "table" in facets:
            modalities.append("table")
        if "source_image" in facets:
            modalities.extend(["image", "figure", "table"])
        if "aggregation" in facets:
            modalities.append("text")
        return list(dict.fromkeys(modalities))

    def _documents_for_facets(self, facets: List[str]) -> List[str]:
        documents = set(self.documents)
        if "penalty" in facets:
            documents.add("Nghị định 168/2024/NĐ-CP")
        if "sign" in facets or "table" in facets:
            documents.add("QCVN 41:2024 (Thông tư 51/2024)")
        if "procedure" in facets:
            documents.add("Thông tư 35/2024/TT-BGTVT")
        if "priority" in facets or "scenario" in facets:
            documents.add("Luật Trật tự ATGT 2024")
            documents.add("Luật Đường bộ 2024")
        if "aggregation" in facets:
            documents.add("Nghị định 168/2024/NĐ-CP")
            documents.add("Nghị định 336/2025/NĐ-CP")
        return [doc for doc in self.documents if doc in documents]

    def _allowed_facets(self) -> set[str]:
        return {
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

    _looks_like_aggregation = staticmethod(looks_like_aggregation)
    _looks_like_source_image = staticmethod(looks_like_source_image)
    _looks_like_license_points_fact = staticmethod(looks_like_license_points_fact)
    _looks_like_out_of_scope = staticmethod(looks_like_out_of_scope)
    _looks_like_document_overview = staticmethod(looks_like_document_overview)
    _looks_like_legal_detail = staticmethod(looks_like_legal_detail)

    def _intent_from_value(self, value: Any) -> Optional[QueryIntent]:
        raw = ascii_lower(str(value or "")).replace(" ", "_")
        for intent in QueryIntent:
            if intent.value == raw:
                return intent
        return None

    def _sanitize_modalities(self, value: Any) -> List[str]:
        if not isinstance(value, list):
            return []
        allowed = {"text", "table", "sign", "figure", "image"}
        out = []
        for item in value:
            modality = ascii_lower(str(item or ""))
            if modality in allowed:
                out.append(modality)
        return list(dict.fromkeys(out))

    def _bounded_float(self, value: Any, *, default: float) -> float:
        try:
            parsed = float(value)
        except Exception:
            return default
        return max(0.0, min(1.0, parsed))

    def _env_float(self, name: str, default: float) -> float:
        try:
            return float(os.getenv(name, str(default)))
        except Exception:
            return default

    def _bounded_int(self, value: Any, *, default: int, min_value: int, max_value: int) -> int:
        try:
            parsed = int(value)
        except Exception:
            parsed = default
        return max(min_value, min(max_value, parsed))
