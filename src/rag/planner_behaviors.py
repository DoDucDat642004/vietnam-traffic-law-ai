"""
Legal Query Planner for Multi-Document RAG.

This module determines the intent of a user query and generates optimized
search variations to cover different legal terminologies and document types.
"""

import logging
import re
from typing import Any, Dict, List, Optional

from src.rag.legal_utils import (
    ascii_lower,
)
from src.rag.query_classifiers import (
    has_penalty_intent_terms,
    is_non_driver_penalty_query,
    looks_like_penalty_behavior,
    looks_like_procedure_query,
    looks_like_speed_query,
    looks_like_table_query_norm,
    vehicle_article_hint,
    vehicle_groups_for_query,
    vehicle_label,
    vehicle_scope,
)

logger = logging.getLogger("LegalQueryPlanner")


class PlannerBehaviorMixin:
    """Rule-based compound and behavior-specific subquestion decomposition."""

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
