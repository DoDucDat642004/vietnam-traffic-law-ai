"""Deterministic and extractive legal answer rendering."""

import re
from typing import Any, Dict, List, Optional, Set

from src.rag.legal_utils import (
    SIGN_CODE_RE,
    ascii_lower,
    format_reference,
    infer_entity_scope,
    normalize_sign_code,
    normalized_legal_reference,
    penalty_summary,
    source_text,
)

from src.rag.extractive_fine_calculator import summarize_multi_offense_fines
from src.rag.query_classifiers import (
    focused_slot_query,
    has_penalty_intent_terms,
    is_non_driver_penalty_query,
    mentioned_vehicles,
)

_VEHICLE_ENTITY_SCOPES = frozenset({"car", "motorbike", "specialized", "bicycle", "pedestrian"})


class ExtractiveFallbackRendererMixin:
    """Extractive evidence table and multi-offense fine fallback rendering."""

    def _extractive_answer(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
        *,
        sequential_results: Optional[List[Any]] = None,
    ) -> str:
        rows = self._fallback_evidence_rows(query, contexts, sequential_results=sequential_results)
        if not rows:
            return "Chưa đủ căn cứ phù hợp trong dữ liệu đã truy xuất để kết luận chắc chắn cho câu hỏi này."

        bullet_limit = self._slot_bullet_limit(sequential_results)
        lines = [
            "## Trả lời ngắn gọn",
            "",
            self._fallback_lead(query, rows, contexts),
            "",
        ]
        for bullet in self._fallback_key_points(rows, limit=bullet_limit):
            lines.append(f"- {bullet}")

        multi_offense_note = self._multi_offense_fine_summary(
            query, contexts, sequential_results=sequential_results
        )
        if multi_offense_note:
            lines.extend(["", multi_offense_note])

        lines.extend([
            "",
            "## Căn cứ áp dụng",
            "",
            "| Nội dung cần trả lời | Tóm tắt căn cứ | Căn cứ pháp lý |",
            "|---|---|---|",
        ])
        for row in rows[: self._fallback_table_limit()]:
            summary = row["summary"]
            if row.get("penalty"):
                summary = f"{summary} {row['penalty']}"
            lines.append(
                "| {topic} | {summary} | {ref} |".format(
                    topic=self._escape_table(row["topic"]),
                    summary=self._escape_table(summary),
                    ref=self._escape_table(row["ref"]),
                )
            )

        notes = self._fallback_notes(query, contexts)
        if notes:
            lines.extend(["", "## Lưu ý để chốt đúng mức áp dụng", ""])
            lines.extend(f"- {note}" for note in notes)
        return "\n".join(lines).strip()

    @staticmethod
    def _slot_bullet_limit(sequential_results: Optional[List[Any]]) -> int:
        if not sequential_results:
            return 4
        hit_count = 0
        for res in sequential_results:
            slot = getattr(res, "slot", None) or (res.get("slot") if isinstance(res, dict) else None)
            facet = getattr(slot, "facet", "") if not isinstance(slot, dict) else (slot or {}).get("facet", "")
            status = getattr(res, "status", "") if not isinstance(res, dict) else res.get("status", "")
            if status == "hit" and facet != "source_image":
                hit_count += 1
        return max(4, min(6, hit_count))

    def _parent_clause_map(self, contexts: List[Dict[str, Any]]) -> Dict[tuple[str, str, str], Dict[str, Any]]:
        parents: Dict[tuple[str, str, str], Dict[str, Any]] = {}
        for ctx in contexts:
            ref = normalized_legal_reference(ctx)
            doc = ascii_lower(ref.get("document") or ctx.get("doc_name") or "")
            article = str(ref.get("article") or "").strip()
            clause = str(ref.get("clause") or "").strip()
            if doc and article and clause and not ref.get("point"):
                parents.setdefault((doc, article, clause), ctx)
        return parents

    def _extract_clause_fine_text(self, record: Dict[str, Any]) -> str:
        direct = self._fallback_penalty_text(record)
        if direct:
            return direct
        text = self._clean_snippet(source_text(record))
        match = re.search(
            r"phạt\s+tiền\s+từ\s+[\d.,]+\s*(?:đồng|triệu\s*đồng)?\s+đến\s+[\d.,]+\s*(?:đồng|triệu\s*đồng)",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            return f"Mức phạt: {match.group(0)}"
        return ""

    def _fallback_penalty_with_parent(
        self,
        ctx: Dict[str, Any],
        parent_map: Dict[tuple[str, str, str], Dict[str, Any]],
    ) -> str:
        direct = self._fallback_penalty_text(ctx)
        if direct:
            return direct
        ref = normalized_legal_reference(ctx)
        if not ref.get("point"):
            return self._extract_clause_fine_text(ctx)
        doc = ascii_lower(ref.get("document") or ctx.get("doc_name") or "")
        article = str(ref.get("article") or "").strip()
        clause = str(ref.get("clause") or "").strip()
        parent = parent_map.get((doc, article, clause))
        if parent is not None:
            return self._extract_clause_fine_text(parent)
        return ""

    def _fallback_evidence_rows(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
        *,
        sequential_results: Optional[List[Any]] = None,
    ) -> List[Dict[str, str]]:
        rows: List[Dict[str, str]] = []
        seen = set()
        all_for_parents = list(contexts)
        slot_leads: List[tuple[str, Dict[str, Any]]] = []
        for res in (sequential_results or []):
            slot = getattr(res, "slot", None) or (res.get("slot") if isinstance(res, dict) else None)
            status = getattr(res, "status", "") if not isinstance(res, dict) else res.get("status", "")
            recs = getattr(res, "records", None) if not isinstance(res, dict) else res.get("records")
            if status != "hit" or not recs:
                continue
            all_for_parents.extend(recs)
            facet = getattr(slot, "facet", "") if not isinstance(slot, dict) else (slot or {}).get("facet", "")
            if facet == "source_image":
                continue
            slot_q = getattr(slot, "query", "") if not isinstance(slot, dict) else (slot or {}).get("query", "")
            slot_leads.append((focused_slot_query(str(slot_q or query)) or query, recs[0]))

        parent_map = self._parent_clause_map(all_for_parents)

        def _append_row(ctx: Dict[str, Any], q_for_summary: str, *, allow_generic: bool = False) -> bool:
            summary = self._fallback_record_summary(q_for_summary, ctx, allow_generic=allow_generic)
            if not summary and q_for_summary != query:
                summary = self._fallback_record_summary(query, ctx, allow_generic=allow_generic)
            if not summary:
                return False
            ref = format_reference(ctx)
            key = (ascii_lower(ref), ascii_lower(summary[:220]))
            if key in seen:
                return False
            seen.add(key)
            rows.append({
                "topic": self._fallback_topic(ctx),
                "summary": summary,
                "penalty": self._fallback_penalty_with_parent(ctx, parent_map),
                "ref": ref,
                "score": str(float(ctx.get("retrieval_rank_score") or ctx.get("retrieval_score") or 0.0)),
            })
            return True

        if len(slot_leads) >= 2:
            for slot_focus_q, lead_ctx in slot_leads:
                _append_row(lead_ctx, f"{slot_focus_q} {query}", allow_generic=False)

        for ctx in contexts[: self._fallback_context_limit()]:
            slot_q = focused_slot_query(str(ctx.get("retrieval_slot_query") or ""))
            effective_q = f"{slot_q} {query}".strip() if slot_q and slot_q != query else query
            _append_row(ctx, effective_q, allow_generic=False)
        if not rows:
            for ctx in contexts[: min(3, self._fallback_context_limit())]:
                _append_row(ctx, query, allow_generic=True)
        return rows

    def _fallback_record_summary(self, query: str, record: Dict[str, Any], *, allow_generic: bool = False) -> str:
        text = source_text(record)
        if not text:
            return ""
        extracts = self._best_extracts(query, text)
        if not extracts and allow_generic:
            extracts = [self._clean_snippet(text)[:420]]
        if not extracts:
            return ""
        extracts = [item for item in extracts if self._usable_snippet(item)]
        if not extracts:
            return ""
        summary = " ".join(extracts[:2])
        return self._trim_text(summary, self._fallback_text_limit())

    def _best_extracts(self, query: str, text: str) -> List[str]:
        terms = self._fallback_query_terms(query)
        chunks = self._candidate_legal_chunks(text)
        if not chunks:
            return []
        scored: List[tuple[float, int, str]] = []
        penalty_query = self._looks_like_penalty_query_text(query)
        for idx, chunk in enumerate(chunks):
            clean = self._clean_snippet(chunk)
            if not self._usable_snippet(clean):
                continue
            norm = ascii_lower(clean)
            term_score = sum(1.0 for term in terms if term in norm)
            penalty_match = penalty_query and any(term in norm for term in ["phat", "tru diem", "tuoc"])
            if term_score <= 0 and not penalty_match:
                continue
            score = term_score
            if re.search(r"\d+(?:[.,]\d+)?\s*(?:km/?h|mg|ml|đồng|dong|triệu|trieu)", norm):
                score += 0.4
            if any(term in norm for term in ["phat tien", "tru diem", "tuoc", "tin hieu", "bien bao", "vach dung"]):
                score += 0.6
            if penalty_match:
                score += 1.2
            if score > 0:
                scored.append((score, idx, clean))
        if not scored:
            return []
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:4]]

    def _candidate_legal_chunks(self, text: str) -> List[str]:
        normalized = re.sub(r"\s+", " ", (text or "").replace("\r", "\n")).strip()
        if not normalized:
            return []
        pieces = re.split(
            r"\s+(?=(?:[a-zđ]\)|\d+(?:\.\d+){1,4}\.|\d+\.\s|Điều\s+\d+|Khoản\s+\d+|Điểm\s+[a-zđ]\b))|(?:\s+#\s+)",
            normalized,
            flags=re.IGNORECASE,
        )
        chunks: List[str] = []
        for piece in pieces:
            piece = self._clean_snippet(piece)
            if not piece:
                continue
            if len(piece) <= 520:
                chunks.append(piece)
                continue
            sentences = re.split(r"(?<=[.;:])\s+(?=[A-ZÀ-ỸĐ0-9a-zđ])", piece)
            current = ""
            for sentence in sentences:
                candidate = f"{current} {sentence}".strip()
                if len(candidate) <= 520:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = sentence[:520].strip()
            if current:
                chunks.append(current)
        return chunks[:80]

    def _fallback_query_terms(self, query: str) -> Set[str]:
        stopwords = {
            "anh", "ban", "bao", "bi", "cac", "can", "cho", "co", "cua", "duoc", "hoi",
            "khi", "khong", "la", "lam", "muc", "nao", "neu", "nguoi", "nhung", "phai",
            "nhu",
            "quy", "ra", "sao", "the", "theo", "thi", "toi", "trong", "tu", "van", "ve",
            "voi", "xu", "ly", "dieu", "khoan", "diem", "nghi", "dinh", "luat",
            "den",
        }
        norm = ascii_lower(query)
        terms = {tok for tok in re.findall(r"[a-z0-9đ]+", norm) if len(tok) >= 3 and tok not in stopwords}
        phrase_aliases = {
            "den do": ["tin hieu", "mau do", "cam di", "vach dung"],
            "den vang": ["mau vang", "vach dung", "nhap nhay"],
            "vuot den": ["tin hieu", "mau do", "mau vang"],
            "toc do": ["km/h", "qua toc", "toc do"],
            "nong do con": ["mg", "khi tho", "mau", "nong do con"],
            "bien bao": ["bien", "bao hieu", "qcvn"],
        }
        for phrase, aliases in phrase_aliases.items():
            if phrase in norm:
                terms.update(aliases)
        for match in SIGN_CODE_RE.finditer(query or ""):
            terms.add(normalize_sign_code(match.group(0)).lower())
        return terms

    def _fallback_penalty_text(self, record: Dict[str, Any]) -> str:
        penalty = penalty_summary(record)
        bits: List[str] = []
        raw = self._clean_snippet(str(penalty.get("raw_penalty_text") or ""))
        if self._usable_penalty_text(raw):
            bits.append(f"Mức phạt: {raw}")
        elif penalty.get("fine_min_vnd") or penalty.get("fine_max_vnd"):
            bits.append(f"Mức phạt tiền: {self._format_vnd(penalty.get('fine_min_vnd'))} - {self._format_vnd(penalty.get('fine_max_vnd'))}")
        if penalty.get("point_deduction"):
            bits.append(f"Trừ điểm GPLX: {penalty.get('point_deduction')}")
        if penalty.get("license_suspension"):
            bits.append(f"Tước/đình chỉ GPLX: {penalty.get('license_suspension')}")
        return "; ".join(bits)

    def _fallback_topic(self, record: Dict[str, Any]) -> str:
        facet = str(record.get("retrieval_slot_facet") or "")
        facet_labels = {
            "rule": "Quy tắc áp dụng",
            "penalty": "Xử phạt",
            "sign": "Biển báo/tín hiệu",
            "table": "Bảng/phụ lục",
            "source_image": "Căn cứ trực quan",
            "priority": "Quyền ưu tiên",
            "scenario": "Tình huống thực tế",
            "procedure": "Thủ tục",
            "definition": "Khái niệm",
        }
        if facet in facet_labels:
            return facet_labels[facet]
        doc = ascii_lower(record.get("doc_name") or (record.get("legal_reference") or {}).get("document") or "")
        if "nghi dinh 168" in doc:
            return "Xử phạt"
        if "qcvn" in doc or "thong tu 51" in doc:
            return "Báo hiệu đường bộ"
        if "luat trat tu" in doc or "luat duong bo" in doc:
            return "Quy tắc pháp lý"
        return "Căn cứ liên quan"

    def _has_explicit_vehicle(self, qa: str) -> bool:
        return bool(mentioned_vehicles(qa))

    def _contexts_have_ambiguous_vehicle_scopes(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
    ) -> bool:
        qa = ascii_lower(query)
        if self._has_explicit_vehicle(qa) or is_non_driver_penalty_query(qa):
            return False
        if not contexts:
            return True
        scopes = [infer_entity_scope(ctx) for ctx in contexts[:12]]
        vehicle_scopes = {scope for scope in scopes if scope in _VEHICLE_ENTITY_SCOPES}
        non_vehicle_scopes = {scope for scope in scopes if scope in {"organization", "owner"}}
        if not vehicle_scopes and non_vehicle_scopes:
            return False
        return bool(vehicle_scopes) or not non_vehicle_scopes



    def _multi_offense_fine_summary(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
        *,
        sequential_results: Optional[List[Any]] = None,
    ) -> str:
        return summarize_multi_offense_fines(
            query,
            contexts,
            sequential_results=sequential_results,
            context_limit=self._fallback_context_limit(),
            parent_clause_map=self._parent_clause_map,
            clean_snippet=self._clean_snippet,
            format_vnd=self._format_vnd,
        )

    def _fallback_lead(
        self,
        query: str,
        rows: List[Dict[str, str]],
        contexts: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        qa = ascii_lower(query)
        if self._looks_like_penalty_query_text(query):
            if self._contexts_have_ambiguous_vehicle_scopes(query, contexts or []):
                return (
                    "Không có một mức xử lý chung nếu câu hỏi còn thiếu nhóm phương tiện, ngưỡng định lượng hoặc hậu quả. "
                    "Các nhánh có căn cứ trong dữ liệu đã truy xuất được tổng hợp dưới đây."
                )
            return (
                "Các mức xử lý và căn cứ liên quan trong dữ liệu đã truy xuất được tổng hợp dưới đây "
                "(mức áp dụng cụ thể có thể thay đổi nếu có tình tiết bổ sung hoặc hậu quả đi kèm)."
            )
        if any(term in qa for term in ["den do", "den vang", "tin hieu den", "vach dung"]):
            return "Quy tắc về tín hiệu đèn phải được hiểu theo màu đèn, vị trí so với vạch dừng và trường hợp đèn vàng nhấp nháy."
        if any(term in qa for term in ["bien bao", "bien cam", "p."]):
            return "Cần xác định đúng mã/nhóm biển trước, sau đó mới xét quy tắc phải tuân thủ và nhánh xử phạt nếu đi trái hiệu lệnh."
        if rows:
            return "Các ý chính có căn cứ trực tiếp trong nguồn đã truy xuất là:"
        return "Dữ liệu hiện tại chưa đủ để kết luận chắc chắn."

    def _fallback_key_points(self, rows: List[Dict[str, str]], *, limit: int = 4) -> List[str]:
        points: List[str] = []
        seen = set()
        for row in rows:
            summary = row["summary"]
            if row.get("penalty"):
                summary = f"{summary} {row['penalty']}"
            point = f"{summary} Căn cứ: {row['ref']}."
            normalized = ascii_lower(point[:180])
            if normalized in seen:
                continue
            seen.add(normalized)
            points.append(self._trim_text(point, 420))
            if len(points) >= limit:
                break
        return points

    def _fallback_notes(
        self,
        query: str,
        contexts: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        qa = ascii_lower(query)
        notes: List[str] = []
        if self._contexts_have_ambiguous_vehicle_scopes(query, contexts or []):
            notes.append("Cần biết loại phương tiện để chốt đúng điều/khoản xử phạt.")
        if any(term in qa for term in ["toc do", "qua toc", "vuot toc"]) and not re.search(r"\d+(?:[.,]\d+)?\s*km/?h", qa):
            notes.append("Cần tốc độ thực tế, tốc độ cho phép và nhóm xe để chốt ngưỡng vượt tốc độ.")
        if "nong do con" in qa and not re.search(r"\d+(?:[.,]\d+)?\s*(?:mg|miligrams?|ml|lit)", qa):
            notes.append("Cần chỉ số nồng độ cồn trong máu hoặc khí thở để chọn đúng ngưỡng xử phạt.")
        return notes

    def _fallback_context_limit(self) -> int:
        if self._env_bool("RAG_DEPLOY_FAST_MODE", False):
            default = 8
        elif self._runtime_profile() in {"deep", "accurate", "accuracy"}:
            default = 48
        else:
            default = 18
        return self._env_int("RAG_EXTRACTIVE_MAX_CONTEXTS", default, minimum=3, maximum=80)

    def _fallback_table_limit(self) -> int:
        if self._env_bool("RAG_DEPLOY_FAST_MODE", False):
            default = 6
        elif self._runtime_profile() in {"deep", "accurate", "accuracy"}:
            default = 18
        else:
            default = 10
        return self._env_int("RAG_EXTRACTIVE_TABLE_ROWS", default, minimum=3, maximum=30)

    def _fallback_text_limit(self) -> int:
        if self._env_bool("RAG_DEPLOY_FAST_MODE", False):
            default = 280
        elif self._runtime_profile() in {"deep", "accurate", "accuracy"}:
            default = 620
        else:
            default = 420
        return self._env_int("RAG_EXTRACTIVE_TEXT_LIMIT", default, minimum=180, maximum=1200)

    def _clean_snippet(self, value: str) -> str:
        text = re.sub(r"\[INTERNAL_PAGE_MARKER_\d+\]", "", value or "")
        text = re.sub(r"\s+", " ", text).strip(" #;-")
        text = re.sub(r"CÔNG BÁO/Số\s+\d+\s*\+\s*\d+/Ngày\s+\d+-\d+-\d{4}", "", text, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", text).strip(" #;-")

    def _usable_snippet(self, value: str) -> bool:
        if not value or len(value.strip()) < 24:
            return False
        if "\ufffd" in value:
            return False
        norm = ascii_lower(value)
        return not any(term in norm for term in ["khong tim thay", "placeholder"])

    def _trim_text(self, value: str, limit: int) -> str:
        text = self._clean_snippet(value)
        if len(text) <= limit:
            return text
        return text[: max(0, limit - 1)].rstrip(" ,;") + "…"

    def _looks_like_penalty_query_text(self, query: str) -> bool:
        return has_penalty_intent_terms(ascii_lower(query))
