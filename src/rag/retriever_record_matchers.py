import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from src.rag.legal_utils import (
    SIGN_CODE_RE,
    ascii_lower,
    extract_explicit_legal_refs,
    normalize_sign_code,
    normalized_legal_reference,
    source_text,
)
from src.rag.query_classifiers import looks_like_license_points_fact, vehicle_label
from src.rag.topic_anchors import find_topic_anchors
from src.rag.source_chunk_anchors import SOURCE_CHUNK_ANCHORS
from src.rag.legal_reference_anchors import known_reference_specs

logger = logging.getLogger("CustomLegalRetriever")


class RetrieverRecordMatcherMixin:
    """Exact legal reference, anchor, sign-code, and lexical record matchers."""

    def _records_by_ref_prefix(
        self,
        document: str,
        article: str,
        *,
        clause: str = "",
        point: str = "",
        reason: str,
        boost: float,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if hasattr(self.vector_store, "by_ref_prefix"):
            records = self.vector_store.by_ref_prefix(document, article, clause=clause, point=point)
        else:
            records = [
                dict(record)
                for record in self.vector_store.records
                if self._record_matches_ref(record, document, article, clause=clause, point=point)
            ]
        out = []
        for record in records[:limit] if limit else records:
            item = dict(record)
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + boost
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + [reason]))
            out.append(item)
        return out

    def _records_by_source_chunk_ids(
        self,
        source_chunk_ids: List[str],
        *,
        reason: str,
        boost: float,
        limit: Optional[int] = None,
        rag_modality: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not source_chunk_ids:
            return []
        if hasattr(self.vector_store, "by_source_chunk_ids"):
            records = self.vector_store.by_source_chunk_ids(source_chunk_ids)
        else:
            wanted = set(source_chunk_ids)
            records = [
                dict(record)
                for record in self.vector_store.records
                if str(record.get("source_chunk_id") or record.get("id") or "") in wanted
            ]

        out = []
        seen = set()
        for record in records:
            key = record.get("source_chunk_id") or record.get("id")
            if key in seen:
                continue
            seen.add(key)
            item = dict(record)
            if rag_modality:
                item["rag_modality"] = rag_modality
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + boost
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + [reason]))
            out.append(item)
            if limit and len(out) >= limit:
                break
        return out

    def _topic_anchor_matches(self, query: str) -> List[Dict[str, Any]]:
        return find_topic_anchors(self, query)

    def _records_by_text_terms(
        self,
        documents: List[str],
        term_groups: List[List[str]],
        *,
        reason: str,
        boost: float,
        limit: int = 16,
        modalities: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        document_set = set(documents)
        modality_set = set(modalities or [])
        normalized_groups = [
            [ascii_lower(term) for term in terms if term]
            for terms in term_groups
            if terms
        ]
        matches: List[Tuple[float, Dict[str, Any]]] = []
        for meta in self.ranker.indexed_records():
            if document_set and meta["doc"] not in document_set:
                continue
            if modality_set and meta["modality"] not in modality_set:
                continue
            text = meta["text"]
            if not text:
                continue
            score = 0.0
            ok = True
            for terms in normalized_groups:
                if any(term in text for term in terms):
                    score += 1.0
                else:
                    ok = False
                    break
            if not ok:
                continue
            if re.search(r"\bdieu\s+\d+", text[:120]):
                score += 0.2
            record = meta["record"]
            item = dict(record)
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + boost + score
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + [reason]))
            matches.append((score, item))
        matches.sort(key=lambda row: (row[0], float(row[1].get("retrieval_score") or 0)), reverse=True)
        return [item for _score, item in matches[:limit]]

    def _record_matches_ref(
        self,
        record: Dict[str, Any],
        document: str,
        article: str,
        *,
        clause: str = "",
        point: str = "",
    ) -> bool:
        ref = normalized_legal_reference(record)
        doc = ref.get("document") or record.get("doc_name") or ""
        if document and doc != document:
            return False
        if article and str(ref.get("article") or "") != str(article):
            return False
        if clause and str(ref.get("clause") or "") != str(clause):
            return False
        return not (point and str(ref.get("point") or "").lower() != str(point).lower())

    def _behavior_text_matches(self, query: str) -> List[Dict[str, Any]]:
        """High-precision anchors for common penalty behaviors."""
        qa = ascii_lower(self._focused_behavior_text(query))
        scope = self.ranker._vehicle_scope(query)
        specs = self._behavior_search_specs(qa)
        if not specs:
            return []
        if scope:
            target_articles = self.VEHICLE_RULE_ARTICLES.get(scope, self.VEHICLE_SCOPED_ARTICLES)
        elif "vat nuoi" in qa:
            target_articles = {"11"}
        else:
            target_articles = set().union(*self.VEHICLE_RULE_ARTICLES.values())

        indexed_nd168 = [
            meta for meta in self.ranker.indexed_records()
            if "nghi dinh 168" in meta["doc_norm"] and meta["article"] in target_articles
        ]
        out: List[Dict[str, Any]] = []
        for behavior, terms in specs:
            for meta in indexed_nd168:
                text = meta["source_norm"]
                if behavior != "accident" and "gay tai nan" in text:
                    continue
                if not any(term in text for term in terms):
                    continue
                item = dict(meta["record"])
                item["retrieval_score"] = float(item.get("retrieval_score") or 0) + 9.0
                if scope and meta["article"] in self.VEHICLE_RULE_ARTICLES.get(scope, set()):
                    item["retrieval_score"] += 1.0
                item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + [f"behavior_anchor:{behavior}"]))
                out.append(item)
                out.extend(self._parent_clause_records(item, reason=f"behavior_clause_context:{behavior}", boost=6.5))
        return out[:120]

    def _parent_clause_records(self, record: Dict[str, Any], *, reason: str, boost: float) -> List[Dict[str, Any]]:
        ref = normalized_legal_reference(record)
        document = ref.get("document") or record.get("doc_name") or ""
        article = str(ref.get("article") or "")
        clause = str(ref.get("clause") or "")
        if not (document and article and clause and ref.get("point")):
            return []
        records = self.vector_store.by_ref(document, article, clause=clause)
        out = []
        for parent in records:
            parent_ref = normalized_legal_reference(parent)
            if parent_ref.get("point"):
                continue
            if str(parent_ref.get("clause") or "") != clause:
                continue
            item = dict(parent)
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + boost
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + [reason]))
            out.append(item)
        return out

    def _behavior_search_specs(self, qa: str) -> List[Tuple[str, List[str]]]:
        specs: List[Tuple[str, List[str]]] = []
        if any(term in qa for term in ["vuot den do", "khong chap hanh tin hieu den", "den tin hieu"]):
            specs.append(("red_light", ["khong chap hanh hieu lenh cua den tin hieu"]))
        if any(term in qa for term in ["nong do con", "hoi con", "say xin", "ruou bia", "uong ruou", "ruou", "co con cao"]):
            specs.append(("alcohol", ["nong do con", "hoi tho co nong do con", "mau hoac hoi tho"]))
        if any(term in qa for term in ["vi pham toc do", "qua toc", "chay qua toc", "vuot toc", "p127", "p.127"]):
            specs.append(("speed", ["chay qua toc do", "qua toc do quy dinh", "toc do quy dinh"]))
        if any(term in qa for term in ["khong doi mu", "mu bao hiem"]):
            specs.append(("helmet", ["mu bao hiem", "khong cai quai dung quy cach"]))
        if any(term in qa for term in ["ma tuy", "chat ma tuy", "chat kich thich"]):
            specs.append(("drug", ["chat ma tuy", "chat kich thich", "trong co the co chat ma tuy"]))
        if any(term in qa for term in ["dien thoai", "thiet bi am thanh"]):
            specs.append(("phone", ["su dung dien thoai", "thiet bi am thanh", "dung tay cam va su dung dien thoai"]))
        if any(term in qa for term in ["cho theo tu 03", "cho theo 03", "cho theo 3 nguoi", "cho theo ba nguoi", "cho 3 nguoi", "cho ba nguoi"]):
            specs.append(("three_passengers", ["cho theo tu 03 nguoi tro len", "cho ba nguoi", "cho theo 03 nguoi"]))
        if any(term in qa for term in ["di vao duong cao toc", "vao duong cao toc", "vao cao toc"]):
            specs.append(("expressway_entry", ["di vao duong cao toc", "duong cao toc"]))
        if any(term in qa for term in ["khong co giay phep lai xe", "khong co gplx", "khong co bang lai", "khong bang lai", "chua co bang lai"]):
            specs.append(("no_license", ["khong co giay phep lai xe", "giay phep lai xe da bi tru het diem"]))
        if any(term in qa for term in ["nguoc chieu", "duong cam", "cam di nguoc chieu", "p102", "p.102"]):
            specs.append((
                "wrong_way",
                [
                    "di nguoc chieu cua duong mot chieu",
                    "di nguoc chieu tren duong co bien",
                    "duong co bien cam di nguoc chieu",
                    "duong mot chieu, di nguoc chieu",
                ],
            ))
        if any(term in qa for term in ["gay tai nan", "tai nan giao thong", "tai nan cho nguoi khac"]):
            specs.append(("accident", ["gay tai nan giao thong", "khong giu nguyen hien truong", "khong tro giup nguoi bi nan"]))
        return specs

    def _focused_behavior_text(self, query: str) -> str:
        match = re.search(
            r"riêng\s+(?:hành vi|vấn đề):\s*(.+?)(?:\.\s*Ngữ cảnh|\.\s*Ngữ cảnh câu hỏi gốc|$)",
            query or "",
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            return match.group(1).strip()
        return query

    def _user_authored_query_text(self, query: str) -> str:
        """Extracts user-authored text without planner-injected article or vehicle hints."""
        text = (query or "").strip()
        origin_match = re.search(
            r"(?:Ngữ cảnh(?: câu hỏi gốc)?|Câu hỏi gốc)\s*:\s*(.+)$",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if origin_match:
            text = origin_match.group(1).strip()
        return re.sub(r"\s*\([^()]*\bĐiều\s+\d+[^()]*\)\s*$", "", text, flags=re.IGNORECASE).strip()

    def _focused_query_with_context(self, query: str) -> str:
        """Isolates wrapped slot behavior while preserving outer vehicle, age, and statute context."""
        focus = self._focused_behavior_text(query)
        if focus == query:
            if re.search(r"\([^()]*\bĐiều\s+\d+[^()]*\)\s*$", query or ""):
                return self._user_authored_query_text(query)
            return query
        parts = [focus]
        if not self.ranker._vehicle_scope(focus):
            outer_scope = self.ranker._vehicle_scope(query)
            if outer_scope:
                parts.append(vehicle_label(outer_scope))
        if not re.search(r"\b1[0-7]\s*tuoi\b", ascii_lower(focus)):
            for age_match in re.findall(r"\b1[0-7]\s*tuổi\b", query or "", flags=re.IGNORECASE):
                parts.append(age_match)
        focus_docs = set(self.document_lookup._matching_documents(focus))
        for doc in self.document_lookup._matching_documents(query):
            if doc not in focus_docs:
                parts.append(doc)
        return " ".join(part for part in parts if part).strip()

    def _source_image_scope_filter(self, query: str, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        qa = ascii_lower(query)
        is_procedure_query = any(term in qa for term in ["thu tuc", "ho so", "cap doi", "cap lai", "sat hach", "dao tao"])
        is_penalty_or_scenario = bool(self._behavior_search_specs(qa)) or any(term in qa for term in ["phat", "xu phat", "tai nan", "vi pham"])
        if not is_penalty_or_scenario or is_procedure_query:
            return records

        scoped: List[Dict[str, Any]] = []
        for record in records:
            ref = normalized_legal_reference(record)
            doc = ascii_lower(ref.get("document") or record.get("doc_name") or "")
            if any(term in doc for term in ["nghi dinh 168", "luat trat tu", "qcvn", "thong tu 51"]):
                scoped.append(record)
        return scoped or records

    def _expand_query(self, query: str) -> str:
        """Enriches query with legal synonyms to improve recall."""
        q = query.lower()
        qa = ascii_lower(query)
        exp = []
        if "xe máy" in q:
            exp.append("xe mô tô xe gắn máy người điều khiển xe")
        if "phân khối lớn" in q or "phan khoi lon" in qa:
            exp.append("trên 125 cm3 công suất trên 11 kW giấy phép lái xe hạng A")
        if any(term in qa for term in ["chua du tuoi", "khong du tuoi", "bao nhieu tuoi", "may tuoi", "do tuoi", "du tuoi"]) or bool(re.search(r"\b1[4-7]\s*tuoi\b", qa)):
            exp.append("độ tuổi của người lái xe điều kiện điều khiển phương tiện người đủ 16 tuổi 18 tuổi từ đủ 14 tuổi đến dưới 16 tuổi")
        if any(term in qa for term in ["dung ten xe", "chu xe", "chu phuong tien", "giao xe", "lay xe"]) and any(term in qa for term in ["tuoi", "chua du", "khong co bang", "phat lay", "cua bo", "cua me"]):
            exp.append("chủ phương tiện giao xe hoặc để cho người không đủ điều kiện điều khiển xe tham gia giao thông")
        if "vượt đèn đỏ" in q or "vuot den do" in qa:
            exp.append("không chấp hành tín hiệu đèn giao thông")
        if "hơi cồn" in q or "nồng độ cồn" in q or "say xỉn" in q or "hoi con" in qa or "nong do con" in qa or "say xin" in qa:
            exp.append("điều khiển xe trên đường mà trong máu hoặc hơi thở có nồng độ cồn")
        if "tốc độ" in q or "qua toc" in qa or "p127" in qa or "p.127" in qa:
            exp.append("điều khiển xe chạy quá tốc độ quy định tốc độ tối đa cho phép")
        if "không đội mũ" in q or "khong doi mu" in qa:
            exp.append("không đội mũ bảo hiểm cho người đi mô tô xe máy")
        if "ngược chiều" in q or "nguoc chieu" in qa:
            exp.append("đi ngược chiều đường một chiều đi vào đường cấm")
        if "cao tốc" in q and any(term in qa for term in ["xe may", "mo to", "gan may"]):
            exp.append("điều khiển xe mô tô xe gắn máy đi vào đường cao tốc")
        if any(term in qa for term in ["tai nan", "va cham", "bo tron khoi hien truong", "roi khoi hien truong"]):
            exp.append("gây tai nạn giao thông trách nhiệm người điều khiển phương tiện giữ nguyên hiện trường đưa người bị nạn đi cấp cứu")
        if any(term in qa for term in ["lai xe lien tuc", "lai lien tuc", "khong nghi", "chay mot mach"]) and any(term in qa for term in ["tieng", "gio"]):
            exp.append("thời gian làm việc của người lái xe ô tô kinh doanh vận tải lái xe liên tục không quá 04 giờ")
        if "p.102" in q or "p102" in qa:
            exp.append("cấm đi ngược chiều đi vào đường cấm")
        if any(term in qa for term in ["canh sat giao thong", "csgt", "nguoi dieu khien giao thong", "chi huy giao thong"]):
            exp.append("người điều khiển giao thông hiệu lệnh thứ tự ưu tiên chấp hành báo hiệu đường bộ")
        if self._looks_like_license_points_fact(qa):
            exp.append("Điều 58 điểm của giấy phép lái xe bao gồm 12 điểm")
        return " ".join([query, *exp]).strip()

    _looks_like_license_points_fact = staticmethod(looks_like_license_points_fact)

    def _retrieve_license_points_fact(self, *, top_k: int) -> List[Dict[str, Any]]:
        records = self._records_by_ref_prefix(
            "Luật Trật tự ATGT 2024 (Tiếp)",
            "58",
            clause="1",
            reason="topic_license_points_total",
            boost=72.0,
            limit=40,
        )
        records.sort(
            key=lambda record: (
                "bao gom 12 diem" not in ascii_lower(source_text(record)),
                -float(record.get("retrieval_score") or 0),
            )
        )
        return records[:max(top_k, 8)]

    def _retrieve_statutory_fine_cap(self, query: str, *, top_k: int) -> List[Dict[str, Any]]:
        documents = self.document_lookup._matching_documents(query) or ["Nghị định 336/2025/NĐ-CP"]
        records: List[Dict[str, Any]] = []
        for document in documents:
            records.extend(self._records_by_ref_prefix(
                document,
                "3",
                clause="1",
                reason="topic_statutory_fine_cap",
                boost=96.0,
                limit=24,
            ))
        records = self.ranker._dedupe(records)
        records.sort(
            key=lambda record: (
                "muc phat tien toi da" not in ascii_lower(source_text(record)),
                -float(record.get("retrieval_score") or 0),
            )
        )
        return records[:max(top_k, 8)]

    def _sign_group_description_records(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Finds high-level definitions for sign categories."""
        q = query.lower()
        qa = ascii_lower(query)
        if "biển báo cấm" in q or "biển cấm" in q:
            return self.vector_store.search("nhóm biển báo cấm biển tròn viền đỏ nền trắng", top_k=2)
        if "biển hiệu lệnh" in q:
            return self.vector_store.search("nhóm biển hiệu lệnh biển tròn nền xanh", top_k=2)
        if "biển cảnh báo" in q or "biển nguy hiểm" in q or "tam giac" in qa or "canh bao" in qa:
            return self.vector_store.search("nhóm biển báo nguy hiểm cảnh báo hình tam giác viền đỏ nền vàng", top_k=2)
        return []

    def _table_speed_highway_match(self, record: Dict[str, Any], query: str) -> bool:
        table = record.get("table") if isinstance(record.get("table"), dict) else {}
        parts = [
            source_text(record),
            record.get("rag_text") or "",
            table.get("caption") or "",
            table.get("text") or "",
        ]
        for key in ["headers", "columns", "rows"]:
            value = table.get(key)
            if isinstance(value, list):
                parts.append(" ".join(str(item or "") for item in value))
        text = ascii_lower(" ".join(parts))
        if "cao toc" not in text:
            return False
        has_speed_word = bool(re.search(r"\btoc\s+do\b", text))
        has_speed_unit = "km/h" in text or "km / h" in text
        if "toi da" in ascii_lower(query):
            return "toc do toi da" in text or "toc do toi da cho phep" in text
        return has_speed_unit or has_speed_word

    def _sign_code_hints(self, query: str) -> List[str]:
        """Extracts codes like P.102 directly from text."""
        codes = [normalize_sign_code(m.group(0)) for m in SIGN_CODE_RE.finditer(query)]
        return [code for code in codes if self.sign_catalog.lookup(code)]

    def _exact_sign_matches(self, query: str) -> List[Dict[str, Any]]:
        """Quick lookup for sign-specific records in the vector DB."""
        codes = self._sign_code_hints(query)
        if not codes:
            return []
        out = []
        for record in self.vector_store.records:
            if not any(c in record.get("sign_codes", []) for c in codes):
                continue
            item = dict(record)
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + 38.0
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + ["exact_sign_code"]))
            out.append(item)
        return out

    def _exact_ref_matches(self, query: str) -> List[Dict[str, Any]]:
        """Fetches records matching user-authored Điều/Khoản references."""
        clean_query = self._user_authored_query_text(query)
        refs = extract_explicit_legal_refs(clean_query)
        if not refs:
            return []
        scoped_docs = set(self.document_lookup._matching_documents(clean_query))
        results = []
        for ref in refs:
            hits = []
            for record in self.vector_store.records:
                record_ref = normalized_legal_reference(record)
                doc_name = str(record.get("doc_name") or record_ref.get("document") or "")
                if scoped_docs and doc_name not in scoped_docs:
                    continue
                meta = record.get("rag_metadata") or {}
                article = str(record.get("article") or record_ref.get("article") or meta.get("article") or "")
                clause = str(record.get("clause") or record_ref.get("clause") or meta.get("clause") or "")
                point = str(record.get("point") or record_ref.get("point") or meta.get("point") or "")
                if article != ref["article"]:
                    continue
                if ref.get("clause") and clause != ref["clause"]:
                    continue
                if ref.get("point") and point.lower() != ref["point"].lower():
                    continue
                item = dict(record)
                item["retrieval_score"] = float(item.get("retrieval_score") or 0) + 2.0
                item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + ["exact_legal_ref"]))
                hits.append(item)
            results.extend(hits)
        return results

    def _known_legal_ref_matches(self, query: str) -> List[Dict[str, Any]]:
        """Adds deterministic anchors for common multi-step traffic scenarios."""
        qa = ascii_lower(self._focused_query_with_context(query))
        specs = known_reference_specs(qa)

        out: List[Dict[str, Any]] = []
        seen = set()
        for document, article, reason, clause, point, boost in specs:
            for record in self._records_by_ref_prefix(document, article, clause=clause, point=point, reason=reason, boost=boost):
                key = (record.get("source_chunk_id") or record.get("id"), reason)
                if key in seen:
                    continue
                seen.add(key)
                out.append(record)
        return out

    def _known_chunk_matches(self, query: str) -> List[Dict[str, Any]]:
        """Adds narrow source-chunk anchors when extracted references are noisy."""
        qa = ascii_lower(self._focused_query_with_context(query))
        out: List[Dict[str, Any]] = []
        seen = set()
        for needles, source_chunk_ids, reason, boost, modality in SOURCE_CHUNK_ANCHORS:
            if not all(needle in qa for needle in needles):
                continue
            for record in self._records_by_source_chunk_ids(
                list(source_chunk_ids),
                reason=reason,
                boost=boost,
                rag_modality=modality,
            ):
                key = (record.get("source_chunk_id") or record.get("id"), reason)
                if key in seen:
                    continue
                seen.add(key)
                out.append(record)
        return out
