import re
from typing import Any, Dict, List, Optional, Set, Tuple

from src.rag.legal_document_lookup import LegalDocumentLookup
from src.rag.legal_utils import (
    LICENSE_A12_RE,
    ascii_lower,
    looks_like_statutory_fine_cap_query,
    normalized_legal_reference,
    penalty_summary,
    source_text,
)
from src.rag.query_planner import QueryPlan
from src.rag.rag_environment import _env_bool, _env_int


class LegalAggregator:
    """Deterministic corpus-level legal aggregations (fines, points, suspensions, density)."""

    _env_int = staticmethod(_env_int)
    _env_bool = staticmethod(_env_bool)

    def __init__(self, vector_store: Any, document_lookup: LegalDocumentLookup):
        self.vector_store = vector_store
        self.document_lookup = document_lookup

    def retrieve_aggregation(self, query: str, top_k: int = 8, expand_depth: int = 1, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        """Returns deterministic corpus-level aggregations such as max/min fines and dense provisions."""
        del expand_depth, plan
        qa = ascii_lower(query)
        documents = self.document_lookup._matching_documents(query)
        records = [
            record for record in self.vector_store.records
            if not documents or ((record.get("doc_name") or (record.get("legal_reference") or {}).get("document") or "") in documents)
        ]
        if not records:
            records = self.vector_store.records

        if self._looks_like_frequency_question(qa):
            return self._frequency_aggregation_records(query, records, top_k=top_k)

        if self._looks_like_license_suspension_catalog(qa):
            return self._license_suspension_aggregation_records(query, records, top_k=top_k)

        if any(term in qa for term in ["tru diem", "diem gplx", "diem giay phep"]):
            return self._point_aggregation_records(query, records, top_k=top_k)

        if any(term in qa for term in ["muc phat", "phat tien", "phat", "xu phat", "tien"]):
            return self._fine_aggregation_records(query, records, top_k=top_k)

        summary = (
            "Tôi nhận diện đây là câu hỏi thống kê/tổng hợp, nhưng chưa xác định được đại lượng cần tính "
            "(ví dụ: mức phạt tiền cao nhất/thấp nhất, trừ điểm cao nhất, hoặc điều có nhiều chế tài nhất)."
        )
        return [self.document_lookup._synthetic_record(
            record_id="synthetic_aggregation:unsupported",
            doc_name="Dữ liệu pháp luật giao thông",
            modality="aggregation",
            text=summary,
            reason="aggregation_route",
            score=90.0,
        )]

    def _looks_like_license_vehicle_mismatch_query(self, query: str) -> bool:
        qa = ascii_lower(query)
        vehicle_terms = ["xe hoi", "o to", "xe oto", "xe con", "xe tai", "xe khach"]
        return bool(LICENSE_A12_RE.search(qa)) and any(term in qa for term in vehicle_terms)

    def _looks_like_aggregation_query(self, query: str) -> bool:
        qa = ascii_lower(query)
        if looks_like_statutory_fine_cap_query(qa):
            return False
        if self._looks_like_authority_limit_query(query):
            return False
        if self._looks_like_retrieval_meta_query(qa):
            return False
        if self._blocks_aggregation_route(query):
            return False
        ranking_terms = [
            "cao nhat",
            "thap nhat",
            "nang nhat",
            "nhe nhat",
            "lon nhat",
            "nho nhat",
            "toi da",
            "toi thieu",
            "top",
            "xep hang",
            "thong ke",
            "tong hop",
            "nhieu nhat",
            "it nhat",
            "hay vi pham",
            "pho bien nhat",
            "thuong gap",
        ]
        target_terms = [
            "muc phat",
            "phat tien",
            "tru diem",
            "tuoc",
            "dieu luat",
            "dieu nao",
            "hanh vi",
            "vi pham",
            "bien bao",
        ]
        ranking_query = any(term in qa for term in ranking_terms) and any(term in qa for term in target_terms)
        catalog_terms = [
            "cac hanh vi",
            "nhung hanh vi",
            "hanh vi nao",
            "danh sach hanh vi",
            "toan bo hanh vi",
            "liet ke hanh vi",
        ]
        sanction_terms = [
            "tuoc",
            "tru diem",
            "tich thu",
            "tam giu",
            "hinh phat bo sung",
            "hinh thuc xu phat bo sung",
        ]
        catalog_query = any(term in qa for term in catalog_terms) and any(term in qa for term in sanction_terms)
        return ranking_query or catalog_query

    def _blocks_aggregation_route(self, query: str) -> bool:
        qa = ascii_lower(query)
        return any(term in qa for term in ["han che toc do", "toc do toi da"]) and "bien" in qa

    def _looks_like_retrieval_meta_query(self, qa: str) -> bool:
        return bool(re.search(r"\btop\s*[-_ ]?\s*k\b", qa)) or any(
            term in qa
            for term in [
                "truy xuat",
                "he thong chi co top",
                "chi co top",
                "top k nho",
                "top-k nho",
            ]
        )

    def _looks_like_authority_limit_query(self, query: str) -> bool:
        qa = ascii_lower(query)
        return "tham quyen" in qa and any(term in qa for term in ["chu tich uy ban", "ubnd", "uy ban nhan dan", "cap xa"])

    def _fine_aggregation_records(self, query: str, records: List[Dict[str, Any]], *, top_k: int) -> List[Dict[str, Any]]:
        qa = ascii_lower(query)
        items = self._penalty_amount_items(records, query)
        if not items:
            text = (
                "Chưa tìm thấy bản ghi có số tiền phạt cấu trúc hoặc số tiền trong nội dung nguồn để thống kê. "
                "Hãy thu hẹp theo văn bản/hành vi cụ thể hoặc kiểm tra lại pipeline trích xuất penalty."
            )
            return [self.document_lookup._synthetic_record(
                record_id="synthetic_aggregation:fine:none",
                doc_name="Dữ liệu pháp luật giao thông",
                modality="aggregation",
                text=text,
                reason="aggregation_route",
                score=95.0,
            )]

        lowest = any(term in qa for term in ["thap nhat", "nhe nhat", "nho nhat", "toi thieu", "it nhat"])
        limit = max(5, min(top_k, 12))
        key = "amount_min" if lowest else "amount_max"
        ranked = sorted(items, key=lambda item: item[key], reverse=not lowest)
        if lowest:
            ranked = [item for item in ranked if item[key] > 0]
        ranked = ranked[:limit]
        title = "mức phạt tiền thấp nhất" if lowest else "mức phạt tiền cao nhất"
        scope = self._aggregation_scope_text(query, records)
        lines = [
            f"## Thống kê {title}",
            "",
            f"**Phạm vi tính:** {scope}.",
            "**Lưu ý:** kết quả được tính từ dữ liệu pháp lý đã trích xuất trong hệ thống; không phải thống kê số vụ vi phạm ngoài thực tế.",
            "",
            "| Hạng | Mức thấp nhất | Mức cao nhất | Căn cứ | Trích đoạn |",
            "|---:|---:|---:|---|---|",
        ]
        for idx, item in enumerate(ranked, start=1):
            lines.append(
                f"| {idx} | {self._format_vnd(item['amount_min'])} | {self._format_vnd(item['amount_max'])} | "
                f"{self._escape_table(self.document_lookup._direct_reference(item['record']))} | {self._escape_table(item['snippet'])} |"
            )
        synthetic = self.document_lookup._synthetic_record(
            record_id=f"synthetic_aggregation:fine:{'min' if lowest else 'max'}",
            doc_name="Dữ liệu pháp luật giao thông",
            modality="aggregation",
            text="\n".join(lines),
            reason="aggregation_route",
            score=140.0,
        )
        support = [dict(item["record"]) for item in ranked]
        for record in support:
            record["prefer_legal_reference"] = True
            record["retrieval_reasons"] = sorted(set(record.get("retrieval_reasons", []) + ["aggregation_support"]))
        return [synthetic] + support[:max(top_k - 1, 0)]

    def _point_aggregation_records(self, query: str, records: List[Dict[str, Any]], *, top_k: int) -> List[Dict[str, Any]]:
        qa = ascii_lower(query)
        lowest = any(term in qa for term in ["thap nhat", "nhe nhat", "nho nhat", "toi thieu", "it nhat"])
        items: List[Dict[str, Any]] = []
        for record in records:
            record_text_norm = ascii_lower(" ".join([
                source_text(record),
                str(record.get("qa_context") or ""),
                str(record.get("semantic_context") or ""),
                str(record.get("rag_text") or ""),
            ]))
            if any(term in record_text_norm for term in ["phuc hoi", "du 12 diem", "kiem tra kien thuc"]):
                continue
            if not any(term in record_text_norm for term in ["hanh vi", "vi pham", "ngoai viec bi ap dung", "hinh thuc xu phat"]):
                continue
            points = self._point_values(record)
            if not points:
                continue
            value = min(points) if lowest else max(points)
            if value <= 0:
                continue
            items.append({
                "points": value,
                "record": record,
                "snippet": self._snippet(source_text(record), 180),
            })
        ranked = sorted(items, key=lambda item: item["points"], reverse=not lowest)[:max(5, min(top_k, 12))]
        if not ranked:
            text = "Chưa tìm thấy bản ghi có dữ liệu trừ điểm GPLX đủ rõ để thống kê."
            return [self.document_lookup._synthetic_record(
                record_id="synthetic_aggregation:points:none",
                doc_name="Dữ liệu pháp luật giao thông",
                modality="aggregation",
                text=text,
                reason="aggregation_route",
                score=95.0,
            )]
        title = "mức trừ điểm thấp nhất" if lowest else "mức trừ điểm cao nhất"
        lines = [
            f"## Thống kê {title}",
            "",
            f"**Phạm vi tính:** {self._aggregation_scope_text(query, records)}.",
            "| Hạng | Điểm | Căn cứ | Trích đoạn |",
            "|---:|---:|---|---|",
        ]
        for idx, item in enumerate(ranked, start=1):
            lines.append(
                f"| {idx} | {item['points']} | {self._escape_table(self.document_lookup._direct_reference(item['record']))} | {self._escape_table(item['snippet'])} |"
            )
        synthetic = self.document_lookup._synthetic_record(
            record_id=f"synthetic_aggregation:points:{'min' if lowest else 'max'}",
            doc_name="Dữ liệu pháp luật giao thông",
            modality="aggregation",
            text="\n".join(lines),
            reason="aggregation_route",
            score=135.0,
        )
        support = [dict(item["record"]) for item in ranked]
        for record in support:
            record["prefer_legal_reference"] = True
        return [synthetic] + support[:max(top_k - 1, 0)]

    def _frequency_aggregation_records(self, query: str, records: List[Dict[str, Any]], *, top_k: int) -> List[Dict[str, Any]]:
        del query
        buckets: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for record in records:
            ref = record.get("legal_reference") if isinstance(record.get("legal_reference"), dict) else normalized_legal_reference(record)
            document = ref.get("document") or record.get("doc_name") or ""
            article = str(ref.get("article") or "")
            if not document or not article:
                continue
            text = ascii_lower(source_text(record))
            if "vi pham" not in text and "phat" not in text and not record.get("penalties"):
                continue
            key = (document, article)
            bucket = buckets.setdefault(key, {"document": document, "article": article, "count": 0, "records": []})
            bucket["count"] += 1
            if len(bucket["records"]) < 4:
                bucket["records"].append(record)
        ranked = sorted(buckets.values(), key=lambda item: item["count"], reverse=True)[:max(5, min(top_k, 12))]
        lines = [
            "## Thống kê điều có nhiều quy định/chế tài nhất trong dữ liệu",
            "",
            "**Không có dữ liệu thống kê số vụ vi phạm thực tế trong nguồn hiện tại.** Vì vậy tôi không thể kết luận điều nào 'hay bị vi phạm nhất' ngoài đời.",
            "Bảng dưới đây chỉ là thống kê theo **số bản ghi/đơn vị quy định có yếu tố vi phạm hoặc xử phạt** trong dữ liệu pháp lý đã trích xuất.",
            "",
            "| Hạng | Điều | Văn bản | Số đơn vị dữ liệu |",
            "|---:|---|---|---:|",
        ]
        for idx, item in enumerate(ranked, start=1):
            lines.append(f"| {idx} | Điều {item['article']} | {self._escape_table(item['document'])} | {item['count']} |")
        synthetic = self.document_lookup._synthetic_record(
            record_id="synthetic_aggregation:frequency",
            doc_name="Dữ liệu pháp luật giao thông",
            modality="aggregation",
            text="\n".join(lines),
            reason="aggregation_route",
            score=130.0,
        )
        support: List[Dict[str, Any]] = []
        for item in ranked:
            for record in item["records"]:
                tagged = dict(record)
                tagged["prefer_legal_reference"] = True
                support.append(tagged)
        return [synthetic] + support[:max(top_k - 1, 0)]

    def _license_suspension_aggregation_records(
        self,
        query: str,
        records: List[Dict[str, Any]],
        *,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        items = self._license_suspension_items(records)
        if not items:
            return [self.document_lookup._synthetic_record(
                record_id="synthetic_aggregation:license_suspension:none",
                doc_name="Dữ liệu pháp luật giao thông",
                modality="aggregation",
                text=(
                    "Chưa tìm thấy bản ghi mô tả rõ hành vi kèm hình thức tước giấy phép lái xe "
                    "trong phạm vi dữ liệu đã trích xuất."
                ),
                reason="aggregation_route",
                score=95.0,
            )]

        max_rows = self._env_int("RAG_AGGREGATION_CATALOG_MAX_ROWS", 120, minimum=12, maximum=160)
        displayed = items[:max_rows]
        matched_records = [item["record"] for item in items]
        lines = [
            "## Danh mục hành vi có hình thức tước giấy phép lái xe",
            "",
            f"**Phạm vi tính:** {self._aggregation_scope_text(query, matched_records)}.",
            (
                f"**Kết quả:** nhận diện {len(items)} hành vi/căn cứ riêng biệt có nội dung tước GPLX "
                "trong dữ liệu đã trích xuất."
            ),
            (
                "**Lưu ý:** chỉ sử dụng các đoạn luật gốc có ghi rõ hình thức tước GPLX; tham chiếu "
                "điểm/khoản được giải sang hành vi tương ứng khi dữ liệu cấu trúc cho phép."
            ),
            "",
            "| STT | Hành vi/nhóm hành vi | Hình thức tước | Căn cứ |",
            "|---:|---|---|---|",
        ]
        for idx, item in enumerate(displayed, start=1):
            lines.append(
                f"| {idx} | {self._escape_table(self._snippet(item['action'], 300))} | "
                f"{self._escape_table(self._snippet(item['suspension'], 220))} | "
                f"{self._escape_table(item['reference'])} |"
            )
        if len(items) > len(displayed):
            lines.extend([
                "",
                f"Còn {len(items) - len(displayed)} bản ghi phù hợp chưa hiển thị do giới hạn danh mục.",
            ])

        synthetic = self.document_lookup._synthetic_record(
            record_id="synthetic_aggregation:license_suspension",
            doc_name="Dữ liệu pháp luật giao thông",
            modality="aggregation",
            text="\n".join(lines),
            reason="aggregation_route",
            score=145.0,
        )
        support: List[Dict[str, Any]] = []
        seen = set()
        for item in displayed:
            for record in [item.get("action_record"), item.get("record")]:
                if not record:
                    continue
                key = record.get("source_chunk_id") or record.get("id") or self.document_lookup._direct_reference(record)
                if key in seen:
                    continue
                seen.add(key)
                tagged = dict(record)
                tagged["prefer_legal_reference"] = True
                tagged["retrieval_reasons"] = sorted(set(tagged.get("retrieval_reasons", []) + ["aggregation_support"]))
                support.append(tagged)
        support_limit = self._env_int("RAG_AGGREGATION_SUPPORT_MAX", 56, minimum=8, maximum=80)
        return [synthetic] + support[:max(top_k - 1, support_limit)]

    def _license_suspension_items(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        seen = set()
        seen_sanctions = set()
        for sanction_record in records:
            direct_ref = sanction_record.get("legal_reference") if isinstance(sanction_record.get("legal_reference"), dict) else {}
            document = ascii_lower(direct_ref.get("document") or sanction_record.get("doc_name") or "")
            if "nghi dinh 168" not in document:
                continue
            article = str(direct_ref.get("article") or "")
            if not article.isdigit():
                continue
            source = source_text(sanction_record)
            normalized = ascii_lower(source)
            if "tuoc" not in normalized:
                continue
            if "giay phep lai xe" not in normalized and "gplx" not in normalized:
                continue
            if self._is_non_action_suspension_rule(normalized):
                continue
            sanction_key = (
                self.document_lookup._direct_reference(sanction_record),
                ascii_lower(source)[:500],
            )
            if sanction_key in seen_sanctions:
                continue
            seen_sanctions.add(sanction_key)

            suspension = self._license_suspension_text(sanction_record)
            resolved_actions = self._resolve_suspension_actions(sanction_record, records)
            if not resolved_actions:
                action = self._license_suspension_action(sanction_record)
                if action:
                    resolved_actions = [(action, sanction_record)]

            for action, action_record in resolved_actions:
                action_ref = self.document_lookup._direct_reference(action_record)
                sanction_ref = self.document_lookup._direct_reference(sanction_record)
                reference = sanction_ref if action_ref == sanction_ref else f"{action_ref}; hình thức tước tại {sanction_ref}"
                key = (
                    ascii_lower(action)[:360],
                    ascii_lower(suspension)[:220],
                    reference,
                )
                if key in seen:
                    continue
                seen.add(key)
                items.append({
                    "action": action,
                    "suspension": suspension,
                    "reference": reference,
                    "action_record": action_record,
                    "record": sanction_record,
                })
        items.sort(key=lambda item: (self.document_lookup._direct_article_sort_key(item["action_record"]), ascii_lower(item["action"])))
        return items

    def _resolve_suspension_actions(
        self,
        sanction_record: Dict[str, Any],
        records: List[Dict[str, Any]],
    ) -> List[Tuple[str, Dict[str, Any]]]:
        sanction_ref = sanction_record.get("legal_reference") if isinstance(sanction_record.get("legal_reference"), dict) else {}
        document = str(sanction_ref.get("document") or sanction_record.get("doc_name") or "")
        article = str(sanction_ref.get("article") or "")
        source_norm = ascii_lower(source_text(sanction_record))
        specs: List[Tuple[str, Set[str]]] = []
        previous_end = 0
        for match in re.finditer(r"\bkhoan\s+(\d+)\b", source_norm):
            delimiter = max(source_norm.rfind(";", previous_end, match.start()), source_norm.rfind("\n", previous_end, match.start()))
            segment = source_norm[(delimiter + 1 if delimiter >= 0 else previous_end) : match.start()]
            points = set(re.findall(r"\bdiem\s+([a-z])\b", segment))
            specs.append((match.group(1), points))
            previous_end = match.end()
        if not specs:
            return []

        resolved: List[Tuple[str, Dict[str, Any]]] = []
        seen = set()
        for candidate in records:
            if candidate is sanction_record:
                continue
            candidate_ref = candidate.get("legal_reference") if isinstance(candidate.get("legal_reference"), dict) else {}
            if str(candidate_ref.get("document") or candidate.get("doc_name") or "") != document:
                continue
            if str(candidate_ref.get("article") or "") != article:
                continue
            candidate_source_norm = ascii_lower(source_text(candidate))
            if "tuoc" in candidate_source_norm and (
                "giay phep lai xe" in candidate_source_norm or "gplx" in candidate_source_norm
            ):
                continue
            clause = str(candidate_ref.get("clause") or "")
            point = ascii_lower(str(candidate_ref.get("point") or ""))
            if not any(clause == target_clause and (not points or point in points) for target_clause, points in specs):
                continue
            action = self._license_suspension_action(candidate)
            if not action:
                continue
            key = (ascii_lower(action), self.document_lookup._direct_reference(candidate))
            if key in seen:
                continue
            seen.add(key)
            resolved.append((action, candidate))
        return resolved

    def _is_non_action_suspension_rule(self, source_norm: str) -> bool:
        return any(
            term in source_norm
            for term in [
                "trinh tu, thu tuc tuoc",
                "nguyen tac tru diem",
                "tham quyen tru diem",
                "giay phep lai xe tich hop",
                "neu co hanh vi vi pham bi tuoc",
            ]
        )

    def _license_suspension_action(self, record: Dict[str, Any]) -> str:
        action = re.sub(r"\s+", " ", str(record.get("violation_content") or "")).strip(" .;:")
        action_norm = ascii_lower(action)
        excluded = [
            "trinh tu",
            "thu tuc",
            "nguyen tac",
            "tham quyen",
            "quy dinh ve cac loai giay phep",
            "giay phep lai xe tich hop",
            "ca nhan thuc hien nhieu hanh vi",
            "truong hop co hanh vi bi tuoc",
            "quy dinh ve viec ap dung hinh thuc tuoc",
        ]
        if action and not any(term in action_norm for term in excluded) and self._looks_like_violation_action(action_norm):
            return action

        qa_context = re.sub(r"\s+", " ", str(record.get("qa_context") or "")).strip(" .;:")
        if not qa_context:
            return ""
        action = re.split(
            r"\s+(?:bị|sẽ bị|chịu|còn bị|được áp dụng)\s+",
            qa_context,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" .;:")
        action_norm = ascii_lower(action)
        if (
            len(action.split()) < 4
            or any(term in action_norm for term in excluded)
            or not self._looks_like_violation_action(action_norm)
        ):
            return ""
        return action

    def _looks_like_violation_action(self, action_norm: str) -> bool:
        markers = [
            "dieu khien",
            "nguoi dieu khien",
            "khong ",
            "thuc hien hanh vi",
            "hanh vi vi pham",
            "vi pham tai",
            "lui xe",
            "quay dau",
            "di vao",
            "di nguoc",
            "chay qua",
            "vuot ",
            "dung xe",
            "do xe",
            "cho nguoi",
            "lang lach",
            "lap them",
            "su dung",
        ]
        return any(marker in action_norm for marker in markers)

    def _license_suspension_text(self, record: Dict[str, Any]) -> str:
        values = [
            source_text(record),
            str((record.get("penalties") or {}).get("license_suspension") or ""),
        ]
        for value in values:
            compact = re.sub(r"\s+", " ", value or "").strip()
            match = re.search(
                r"((?:có thể\s+)?(?:bị\s+|áp dụng\s+)?tước[^.;\n]{0,180})",
                compact,
                flags=re.IGNORECASE,
            )
            if match:
                return re.sub(r"\s+", " ", match.group(1)).strip(" .;:")
        return "Có áp dụng hình thức tước GPLX; bản ghi chưa nêu rõ thời hạn."

    def _looks_like_license_suspension_catalog(self, qa: str) -> bool:
        catalog_terms = [
            "cac hanh vi",
            "nhung hanh vi",
            "hanh vi nao",
            "danh sach hanh vi",
            "toan bo hanh vi",
            "liet ke hanh vi",
        ]
        license_terms = ["bang lai", "gplx", "giay phep lai xe"]
        return "tuoc" in qa and any(term in qa for term in catalog_terms) and any(term in qa for term in license_terms)

    def _penalty_amount_items(self, records: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
        qa = ascii_lower(query)
        only_individual = "ca nhan" in qa and "to chuc" not in qa
        items: List[Dict[str, Any]] = []
        seen = set()
        for record in records:
            summary = penalty_summary(record)
            text = source_text(record)
            text_norm = ascii_lower(text)
            text_values = self._money_values(text)
            structured_values = [
                value for value in [summary.get("fine_min_vnd"), summary.get("fine_max_vnd")]
                if isinstance(value, (int, float)) and value > 0
            ]
            has_fine_language = any(term in text_norm for term in ["phat tien", "muc phat tien"])
            if not has_fine_language and not structured_values:
                continue
            generic_limit = any(
                term in text_norm
                for term in [
                    "muc phat tien toi da",
                    "tham quyen phat tien",
                    "co quyen phat tien den",
                    "gia tri khong vuot qua",
                ]
            )
            if generic_limit and not any(term in text_norm for term in ["hanh vi", "thuc hien", "vi pham sau"]):
                continue
            values = structured_values if only_individual and structured_values else (text_values or structured_values)
            values = [int(value) for value in values if value and value > 0]
            if not values:
                continue
            ref = normalized_legal_reference(record)
            key = (
                record.get("source_chunk_id") or record.get("id"),
                min(values),
                max(values),
                ref.get("article"),
                ref.get("clause"),
                ref.get("point"),
            )
            if key in seen:
                continue
            seen.add(key)
            items.append({
                "amount_min": min(values),
                "amount_max": max(values),
                "record": record,
                "snippet": self._snippet(text, 220),
            })
        return items

    def _money_values(self, text: str) -> List[int]:
        values: List[int] = []
        pattern = re.compile(
            r"(?P<num>\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*(?P<unit>triệu\s*đồng|triệu|trieu\s*dong|trieu|đồng|dong)",
            re.IGNORECASE,
        )
        for match in pattern.finditer(text or ""):
            amount = self._parse_money_number(match.group("num"), match.group("unit"))
            if amount > 0:
                values.append(amount)
        return values

    def _parse_money_number(self, raw: str, unit: str) -> int:
        raw = str(raw or "").strip()
        unit_norm = ascii_lower(unit)
        if not raw:
            return 0
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", raw):
            value = float(re.sub(r"[.,]", "", raw))
        else:
            value = float(raw.replace(",", "."))
        if "trieu" in unit_norm and value < 100000:
            value *= 1_000_000
        return int(round(value))

    def _point_values(self, record: Dict[str, Any]) -> List[int]:
        values: List[int] = []
        penalty = penalty_summary(record)
        point = penalty.get("point_deduction")
        if isinstance(point, int):
            values.append(point)
        elif isinstance(point, str):
            values.extend(int(x) for x in re.findall(r"\d+", point))
        text = "\n".join(
            part for part in [
                source_text(record),
                str(record.get("qa_context") or ""),
                str(record.get("semantic_context") or ""),
                str(record.get("rag_text") or ""),
            ]
            if part
        )
        patterns = [
            r"trừ\s+(\d{1,2})\s+điểm",
            r"bị\s+trừ\s+(\d{1,2})\s+điểm",
            r"trừ\s+điểm[^.\n]{0,100}?(\d{1,2})\s+điểm",
            r"bị\s+trừ[^.\n]{0,100}?(\d{1,2})\s+điểm",
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                values.append(int(match.group(1)))
        return values

    def _looks_like_frequency_question(self, qa: str) -> bool:
        return any(term in qa for term in ["hay vi pham", "pho bien nhat", "thuong gap", "nhieu vi pham", "dieu nao vi pham nhat"])

    def _aggregation_scope_text(self, query: str, records: List[Dict[str, Any]]) -> str:
        documents = self.document_lookup._matching_documents(query)
        if documents:
            return ", ".join(documents)
        doc_names = sorted({
            record.get("doc_name") or (record.get("legal_reference") or {}).get("document") or ""
            for record in records
            if record.get("doc_name") or (record.get("legal_reference") or {}).get("document")
        })
        if len(doc_names) <= 3:
            return ", ".join(doc_names) or "toàn bộ dữ liệu đã nạp"
        return f"toàn bộ dữ liệu đã nạp ({len(doc_names)} văn bản)"

    def _format_vnd(self, amount: int) -> str:
        return f"{int(amount):,}".replace(",", ".") + " đồng"

    def _snippet(self, text: str, limit: int) -> str:
        compact = re.sub(r"\s+", " ", text or "").strip()
        if len(compact) <= limit:
            return compact
        return compact[: max(0, limit - 1)].rstrip() + "…"

    def _escape_table(self, text: str) -> str:
        return re.sub(r"\s+", " ", text or "").replace("|", "\\|").strip()
