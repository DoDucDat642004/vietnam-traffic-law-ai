import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from src.rag.legal_utils import (
    ascii_lower,
    extract_explicit_legal_refs,
    format_reference,
    normalized_legal_reference,
    record_image_paths,
    source_text,
)
from src.rag.query_classifiers import has_penalty_intent_terms


DOCUMENT_ALIASES = [
    (
        "Nghị định 168/2024/NĐ-CP",
        ["nghi dinh 168", "nghi dinh so 168", "nd 168", "168/2024", "168-2024"],
        ["Nghị định 168/2024/NĐ-CP"],
    ),
    (
        "Nghị định 336/2025/NĐ-CP",
        ["nghi dinh 336", "nghi dinh so 336", "nd 336", "336/2025", "336-2025"],
        ["Nghị định 336/2025/NĐ-CP"],
    ),
    (
        "Luật Đường bộ 2024",
        ["luat duong bo", "35/2024/qh15", "35-2024-qh15", "luat 35"],
        ["Luật Đường bộ 2024"],
    ),
    (
        "Luật Trật tự ATGT 2024",
        ["luat trat tu", "trat tu an toan giao thong", "36/2024/qh15", "36-2024-qh15", "luat 36"],
        ["Luật Trật tự ATGT 2024", "Luật Trật tự ATGT 2024 (Tiếp)"],
    ),
    (
        "QCVN 41:2024 (Thông tư 51/2024)",
        [
            "qcvn 41",
            "thong tu 51",
            "51/2024",
            "51-2024",
            "quy chuan 41",
            "quy chuan ve bao hieu duong bo",
            "quy chuan bbdb",
        ],
        ["QCVN 41:2024 (Thông tư 51/2024)"],
    ),
    (
        "Thông tư 35/2024/TT-BGTVT",
        ["thong tu 35", "35/2024/tt-bgtvt", "35-2024-tt-bgtvt"],
        ["Thông tư 35/2024/TT-BGTVT"],
    ),
]


class LegalDocumentLookup:
    """Document scope resolution, article overview grouping, and reference formatting."""

    DOCUMENT_ALIASES = DOCUMENT_ALIASES

    def __init__(
        self,
        vector_store: Any,
        *,
        records_by_ref_prefix: Optional[Callable[..., List[Dict[str, Any]]]] = None,
        sign_code_hints: Optional[Callable[[str], List[str]]] = None,
    ):
        self.vector_store = vector_store
        self._records_by_ref_prefix_cb = records_by_ref_prefix
        self._sign_code_hints_cb = sign_code_hints

    def _records_by_ref_prefix(self, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        if self._records_by_ref_prefix_cb is None:
            return []
        return self._records_by_ref_prefix_cb(*args, **kwargs)

    def _sign_code_hints(self, query: str) -> List[str]:
        if self._sign_code_hints_cb is None:
            return []
        return self._sign_code_hints_cb(query)

    def _looks_like_document_overview_query(self, query: str) -> bool:
        qa = ascii_lower(query)
        return bool(self._matching_documents(query)) and any(
            term in qa
            for term in [
                "bao nhieu dieu",
                "may dieu",
                "so dieu",
                "tong so dieu",
                "danh sach dieu",
                "co nhung dieu",
                "gom nhung dieu",
                "bao nhieu chuong",
                "may chuong",
                "cau truc van ban",
            ]
        )

    def _looks_like_legal_detail_query(self, query: str) -> bool:
        qa = ascii_lower(query)
        return bool(self._matching_documents(query)) and bool(re.search(r"\bdieu\s+\d+[a-z]?\b", qa)) and any(
            term in qa
            for term in [
                "chi tiet",
                "toan van",
                "day du",
                "noi dung",
                "quy dinh gi",
                "noi gi",
                "phan tich dieu",
                "tom tat dieu",
            ]
        )

    def _looks_like_penalty_query(self, query: str) -> bool:
        qa = ascii_lower(query)
        behavior_terms = [
            "vuot den do",
            "den tin hieu",
            "nong do con",
            "hoi con",
            "qua toc",
            "chay qua toc",
            "nguoc chieu",
            "khong doi mu",
            "chuyen lan",
            "duong cam",
            "khong co giay phep lai xe",
            "gplx het han",
        ]
        return (
            has_penalty_intent_terms(qa, include_amount=True)
            or "tam giu" in qa
            or any(term in qa for term in behavior_terms)
        )

    def _should_route_sign(self, query: str) -> bool:
        scoped_docs = set(self._matching_documents(query))
        if not scoped_docs:
            return True
        if any("QCVN 41" in doc for doc in scoped_docs):
            return True
        return bool(self._sign_code_hints(query))

    def _matching_documents(self, query: str) -> List[str]:
        qa = ascii_lower(query)
        matches: List[str] = []
        for _display, aliases, documents in self.DOCUMENT_ALIASES:
            if any(alias in qa for alias in aliases):
                matches.extend(documents)
        return list(dict.fromkeys(matches))

    def _query_document_scope(self, query: str) -> List[str]:
        explicit = self._matching_documents(query)
        if explicit:
            return explicit
        return self._inferred_document_scope(query)

    def _inferred_document_scope(self, query: str) -> List[str]:
        qa = ascii_lower(query)
        penalty_context = self._looks_like_penalty_query(query) or any(
            term in qa
            for term in [
                "hinh thuc xu phat",
                "tham quyen xu phat",
                "quyet dinh xu phat",
                "lap bien ban",
                "tuoc quyen su dung giay phep",
            ]
        )
        if not penalty_context:
            return []

        nd336_terms = [
            "hoat dong duong bo",
            "hanh lang an toan duong bo",
            "dat danh cho ket cau ha tang",
            "ket cau ha tang duong bo",
            "pham vi bao ve ket cau",
            "duong bo dang khai thac",
            "ham duong bo",
            "gam cau",
            "mai duong",
            "tram thu phi",
            "thu phi dien tu",
            "tai khoan giao thong",
            "the dau cuoi",
            "he thong thanh toan dien tu giao thong",
            "xe taxi",
            "xe buyt",
            "phan mem ket noi van tai",
            "cho thue phuong tien tu lai",
            "co so dao tao",
            "giang vien",
            "tham tra an toan giao thong",
            "thi cong tren duong bo",
            "lap thiet bi canh bao",
            "den canh bao",
            "ban giao ho so hoan thanh cong trinh",
            "chan tha gia suc",
            "dot lua",
            "cong chao",
            "bien quang cao",
            "thao do, di chuyen",
            "lam sai lech bien bao",
            "chu tich uy ban nhan dan cap xa",
            "ubnd cap xa",
            "giam doc cong an cap tinh",
            "tien hanh cac hoat dong ghi trong giay phep",
        ]
        if any(term in qa for term in nd336_terms):
            return ["Nghị định 336/2025/NĐ-CP"]
        return []

    def _documents_from_records(self, records: List[Dict[str, Any]]) -> List[str]:
        documents: List[str] = []
        for record in records:
            ref = normalized_legal_reference(record)
            doc = ref.get("document") or record.get("doc_name") or ""
            if doc and doc not in documents:
                documents.append(doc)
        return documents[:3]

    def _documents_containing_article(self, article: str) -> List[str]:
        documents: List[str] = []
        for record in self.vector_store.records:
            ref = normalized_legal_reference(record)
            if str(ref.get("article") or "") != str(article):
                continue
            doc = ref.get("document") or record.get("doc_name") or ""
            if doc and doc not in documents:
                documents.append(doc)
        return documents

    def _group_document_articles(self, documents: List[str]) -> List[Tuple[str, List[Dict[str, Any]]]]:
        requested = set(documents)
        grouped: List[Tuple[str, List[Dict[str, Any]]]] = []
        handled_docs: Set[str] = set()
        for display, _aliases, group_docs in self.DOCUMENT_ALIASES:
            if not requested.intersection(group_docs):
                continue
            rows = self._document_article_rows(group_docs)
            if rows:
                grouped.append((display, rows))
                handled_docs.update(group_docs)

        for document in documents:
            if document in handled_docs:
                continue
            rows = self._document_article_rows([document])
            if rows:
                grouped.append((document, rows))
        return grouped

    def _document_article_rows(self, documents: List[str]) -> List[Dict[str, Any]]:
        document_set = set(documents)
        by_article: Dict[str, Dict[str, Any]] = {}
        for record in self.vector_store.records:
            ref = normalized_legal_reference(record)
            doc = ref.get("document") or record.get("doc_name") or ""
            article = str(ref.get("article") or "")
            if doc not in document_set or not re.fullmatch(r"\d+[a-z]?", article, flags=re.IGNORECASE):
                continue
            text = source_text(record).strip()
            if not text:
                continue
            if not self._is_direct_article_heading(article, text):
                continue
            score = self._article_heading_score(record, article)
            current = by_article.get(article)
            if current is None or score > float(current.get("score") or 0):
                by_article[article] = {
                    "article": article,
                    "title": self._article_heading_text(article, text),
                    "record": record,
                    "score": score,
                    "chapter": ref.get("chapter") or "",
                }
        return sorted(by_article.values(), key=lambda row: self._article_number_key(str(row.get("article") or "")))

    def _is_direct_article_heading(self, article: str, text: str) -> bool:
        normalized = ascii_lower(re.sub(r"\s+", " ", text or "").strip())
        return bool(re.match(rf"^#?\s*dieu\s+{re.escape(ascii_lower(article))}\b", normalized))

    def _article_heading_score(self, record: Dict[str, Any], article: str) -> float:
        ref = normalized_legal_reference(record)
        text = ascii_lower(source_text(record))
        score = 0.0
        if not ref.get("clause") and not ref.get("point"):
            score += 10.0
        if text.startswith((f"dieu {article}", f"dieu {article}.")):
            score += 6.0
        if len(text) <= 900:
            score += 1.0
        if record_image_paths(record):
            score += 0.2
        return score

    def _article_heading_text(self, article: str, text: str) -> str:
        compact = re.sub(r"\s+", " ", text or "").strip()
        if not compact:
            return f"Điều {article}"
        return compact[:700].rstrip()

    def _format_document_overview(self, display_doc: str, article_rows: List[Dict[str, Any]]) -> str:
        chapters = [str(row.get("chapter") or "") for row in article_rows if row.get("chapter")]
        chapters = list(dict.fromkeys(chapters))
        numeric_articles = sorted({
            int(str(row.get("article") or ""))
            for row in article_rows
            if str(row.get("article") or "").isdigit()
        })
        missing_articles: List[int] = []
        if numeric_articles and numeric_articles[0] == 1:
            missing_articles = sorted(set(range(1, numeric_articles[-1] + 1)) - set(numeric_articles))
        lines = [
            f"## Tổng quan {display_doc}",
            "",
            (
                f"**Kết luận:** trong dữ liệu đã trích xuất, `{display_doc}` có "
                f"**{len(article_rows)} tiêu đề điều được nhận diện trực tiếp**."
            ),
        ]
        if missing_articles:
            lines.append(
                "**Cảnh báo độ phủ:** chuỗi số điều đang thiếu "
                + ", ".join(f"Điều {article}" for article in missing_articles[:20])
                + ("..." if len(missing_articles) > 20 else "")
                + "; cần kiểm tra lại tài liệu gốc trước khi coi số trên là tổng số điều chính thức."
            )
        if chapters:
            lines.append(f"**Metadata chương/mục:** {len(chapters)} nhóm ({', '.join(chapters)}).")
        lines.extend([
            "",
            "| STT | Điều | Chương | Tiêu đề/nội dung mở đầu |",
            "|---:|---|---|---|",
        ])
        for idx, row in enumerate(article_rows, start=1):
            article = str(row.get("article") or "")
            title = self._clean_article_title(article, str(row.get("title") or "").strip())
            chapter = str(row.get("chapter") or "")
            lines.append(f"| {idx} | Điều {article} | {chapter or '-'} | {title} |")
        return "\n".join(lines)

    def _clean_article_title(self, article: str, title: str) -> str:
        compact = re.sub(r"\s+", " ", title or "").strip(" .")
        compact = re.sub(rf"^Điều\s+{re.escape(article)}\s*\.?\s*", "", compact, flags=re.IGNORECASE)
        compact = compact.replace("|", "\\|")
        return compact or f"Nội dung Điều {article}"

    def _explicit_ref_from_query(self, query: str) -> Dict[str, str]:
        refs = extract_explicit_legal_refs(query)
        if refs:
            return refs[0]
        match = re.search(r"\bdieu\s+(?P<article>\d+[a-z]?)\b", ascii_lower(query))
        if not match:
            return {}
        return {"article": match.group("article"), "clause": "", "point": ""}

    def _article_detail_records(self, document: str, article: str, *, clause: str = "", point: str = "") -> List[Dict[str, Any]]:
        records = self._records_by_ref_prefix(
            document,
            article,
            clause=clause,
            point=point,
            reason="legal_detail_prefix",
            boost=8.0,
        )
        for record in records:
            record["retrieval_reasons"] = sorted(set(record.get("retrieval_reasons", []) + ["legal_detail_route"]))
        return records

    def _format_legal_detail(
        self,
        display_doc: str,
        article: str,
        records: List[Dict[str, Any]],
        *,
        clause: str = "",
        point: str = "",
    ) -> str:
        target = f"Điều {article}"
        if clause:
            target = f"Khoản {clause} {target}"
        if point:
            target = f"Điểm {point} {target}"
        lines = [
            f"CHI TIẾT {target} - {display_doc}",
            f"Số đơn vị trích xuất dưới nhánh này: {len(records)}",
            "Nội dung gốc đã gom theo thứ tự Điều/Khoản/Điểm:",
        ]
        for record in records:
            text = source_text(record).strip()
            if not text:
                continue
            lines.append(f"\n[{format_reference(record)}]\n{text}")
        return "\n".join(lines)

    def _display_document_for_documents(self, documents: List[str], records: List[Dict[str, Any]]) -> str:
        doc_set = set(documents)
        for display, _aliases, group_docs in self.DOCUMENT_ALIASES:
            if doc_set.intersection(group_docs):
                return display
        if records:
            ref = normalized_legal_reference(records[0])
            return ref.get("document") or records[0].get("doc_name") or "Văn bản pháp luật"
        return documents[0] if documents else "Văn bản pháp luật"

    def _synthetic_record(
        self,
        *,
        record_id: str,
        doc_name: str,
        modality: str,
        text: str,
        reason: str,
        score: float,
        legal_reference: Optional[Dict[str, Any]] = None,
        image_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        ref = dict(legal_reference or {"document": doc_name})
        ref.setdefault("document", doc_name)
        source_chunk_id = record_id.replace("_", "-")
        record = {
            "source_chunk_id": source_chunk_id,
            "id": record_id,
            "doc_name": doc_name,
            "legal_reference": ref,
            "source_body_exact": text,
            "rag_text": text,
            "rag_modality": modality,
            "retrieval_score": score,
            "retrieval_reasons": [reason],
        }
        if image_paths:
            record["image_paths"] = image_paths
            record["image_path"] = image_paths[0]
        return record

    def _record_images(self, records: List[Dict[str, Any]]) -> List[str]:
        images: List[str] = []
        seen = set()
        for record in records:
            for path in record_image_paths(record):
                if path in seen:
                    continue
                seen.add(path)
                images.append(path)
        return images

    def _document_scope_filter_boost(self, query: str, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        scoped_docs = set(self._query_document_scope(query))
        if not scoped_docs:
            return records
        scoped: List[Dict[str, Any]] = []
        for record in records:
            ref = normalized_legal_reference(record)
            doc = ref.get("document") or record.get("doc_name") or ""
            if doc not in scoped_docs:
                continue
            item = record
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + 3.0
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + ["document_scope_boost"]))
            scoped.append(item)
        return scoped or records

    def _safe_doc_id(self, value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", ascii_lower(value)).strip("_") or "document"

    def _article_sort_key(self, record: Dict[str, Any]) -> Tuple[Any, ...]:
        ref = normalized_legal_reference(record)
        return (
            self._article_number_key(str(ref.get("article") or "")),
            self._number_or_high(ref.get("clause")),
            self._point_sort_key(str(ref.get("point") or "")),
            str(record.get("source_chunk_id") or record.get("id") or ""),
        )

    def _direct_article_sort_key(self, record: Dict[str, Any]) -> Tuple[Any, ...]:
        ref = record.get("legal_reference") if isinstance(record.get("legal_reference"), dict) else {}
        return (
            self._article_number_key(str(ref.get("article") or "")),
            self._number_or_high(ref.get("clause")),
            self._point_sort_key(str(ref.get("point") or "")),
            str(record.get("source_chunk_id") or record.get("id") or ""),
        )

    def _direct_reference(self, record: Dict[str, Any]) -> str:
        ref = record.get("legal_reference") if isinstance(record.get("legal_reference"), dict) else {}
        if not ref:
            return format_reference(record)
        parts = []
        if ref.get("point"):
            parts.append(f"Điểm {ref.get('point')}")
        if ref.get("clause"):
            parts.append(f"Khoản {ref.get('clause')}")
        if ref.get("article"):
            parts.append(f"Điều {ref.get('article')}")
        if ref.get("section"):
            parts.append(f"Mục {ref.get('section')}")
        if ref.get("chapter"):
            parts.append(f"Chương {ref.get('chapter')}")
        parts.append(record.get("doc_name") or ref.get("document") or "Văn bản pháp luật")
        return ", ".join(str(part) for part in parts if part)

    def _article_number_key(self, value: str) -> Tuple[int, str]:
        match = re.match(r"(\d+)([a-z]?)", ascii_lower(value))
        if not match:
            return (9999, ascii_lower(value))
        return (int(match.group(1)), match.group(2) or "")

    def _number_or_high(self, value: Any) -> int:
        text = str(value or "")
        return int(text) if text.isdigit() else 0

    def _point_sort_key(self, value: str) -> Tuple[int, str]:
        text = ascii_lower(value)
        if not text:
            return (0, "")
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        idx = alphabet.find(text[:1])
        return (idx + 1 if idx >= 0 else 99, text)
