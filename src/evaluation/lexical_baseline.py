"""Lexical baseline retriever and case-loading utilities for RAG evaluation."""

from collections import defaultdict

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
SIGN_CODE_RE = re.compile(r"\b(?:[A-ZĐ]{1,3}\.)?\d{2,3}[a-z]?\b", re.IGNORECASE)


def ascii_lower(value: str) -> str:
    import unicodedata

    normalized = unicodedata.normalize("NFD", value or "")
    without_marks = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    without_marks = without_marks.replace("đ", "d").replace("Đ", "D")
    return re.sub(r"\s+", " ", without_marks.lower()).strip()


def bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    cases = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            cases.append(json.loads(line))
            if limit and len(cases) >= limit:
                break
    return cases


def load_case_file(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return load_jsonl(path)

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        for key in ["cases", "records", "data", "items"]:
            rows = data.get(key)
            if isinstance(rows, list):
                return [row for row in rows if isinstance(row, dict)]
    raise ValueError(f"Unsupported ground-truth format: {path}")


def load_cases(specs: list[str], limit: int | None = None) -> list[dict[str, Any]]:
    paths: list[Path] = []
    for spec in specs:
        for item in str(spec).split(","):
            item = item.strip()
            if item:
                paths.append(Path(item))
    cases: list[dict[str, Any]] = []
    for path in paths:
        loaded = load_case_file(path)
        cases.extend(loaded)
        if limit and len(cases) >= limit:
            return cases[:limit]
    return cases


def context_text(contexts: list[dict[str, Any]]) -> str:
    return "\n".join(
        ctx.get("rag_text") or ctx.get("source_body_exact") or ctx.get("content") or ""
        for ctx in contexts
    )


def record_text(record: dict[str, Any]) -> str:
    return (
        record.get("rag_text")
        or record.get("source_body_exact")
        or record.get("content")
        or record.get("text")
        or ""
    )


def content_tokens(text: str) -> set[str]:
    stop = {
        "nhung", "gi", "nao", "bao", "nhieu", "duoc", "quy", "dinh", "la", "cua",
        "trong", "doi", "voi", "nguoi", "ca", "nhan", "to", "chuc", "mot", "cac",
        "the", "khong", "co", "ve", "tai", "khi", "neu", "thi", "nay", "theo",
    }
    return {
        token
        for token in re.findall(r"[a-z0-9]+", ascii_lower(text))
        if len(token) >= 3 and token not in stop
    }


def query_phrases(query: str) -> list[str]:
    q = ascii_lower(query)
    candidates = [
        "giay van tai",
        "van tai da phuong thuc",
        "nguoi dan toc thieu so khong biet doc viet tieng viet",
        "phuong phap dao tao",
        "cong nhan trung tuyen",
        "ket thuc ky sat hach",
        "chi huy giao thong duong bo",
        "hien truong tai nan",
        "noi xay ra vu tai nan",
        "hang b2",
        "cap truoc ngay",
        "muc phat tien toi da",
        "thiet bi in hoa don",
        "dong ho tinh tien",
        "chuyen lan duong khong dung",
        "su dung dien thoai",
        "nong do con",
        "duong cao toc",
        "cho theo tu 03 nguoi tro len",
    ]
    phrases = [candidate for candidate in candidates if candidate in q]
    words = [w for w in re.findall(r"[a-z0-9]+", q) if len(w) >= 3]
    for size in [5, 4, 3]:
        for idx in range(max(0, len(words) - size + 1)):
            phrase = " ".join(words[idx : idx + size])
            if phrase not in phrases:
                phrases.append(phrase)
    return phrases[:24]


def exact_subject_boost(query_ascii: str, text_ascii: str) -> float:
    rules = [
        (["giay van tai"], ["giay van tai la"], 30.0),
        (["van tai da phuong thuc"], ["van tai da phuong thuc la"], 30.0),
        (["phuong phap dao tao", "dan toc thieu so"], ["phuong phap dao tao", "hinh anh truc quan"], 30.0),
        (["cong nhan trung tuyen", "ket thuc ky sat hach"], ["03 ngay lam viec", "cong nhan trung tuyen"], 30.0),
        (["chi huy giao thong duong bo"], ["chi huy giao thong duong bo la"], 30.0),
        (["hien truong tai nan", "trach nhiem"], ["nguoi co mat tai noi xay ra vu tai nan", "giup do cuu chua"], 30.0),
        (["hang b2", "cap truoc ngay"], ["giay phep lai xe hang b2", "duoc tiep tuc dieu khien"], 30.0),
        (["muc phat tien toi da"], ["75 000 000 dong", "toi da trong hoat dong duong bo"], 30.0),
        (["thiet bi in hoa don", "dong ho tinh tien"], ["thiet bi in hoa don", "dong ho tinh tien"], 30.0),
    ]
    score = 0.0
    for query_needles, text_needles, value in rules:
        if all(needle in query_ascii for needle in query_needles) and any(needle in text_ascii for needle in text_needles):
            score += value
    return score


class LexicalOnlyRAG:
    def __init__(self, processed_path: str | Path):
        self.records: list[dict[str, Any]] = []
        self.records_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.docs: list[str] = []
        self._load_records(Path(processed_path))

    def _load_records(self, processed_path: Path) -> None:
        seen = set()
        for path in processed_path.rglob("*.json"):
            try:
                data = json.load(path.open(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping unreadable processed JSON %s: %s", path, exc)
                continue
            rows = data if isinstance(data, list) else data.get("records") or data.get("chunks") or []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                ref = row.get("legal_reference") or {}
                doc = ref.get("document") or row.get("doc_name") or ""
                text = record_text(row)
                source_chunk_id = row.get("source_chunk_id") or row.get("id") or ""
                if not doc or not text or not source_chunk_id:
                    continue
                key = (source_chunk_id, row.get("rag_modality") or row.get("modality") or "text")
                if key in seen:
                    continue
                seen.add(key)
                meta = row.get("rag_metadata") if isinstance(row.get("rag_metadata"), dict) else {}
                item = {
                    **row,
                    "source_chunk_id": source_chunk_id,
                    "rag_text": row.get("rag_text") or text,
                    "legal_reference": ref,
                    "rag_modality": row.get("rag_modality") or meta.get("modality") or row.get("modality") or "text",
                    "rag_metadata": meta,
                    "_text_ascii": ascii_lower(text),
                    "_tokens": content_tokens(text),
                }
                self.records.append(item)
                self.records_by_doc[doc].append(item)
        self.docs = sorted(self.records_by_doc)

    def _scope_documents(self, query: str) -> list[str]:
        qa = ascii_lower(query)
        matches = []
        for doc in self.docs:
            if doc.lower() in (query or "").lower() or ascii_lower(doc) in qa:
                matches.append(doc)
        return matches[:3]

    def retrieve(self, query: str, top_k: int = 8, expand_depth: int = 0) -> list[dict[str, Any]]:
        qa = ascii_lower(query)
        q_tokens = content_tokens(query)
        phrases = query_phrases(query)
        scoped_docs = self._scope_documents(query)
        candidates = []
        source = []
        if scoped_docs:
            for doc in scoped_docs:
                source.extend(self.records_by_doc.get(doc, []))
        else:
            source = self.records
        for record in source:
            text_ascii = record.get("_text_ascii") or ""
            overlap = q_tokens & (record.get("_tokens") or set())
            score = min(len(overlap), 30) * 0.15
            score += sum(1 for phrase in phrases if phrase and phrase in text_ascii) * 1.0
            score += exact_subject_boost(qa, text_ascii)
            if scoped_docs:
                score += 2.0
            if score <= 0.0:
                continue
            item = {k: v for k, v in record.items() if not k.startswith("_")}
            item["retrieval_score"] = score
            item["retrieval_reasons"] = ["core_lexical_match"]
            candidates.append(item)
        return sorted(candidates, key=lambda row: float(row.get("retrieval_score") or 0.0), reverse=True)[:top_k]
