import re
import unicodedata
from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict, field_validator

SIGN_CODE_RE = re.compile(r"\b(?:DP|IE|P|W|R|I|S|E)\s*\.?\s*\d{2,3}[a-zđ]?\b", re.IGNORECASE)
SIGN_CODE_WITH_PREFIX_RE = SIGN_CODE_RE
LICENSE_A12_RE = re.compile(
    r"\b(?:bang(?:\s+lai(?:\s+xe)?)?|gplx|giay\s+phep\s+lai\s+xe)(?:\s+hang)?\s+a[12]\b"
)
LEGAL_REF_RE = re.compile(
    r"(?:(?:điểm)\s+(?P<point>[a-zđ])\s+)?"
    r"(?:(?:khoản)\s+(?P<clause>\d+)\s+)?"
    r"(?:điều)\s+(?P<article>\d+[a-z]?)",
    re.IGNORECASE,
)
_VALID_ARTICLE_RE = re.compile(r"^\d+[a-z]?(?:\s*[-,]\s*\d+[a-z]?)*$", re.IGNORECASE)
_VALID_CLAUSE_RE = re.compile(r"^\d+(?:\s*[-,]\s*\d+)*$")
_VALID_POINT_RE = re.compile(r"^[a-zđ]$", re.IGNORECASE)


class LegalReferenceSchema(BaseModel):
    """Declarative validator that strips corrupted article/clause/point fragments."""

    model_config = ConfigDict(extra="allow")

    article: str = ""
    clause: str = ""
    point: str = ""

    @field_validator("article", mode="before")
    @classmethod
    def _clean_article(cls, value: Any) -> str:
        text = str(value or "").strip()
        return text if text and _VALID_ARTICLE_RE.fullmatch(text) else ""

    @field_validator("clause", mode="before")
    @classmethod
    def _clean_clause(cls, value: Any) -> str:
        text = str(value or "").strip()
        return text if text and _VALID_CLAUSE_RE.fullmatch(text) else ""

    @field_validator("point", mode="before")
    @classmethod
    def _clean_point(cls, value: Any) -> str:
        text = str(value or "").strip()
        return text if text and _VALID_POINT_RE.fullmatch(text) else ""

_ASCII_FOLD_TABLE = {
    cp: None
    for cp in range(0x0300, 0x3000)
    if unicodedata.category(chr(cp)) == "Mn"
}
_ASCII_FOLD_TABLE[ord("đ")] = "d"
_ASCII_FOLD_TABLE[ord("Đ")] = "d"


def ascii_lower(value: str) -> str:
    """Standardizes strings for consistent search by removing diacritics and normalizing whitespace in C."""
    if not value:
        return ""
    folded = unicodedata.normalize("NFD", value).translate(_ASCII_FOLD_TABLE).lower()
    return " ".join(folded.split())

def looks_like_statutory_fine_cap_query(query: str) -> bool:
    """Distinguishes a stated legal fine cap from a ranking of high-fine violations."""
    qa = ascii_lower(query)
    if "muc phat tien toi da" not in qa:
        return False
    if not any(term in qa for term in ["ca nhan", "to chuc", "doi tuong"]):
        return False
    ranking_terms = [
        "hanh vi nao",
        "cao nhat",
        "nang nhat",
        "top",
        "xep hang",
        "thong ke",
        "tong hop",
    ]
    return not any(term in qa for term in ranking_terms)

def normalize_sign_code(value: str) -> str:
    """Canonicalizes sign codes for uniform lookup."""
    if not value:
        return ""
    return re.sub(r"[\s.]+", "", value).upper()


def sign_group_from_code(code: str) -> str:
    """Identifies the legal category of a sign based on its code prefix."""
    norm = normalize_sign_code(code)
    mapping = (
        ("DP", "highway"),
        ("IE", "highway"),
        ("P", "prohibition"),
        ("W", "warning"),
        ("R", "mandatory"),
        ("I", "guide"),
        ("S", "supplementary"),
    )
    for prefix, group in mapping:
        if norm.startswith(prefix):
            return group
    return "unknown"

def public_asset_path(path: str) -> str:
    """Converts internal file paths to public-facing URLs."""
    if not path:
        return ""
    normalized = str(path).strip().replace("\\", "/")
    if not normalized:
        return ""
    if normalized.startswith(("http://", "https://")):
        return normalized
    if normalized.startswith("/processed/"):
        return normalized
    if normalized.startswith("processed/"):
        return "/" + normalized
    marker = "data/processed/"
    if marker in normalized:
        relative = normalized.split(marker, 1)[1]
    elif normalized.startswith("/"):
        return normalized
    else:
        relative = normalized
    relative = relative.lstrip("/")
    return "/processed/" + relative

def record_image_paths(record: Dict[str, Any]) -> List[str]:
    """Collects all source/table/figure image paths attached to one RAG record."""
    paths: List[str] = []
    seen = set()

    def add(path: Any) -> None:
        if not path:
            return
        value = str(path).strip()
        if not value or value in seen:
            return
        seen.add(value)
        paths.append(value)

    add(record.get("image_path"))
    for path in record.get("image_paths") or []:
        add(path)

    meta = record.get("rag_metadata") or {}
    for path in meta.get("image_paths") or []:
        add(path)

    table = record.get("table")
    if isinstance(table, dict):
        add(table.get("image_path"))
    for table in record.get("tables") or []:
        if isinstance(table, dict):
            add(table.get("image_path"))

    figure = record.get("figure")
    if isinstance(figure, dict):
        add(figure.get("image_path"))
    for figure in record.get("figures") or []:
        if isinstance(figure, dict):
            add(figure.get("image_path"))

    return paths

def merge_record_assets(base: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    """Merges duplicate chunk records without dropping table/figure/page images."""
    image_paths: List[str] = []
    seen_paths = set()
    for record in (base, incoming):
        for path in record_image_paths(record):
            if path not in seen_paths:
                seen_paths.add(path)
                image_paths.append(path)
    if image_paths:
        base["image_paths"] = image_paths
        if not base.get("image_path"):
            base["image_path"] = image_paths[0]

    for field, key_fields in {
        "tables": ("id", "page", "image_path"),
        "figures": ("id", "code", "image_path"),
    }.items():
        merged = []
        seen = set()
        for record in (base, incoming):
            for item in record.get(field) or []:
                if not isinstance(item, dict):
                    continue
                key = tuple(str(item.get(key) or "") for key in key_fields)
                if key in seen:
                    continue
                seen.add(key)
                merged.append(item)
        if merged:
            base[field] = merged

    for singular, plural in [("table", "tables"), ("figure", "figures")]:
        item = incoming.get(singular)
        if isinstance(item, dict):
            existing = base.get(plural) if isinstance(base.get(plural), list) else []
            if item not in existing:
                base[plural] = [*existing, item]
            if not isinstance(base.get(singular), dict):
                base[singular] = item

    base["retrieval_reasons"] = sorted(set((base.get("retrieval_reasons") or []) + (incoming.get("retrieval_reasons") or [])))
    base_score = float(base.get("retrieval_score") or 0)
    incoming_score = float(incoming.get("retrieval_score") or 0)
    base["retrieval_score"] = max(base_score, incoming_score) + 0.05 * min(base_score, incoming_score)

    if incoming.get("matched_table_rows"):
        rows = base.get("matched_table_rows") if isinstance(base.get("matched_table_rows"), list) else []
        for row in incoming.get("matched_table_rows") or []:
            if row not in rows:
                rows.append(row)
        base["matched_table_rows"] = rows

    return base

def looks_like_sign_query(query: str) -> bool:
    """Heuristic check for sign-related queries."""
    q = query.lower()
    return any(k in q for k in ["biển báo", "biển cấm", "hình dạng"]) or bool(SIGN_CODE_WITH_PREFIX_RE.search(query))

_NON_TABLE_BANG_RE = re.compile(
    r"\bbang\s+(?:"
    r"quang\s+cao|hieu|ten|dien\s+tu|chi\s+dan|so(?:\s+xe)?|"
    r"lai|a[12]?|b[12e]?|c[1e]?|d[12e]?|e|gplx|giay\s+phep|"
    r"o\s+to|xe|mo\s+to|gan\s+may|phuong\s+tien|"
    r"tien|van\s+ban|den|coi|tay|mat|mieng"
    r")\b|\btuoc\s+bang\b"
)


def looks_like_table_query(query: str) -> bool:
    """Heuristic check for technical table-related queries."""
    raw_lower = (query or "").lower()
    q = ascii_lower(query)
    table_terms = [
        "bang phu luc",
        "bang trong phu luc",
        "tra bang",
        "bang thong so",
        "bang quy chuan",
        "dong cot",
        "dong du lieu",
        "cot du lieu",
        "tong so gio",
        "tong thoi gian dao tao",
    ]
    if any(term in q for term in table_terms):
        return True
    # When Vietnamese diacritics are present, 'bằng' (by/license) is never 'bảng' (table).
    if "bằng" in raw_lower and "bảng" not in raw_lower:
        return False
    scrubbed = _NON_TABLE_BANG_RE.sub(" ", q)
    return bool(re.search(r"\bbang\b", scrubbed))

def format_reference(record: Dict[str, Any]) -> str:
    """Formats a legal citation (e.g., 'Khoản 1 Điều 5 Nghị định 168/2024/NĐ-CP')."""
    ref = normalized_legal_reference(record)
    parts = []
    for field_name, label in (
        ("point", "Điểm"),
        ("clause", "Khoản"),
        ("article", "Điều"),
        ("section", "Mục"),
        ("chapter", "Chương"),
    ):
        if ref.get(field_name):
            parts.append(f"{label} {ref.get(field_name)}")

    doc_name = record.get("doc_name") or ref.get("document") or "Văn bản pháp luật"
    parts.append(doc_name)
    return ", ".join(str(part) for part in parts if part)

def source_chunk_ref(source_chunk_id: str) -> Dict[str, str]:
    """Parses structural components from a standardized source chunk ID."""
    parts = (source_chunk_id or "").rsplit("_", 4)
    if len(parts) != 5:
        return {}
    doc, article, clause, point, _suffix = parts
    valid_article = article == "0" or bool(re.fullmatch(r"\d+[a-z]?", article, flags=re.IGNORECASE))
    valid_clause = clause == "0" or bool(re.fullmatch(r"\d+", clause))
    valid_point = point == "0" or bool(re.fullmatch(r"[a-zđ]", point, flags=re.IGNORECASE))
    if not (valid_article and valid_clause and valid_point):
        return {}
    return {
        "doc": doc.replace("_", " "),
        "article": article if article != "0" else "",
        "clause": clause if clause != "0" else "",
        "point": point if point != "0" else "",
    }

def normalized_legal_reference(record: Dict[str, Any]) -> Dict[str, Any]:
    """Ensures consistent, schema-validated legal metadata across sources."""
    ref = dict(record.get("legal_reference") or {})
    if not record.get("prefer_legal_reference"):
        source_ref = source_chunk_ref(record.get("source_chunk_id") or record.get("id") or "")
        if source_ref:
            ref["article"] = source_ref["article"]
            ref["clause"] = source_ref["clause"]
            ref["point"] = source_ref["point"]
    return LegalReferenceSchema.model_validate(ref).model_dump()

def source_text(record: Dict[str, Any]) -> str:
    """Extracts the best available source body for LLM reasoning."""
    raw = (
        record.get("source_body_exact") or
        record.get("rag_text") or
        record.get("violation_content") or
        record.get("original_text") or
        record.get("content") or ""
    )
    return re.sub(r"\[INTERNAL_PAGE_MARKER_\d+\]\s*", "", raw) if "[INTERNAL_PAGE_MARKER_" in raw else raw

def tokenize(text: str) -> List[str]:
    """Simple alphanumeric tokenizer."""
    return re.findall(r"\w+", (text or "").lower())

def extract_explicit_legal_refs(query: str) -> List[Dict[str, str]]:
    """Extracts Article/Clause patterns from a natural language query."""
    refs = []
    for match in LEGAL_REF_RE.finditer(query or ""):
        refs.append({
            "article": (match.group("article") or "").upper(),
            "clause": match.group("clause") or "",
            "point": match.group("point") or "",
        })
    return refs

def penalty_summary(record: Dict[str, Any]) -> Dict[str, Any]:
    """Summarizes penalty data for consistent indexing and display."""
    penalties = record.get("penalties") or {}
    main = penalties.get("main_penalty") or {}
    return {
        "fine_min_vnd": main.get("min_amount_vnd") or main.get("individual_min_vnd"),
        "fine_max_vnd": main.get("max_amount_vnd") or main.get("individual_max_vnd"),
        "point_deduction": penalties.get("point_deduction"),
        "license_suspension": penalties.get("license_suspension"),
        "raw_penalty_text": main.get("raw_penalty_text") or main.get("description"),
    }

def looks_like_procedure(record: Dict[str, Any]) -> bool:
    """Detects if a record describes an administrative procedure."""
    text = source_text(record).lower()
    keywords = ["thủ tục", "hồ sơ", "trình tự", "thời hạn", "nộp", "đăng ký"]
    return any(k in text for k in keywords)

def record_text_for_index(record: Dict[str, Any]) -> str:
    """Aggregates all searchable text components for vector indexing."""
    return "\n".join(x for x in [
        format_reference(record),
        record.get("semantic_context") or "",
        source_text(record),
    ] if x).strip()

def ref_key(document: str, article: str = "", clause: str = "", point: str = "") -> str:
    """Generates a standardized lookup key for legal references."""
    parts = [document or ""]
    if article:
        parts.append(f"D{article}")
    if clause:
        parts.append(f"K{clause}")
    if point:
        parts.append(f"P{point}")
    return "|".join(parts)

def record_ref_key(record: Dict[str, Any]) -> str:
    """Extracts a standardized lookup key from a record's legal metadata."""
    ref = normalized_legal_reference(record)
    return ref_key(
        ref.get("document") or record.get("doc_name") or "",
        str(ref.get("article") or ""),
        str(ref.get("clause") or ""),
        str(ref.get("point") or ""),
    )

_ND168_ENTITY_SCOPE_BY_ARTICLE: Dict[str, str] = {
    "6": "car",
    "13": "car",
    "7": "motorbike",
    "14": "motorbike",
    "8": "specialized",
    "15": "specialized",
    "9": "bicycle",
    "10": "pedestrian",
    "32": "owner",
}


def infer_entity_scope(record_or_doc: Any, article: str = "") -> str:
    """Deterministically derives structural entity scope from statute + article."""
    if isinstance(record_or_doc, dict):
        meta = record_or_doc.get("rag_metadata") or {}
        existing = str(meta.get("entity_scope") or record_or_doc.get("entity_scope") or "").strip()
        if existing:
            return existing
        ref = normalized_legal_reference(record_or_doc)
        doc_name = str(record_or_doc.get("doc_name") or ref.get("document") or meta.get("doc") or "")
        art = str(record_or_doc.get("article") or ref.get("article") or meta.get("article") or "")
    else:
        doc_name = str(record_or_doc or "")
        art = str(article or "")

    doc_norm = ascii_lower(doc_name)
    if "nghi dinh 168" in doc_norm:
        return _ND168_ENTITY_SCOPE_BY_ARTICLE.get(art, "all")
    if "nghi dinh 336" in doc_norm:
        return "organization"
    return "all"


def build_vector_metadata(record: Dict[str, Any], modality: str = "text", image_path: str = "") -> Dict[str, Any]:
    """
    Constructs a flattened metadata dictionary for vector database storage.
    Ensures high-speed filtering by legal attributes.
    """
    ref = normalized_legal_reference(record)
    penalty = penalty_summary(record)
    doc_name = record.get("doc_name") or ref.get("document") or ""
    article = str(ref.get("article") or "")
    
    sign_codes = sorted({
        normalize_sign_code(match.group(0))
        for match in SIGN_CODE_RE.finditer(source_text(record))
    })
    
    return {
        "source_chunk_id": record.get("source_chunk_id") or record.get("id") or "",
        "doc": doc_name,
        "article": article,
        "clause": str(ref.get("clause") or ""),
        "point": str(ref.get("point") or ""),
        "entity_scope": infer_entity_scope(doc_name, article),
        "modality": modality,
        "has_sign": bool(sign_codes),
        "has_penalty": bool(penalty.get("raw_penalty_text")),
        "sign_codes": sign_codes,
        "image_paths": sorted({x for x in [image_path, record.get("image_path")] if x}),
        "fine_min_vnd": penalty.get("fine_min_vnd"),
        "fine_max_vnd": penalty.get("fine_max_vnd"),
    }
