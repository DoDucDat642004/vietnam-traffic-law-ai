"""Deterministic post-retrieval structural context assembly for legal provisions.

Runs after RRF ranking selects top-K seed provisions so structural neighbors
(parent fine-bracket clauses, child points of stem clauses, and same-article
supplemental sanctions) are attached without distorting primary rank order.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from src.rag.legal_utils import (
    ascii_lower,
    normalized_legal_reference,
    source_text,
)

_SUPPLEMENTAL_SANCTION_CLAUSES: Dict[str, Set[str]] = {
    "6": {"15", "16"},
    "7": {"12", "13"},
    "8": {"10", "11"},
    "9": {"5"},
}
_SANCTION_BODY_RE = re.compile(
    r"\b(?:tuoc\s+quyen\s+su\s+dung|tru\s+(?:\d+\s+)?diem|tich\s+thu)\b",
    re.IGNORECASE,
)


def _record_key(rec: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    ref = normalized_legal_reference(rec)
    return (
        ascii_lower(ref.get("document") or rec.get("doc_name") or ""),
        str(ref.get("article") or ""),
        str(ref.get("clause") or ""),
        ascii_lower(str(ref.get("point") or "")),
        str(rec.get("rag_modality") or "text"),
    )


def _with_assembled_score(record: Dict[str, Any], min_score: float, reason: str) -> Dict[str, Any]:
    item = dict(record)
    item["retrieval_rank_score"] = max(float(item.get("retrieval_rank_score") or 0.0), min_score)
    item["retrieval_score"] = max(float(item.get("retrieval_score") or 0.0), min_score)
    item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + [reason]))
    return item


class LegalContextAssembler:
    """Completes retrieved legal seed chunks with their structural legal context."""

    def __init__(self, vector_store: Any):
        self.vector_store = vector_store

    def assemble(
        self,
        query: str,
        seed_records: List[Dict[str, Any]],
        *,
        max_total: int = 16,
    ) -> List[Dict[str, Any]]:
        if not seed_records:
            return []

        assembled: List[Dict[str, Any]] = []
        seen_keys: Set[Tuple[str, str, str, str, str]] = set()
        query_tokens = set(re.findall(r"[a-z0-9]+", ascii_lower(query)))
        deferred_additions: List[Dict[str, Any]] = []

        def append_unique(rec: Dict[str, Any]) -> None:
            key = _record_key(rec)
            if key not in seen_keys:
                seen_keys.add(key)
                assembled.append(rec)

        for idx, seed in enumerate(seed_records):
            append_unique(seed)
            if idx < 6:
                immediate, deferred = self._neighbors_for_seed(seed, query_tokens)
                for child in immediate:
                    append_unique(child)
                deferred_additions.extend(deferred)

        deferred_additions.sort(
            key=lambda rec: float(rec.get("retrieval_rank_score") or rec.get("retrieval_score") or 0.0),
            reverse=True,
        )
        for item in deferred_additions:
            append_unique(item)

        return assembled[:max_total]

    def _neighbors_for_seed(
        self,
        seed: Dict[str, Any],
        query_tokens: Set[str],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        ref = normalized_legal_reference(seed)
        doc = str(ref.get("document") or seed.get("doc_name") or "")
        article = str(ref.get("article") or "")
        clause = str(ref.get("clause") or "")
        point = str(ref.get("point") or "")
        if not (doc and article and clause):
            return [], []

        seed_score = float(seed.get("retrieval_rank_score") or seed.get("retrieval_score") or 0.0)
        immediate = self._child_point_neighbors(seed, doc, article, clause, point, seed_score, query_tokens)
        deferred = self._deferred_neighbors(doc, article, clause, point, seed_score)
        return immediate, deferred

    def _child_point_neighbors(
        self,
        seed: Dict[str, Any],
        doc: str,
        article: str,
        clause: str,
        point: str,
        seed_score: float,
        query_tokens: Set[str],
    ) -> List[Dict[str, Any]]:
        # Keep matching child sub-points adjacent to stem clauses so top-K retains the concrete violation.
        if point or not self._is_clause_stem(source_text(seed)):
            return []
        children = self._matching_child_points(doc, article, clause, query_tokens, limit=2)
        return [
            _with_assembled_score(child, seed_score * (0.98 - 0.02 * idx), "assembled:child_point")
            for idx, child in enumerate(children)
        ]

    def _deferred_neighbors(
        self,
        doc: str,
        article: str,
        clause: str,
        point: str,
        seed_score: float,
    ) -> List[Dict[str, Any]]:
        deferred: List[Dict[str, Any]] = []
        # Parent clauses hold the fine bracket for point-level chunks; append after primary seeds.
        if point:
            for parent in self._parent_clauses(doc, article, clause):
                deferred.append(_with_assembled_score(parent, seed_score * 0.96, "assembled:parent_clause"))

        sanction_clauses = _SUPPLEMENTAL_SANCTION_CLAUSES.get(article)
        if sanction_clauses and "nghi dinh 168" in ascii_lower(doc) and clause not in sanction_clauses:
            sanctions = self._linked_supplemental_sanctions(doc, article, clause, point)
            for idx, sanction in enumerate(sanctions[:3]):
                deferred.append(
                    _with_assembled_score(
                        sanction,
                        seed_score * (0.95 - 0.015 * idx),
                        "assembled:supplemental_sanction",
                    )
                )
        return deferred

    def _parent_clauses(self, doc: str, article: str, clause: str) -> List[Dict[str, Any]]:
        if not hasattr(self.vector_store, "by_ref"):
            return []
        for rec in self.vector_store.by_ref(doc, article, clause=clause):
            ref = normalized_legal_reference(rec)
            if not ref.get("point") and str(ref.get("clause") or "") == clause:
                return [rec]
        return []

    @staticmethod
    def _is_clause_stem(text: str) -> bool:
        cleaned = (text or "").strip()
        if not cleaned:
            return False
        if cleaned.endswith(":"):
            return True
        norm = ascii_lower(cleaned)
        if any(marker in norm for marker in ("sau day:", "nhu sau:", "truong hop sau:")):
            return True
        return len(cleaned) < 220 and not re.search(r"\b[a-z]\)\s", norm)

    def _matching_child_points(
        self,
        doc: str,
        article: str,
        clause: str,
        query_tokens: Set[str],
        *,
        limit: int = 2,
    ) -> List[Dict[str, Any]]:
        if not hasattr(self.vector_store, "by_ref_prefix"):
            return []
        scored: List[Tuple[int, Dict[str, Any]]] = []
        for rec in self.vector_store.by_ref_prefix(doc, article, clause=clause):
            ref = normalized_legal_reference(rec)
            if not ref.get("point") or rec.get("rag_modality", "text") != "text":
                continue
            text_tokens = set(re.findall(r"[a-z0-9]+", ascii_lower(source_text(rec))))
            scored.append((len(query_tokens & text_tokens), rec))

        scored.sort(key=lambda item: item[0], reverse=True)
        positive = [rec for overlap, rec in scored[:limit] if overlap > 0]
        return positive or [rec for _, rec in scored[:1]]

    def _linked_supplemental_sanctions(
        self,
        doc: str,
        article: str,
        clause: str,
        point: str,
    ) -> List[Dict[str, Any]]:
        if not hasattr(self.vector_store, "by_ref_prefix"):
            return []
        sanction_clauses = _SUPPLEMENTAL_SANCTION_CLAUSES.get(article, set())
        point_norm = ascii_lower(point)
        point_clause_re, whole_clause_re = self._compile_sanction_matchers(clause, point_norm)

        exact_matches: List[Dict[str, Any]] = []
        clause_matches: List[Dict[str, Any]] = []
        for sanction_clause in sorted(sanction_clauses):
            for rec in self.vector_store.by_ref_prefix(doc, article, clause=sanction_clause):
                kind = self._classify_sanction_match(rec, clause, point_norm, point_clause_re, whole_clause_re)
                if kind == "exact":
                    exact_matches.append(rec)
                elif kind == "clause":
                    clause_matches.append(rec)
        return exact_matches or clause_matches

    @staticmethod
    def _compile_sanction_matchers(
        clause: str,
        point_norm: str,
    ) -> Tuple[Optional[re.Pattern[str]], re.Pattern[str]]:
        clause_esc = re.escape(clause)
        # Do not cross ';' or another 'khoan' token so multi-clause sanction lists do not false-match.
        point_clause_re = (
            re.compile(
                rf"\bdiem\s+(?:(?!khoan\b)[^;.\n])*\b{re.escape(point_norm)}\b(?:(?!khoan\b)[^;.\n])*\bkhoan\s+{clause_esc}\b",
                re.IGNORECASE,
            )
            if point_norm
            else None
        )
        whole_clause_re = re.compile(
            rf"(?<!diem\s[a-z]\s)khoan\s+{clause_esc}\b(?:\s+dieu\s+nay)?",
            re.IGNORECASE,
        )
        return point_clause_re, whole_clause_re

    @staticmethod
    def _classify_sanction_match(
        rec: Dict[str, Any],
        clause: str,
        point_norm: str,
        point_clause_re: Optional[re.Pattern[str]],
        whole_clause_re: re.Pattern[str],
    ) -> str:
        if rec.get("rag_modality", "text") != "text":
            return ""
        body = ascii_lower(source_text(rec))
        if not _SANCTION_BODY_RE.search(body):
            return ""
        if point_clause_re and point_clause_re.search(body):
            return "exact"
        if not point_norm and whole_clause_re.search(body):
            return "clause"
        clause_token = f"khoan {clause}"
        if point_norm and clause_token in body and "diem " not in body.split(clause_token, 1)[0][-25:]:
            return "clause"
        return ""
