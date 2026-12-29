"""Slot-aware multi-offense fine extraction and cumulative range calculation."""

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.rag.legal_utils import (
    ascii_lower,
    infer_entity_scope,
    normalized_legal_reference,
    penalty_summary,
    source_text,
)
from src.rag.query_classifiers import mentioned_vehicles

_VEHICLE_ENTITY_SCOPES = frozenset({"car", "motorbike", "specialized", "bicycle", "pedestrian"})
_MULTI_OFFENSE_MARKERS = (" va ", " vua ", " dong thoi ", " cung luc ", " kem ", " tong ")
_FINE_RANGE_RE = re.compile(
    r"phạt\s+tiền\s+từ\s+([\d.,]+)\s*(triệu\s*đồng|đồng)?\s+đến\s+([\d.,]+)\s*(triệu\s*đồng|đồng)",
    flags=re.IGNORECASE,
)

OffenseEntry = Tuple[Tuple[str, str, str], int, int, str]


def parse_vnd_amount(raw_number: str, unit: str = "") -> Optional[int]:
    token = (raw_number or "").strip()
    if not token:
        return None
    is_million = "trieu" in ascii_lower(unit)
    if is_million:
        # In "triệu đồng", single '.' or ',' with 1-2 fractional digits is a decimal (e.g., 1.5 -> 1,500,000).
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", token) and token.count(".") + token.count(",") > 1:
            normalized = re.sub(r"[.,]", "", token)
        else:
            normalized = token.replace(",", ".")
        try:
            return int(round(float(normalized) * 1_000_000))
        except ValueError:
            return None

    # Direct VND amounts use 3-digit grouping ("800.000", "1.500.000" or "1,500,000").
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
        return int(token.replace(".", ""))
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):
        return int(token.replace(",", ""))
    try:
        return int(round(float(token.replace(",", "."))))
    except ValueError:
        return None


def _fine_range_from_record(
    rec: Dict[str, Any],
    clean_snippet: Callable[[str], str],
) -> Optional[Tuple[int, int]]:
    summary = penalty_summary(rec)
    low = summary.get("fine_min_vnd")
    high = summary.get("fine_max_vnd")
    if low and high and int(low) > 0 and int(high) >= int(low):
        return (int(low), int(high))

    for raw_text in (summary.get("raw_penalty_text") or "", clean_snippet(source_text(rec))):
        normalized = str(raw_text or "").replace("|", " ")
        match = _FINE_RANGE_RE.search(normalized)
        if not match:
            continue
        low_val = parse_vnd_amount(match.group(1), match.group(2) or match.group(4))
        high_val = parse_vnd_amount(match.group(3), match.group(4))
        if low_val and high_val and high_val >= low_val:
            return (low_val, high_val)
    return None


def extract_fine_range_vnd(
    ctx: Dict[str, Any],
    parent_map: Dict[Tuple[str, str, str], Dict[str, Any]],
    *,
    clean_snippet: Callable[[str], str],
) -> Optional[Tuple[int, int]]:
    candidates = [ctx]
    ref = normalized_legal_reference(ctx)
    doc = ascii_lower(ref.get("document") or ctx.get("doc_name") or "")
    article = str(ref.get("article") or "").strip()
    clause = str(ref.get("clause") or "").strip()
    if ref.get("point") and (doc, article, clause) in parent_map:
        candidates.append(parent_map[(doc, article, clause)])

    for rec in candidates:
        fine_range = _fine_range_from_record(rec, clean_snippet)
        if fine_range is not None:
            return fine_range
    return None


def _read_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_penalty_slots(
    contexts: List[Dict[str, Any]],
    sequential_results: Optional[List[Any]],
) -> Tuple[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
    all_for_parents = list(contexts)
    penalty_slots: List[List[Dict[str, Any]]] = []
    for res in sequential_results or []:
        status = _read_field(res, "status", "")
        recs = _read_field(res, "records")
        if status != "hit" or not recs:
            continue
        all_for_parents.extend(recs)
        slot = _read_field(res, "slot")
        if _read_field(slot, "facet", "") == "penalty":
            penalty_slots.append(list(recs))
    return all_for_parents, penalty_slots


def _select_best_scope_offenses(by_scope: Dict[str, List[OffenseEntry]]) -> List[OffenseEntry]:
    best_items: List[OffenseEntry] = []
    for items in by_scope.values():
        non_tiered: List[OffenseEntry] = []
        seen_graded: set[str] = set()
        for item in items:
            txt = item[3]
            graded_group = "alcohol" if "nong do con" in txt else ("speed" if "qua toc do" in txt else "")
            if graded_group:
                if graded_group in seen_graded:
                    continue
                seen_graded.add(graded_group)
            non_tiered.append(item)
        if len(non_tiered) >= 2 and len(non_tiered) > len(best_items):
            best_items = non_tiered
    return best_items


def _collect_offense_entry(
    ctx: Dict[str, Any],
    *,
    explicit_vehicles: set[str],
    parent_map: Dict[Tuple[str, str, str], Dict[str, Any]],
    clean_snippet: Callable[[str], str],
    seen_offenses: set[Tuple[str, str, str]],
    by_scope: Dict[str, List[OffenseEntry]],
) -> bool:
    ref = normalized_legal_reference(ctx)
    doc = ascii_lower(ref.get("document") or ctx.get("doc_name") or "")
    article = str(ref.get("article") or "").strip()
    clause = str(ref.get("clause") or "").strip()
    point = str(ref.get("point") or "").strip().lower()
    if "nghi dinh 168" not in doc or not (article and clause and point):
        return False
    scope = infer_entity_scope(ctx, article=article)
    if scope not in _VEHICLE_ENTITY_SCOPES or (len(explicit_vehicles) == 1 and scope not in explicit_vehicles):
        return False
    offense_key = (article, clause, point)
    if offense_key in seen_offenses:
        return False
    fine_range = extract_fine_range_vnd(ctx, parent_map, clean_snippet=clean_snippet)
    if not fine_range:
        return False
    seen_offenses.add(offense_key)
    by_scope.setdefault(scope, []).append((offense_key, fine_range[0], fine_range[1], ascii_lower(source_text(ctx))))
    return True


def summarize_multi_offense_fines(
    query: str,
    contexts: List[Dict[str, Any]],
    *,
    sequential_results: Optional[List[Any]] = None,
    context_limit: int = 18,
    parent_clause_map: Callable[[List[Dict[str, Any]]], Dict[Tuple[str, str, str], Dict[str, Any]]],
    clean_snippet: Callable[[str], str],
    format_vnd: Callable[[Any], str],
) -> str:
    qa = ascii_lower(query)
    if not any(marker in qa for marker in _MULTI_OFFENSE_MARKERS):
        return ""

    all_for_parents, penalty_slot_records = _extract_penalty_slots(contexts, sequential_results)
    parent_map = parent_clause_map(all_for_parents)
    explicit_vehicles = set(mentioned_vehicles(query))
    by_scope: Dict[str, List[OffenseEntry]] = {}
    seen_offenses: set[Tuple[str, str, str]] = set()

    if len(penalty_slot_records) >= 2:
        for slot_recs in penalty_slot_records:
            for rec in slot_recs:
                if _collect_offense_entry(
                    rec,
                    explicit_vehicles=explicit_vehicles,
                    parent_map=parent_map,
                    clean_snippet=clean_snippet,
                    seen_offenses=seen_offenses,
                    by_scope=by_scope,
                ):
                    break
    else:
        for ctx in contexts[:context_limit]:
            _collect_offense_entry(
                ctx,
                explicit_vehicles=explicit_vehicles,
                parent_map=parent_map,
                clean_snippet=clean_snippet,
                seen_offenses=seen_offenses,
                by_scope=by_scope,
            )

    best_items = _select_best_scope_offenses(by_scope)
    if len(best_items) < 2:
        return ""

    total_low = sum(item[1] for item in best_items)
    total_high = sum(item[2] for item in best_items)
    return (
        f"**Tạm tính tổng mức phạt tiền** (cộng dồn {len(best_items)} hành vi độc lập đã truy xuất): "
        f"**{format_vnd(total_low)} - {format_vnd(total_high)}** "
        "(hình thức trừ điểm/tước GPLX áp dụng theo nguyên tắc xử lý hành vi có mức nặng nhất nếu trùng loại chế tài)."
    )
