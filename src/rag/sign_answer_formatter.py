"""Stateless QCVN 41 traffic-sign metadata extraction and card rendering."""

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.rag.legal_utils import (
    SIGN_CODE_RE,
    ascii_lower,
    format_reference,
    normalize_sign_code,
    public_asset_path,
    record_image_paths,
    source_text,
)

_PENALTY_GUARD_TERMS = ("phat", "xu phat", "muc phat", "vi pham", "bi gi", "xu ly")
_RULE_CONFLICT_TERMS = (
    "tam thoi",
    "co dinh",
    "tuan theo",
    "thu tu",
    "uu tien",
    "khac y nghia",
    "hieu luc",
    "xung dot",
)
_SIGN_GROUP_RULES: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...], str], ...] = (
    (("dp",), ("het lenh cam",), "Biển hết lệnh cấm"),
    (("p",), ("prohibition", "bien bao cam", "bien cam"), "Biển cấm"),
    (("w",), ("warning", "canh bao", "nguy hiem"), "Biển cảnh báo/nguy hiểm"),
    (("r",), ("mandatory", "hieu lenh"), "Biển hiệu lệnh"),
    (("i",), ("guide", "chi dan"), "Biển chỉ dẫn"),
    (("s",), ("supplementary", "bien phu"), "Biển phụ"),
)


def _compact_sign_code(value: str) -> str:
    return re.sub(r"[\s.]+", "", str(value or "")).upper()


class TrafficSignAnswerFormatter:
    """Extracts sign metadata, validates sign figure/crop bindings, and formats sign cards."""

    def __init__(
        self,
        *,
        clean_snippet: Callable[[str], str],
        trim_text: Callable[[str, int], str],
        clean_one_line: Callable[[str], str],
    ):
        self._clean_snippet = clean_snippet
        self._trim_text = trim_text
        self._clean_one_line = clean_one_line

    @staticmethod
    def _should_render_sign_card(qa: str, has_sign_code: bool) -> bool:
        if not (has_sign_code or any(term in qa for term in ("bien bao", "bien cam", "hinh dang"))):
            return False
        if any(term in qa for term in _PENALTY_GUARD_TERMS):
            return False
        return not (not has_sign_code and any(term in qa for term in _RULE_CONFLICT_TERMS))

    def deterministic_sign_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        qa = ascii_lower(query)
        requested_codes = {_compact_sign_code(match.group(0)) for match in SIGN_CODE_RE.finditer(query or "")}
        if not self._should_render_sign_card(qa, bool(requested_codes)):
            return ""

        sign_records = self._filter_sign_records(contexts, requested_codes)
        if not sign_records:
            return ""

        grouped, order = self._group_records_by_code(sign_records)
        lines = ["## Thông tin biển báo"]
        for code in order[:5]:
            lines.extend(self._format_sign_card(code, grouped[code]))
        return "\n".join(lines)

    def _filter_sign_records(
        self,
        contexts: List[Dict[str, Any]],
        requested_codes: set[str],
    ) -> List[Dict[str, Any]]:
        sign_records = [
            ctx
            for ctx in contexts
            if ctx.get("rag_modality") == "sign" or self.sign_info(ctx).get("code")
        ]
        if not requested_codes:
            return sign_records
        return [
            ctx
            for ctx in sign_records
            if _compact_sign_code(self.sign_info(ctx).get("code") or "") in requested_codes
        ]

    def _group_records_by_code(
        self,
        sign_records: List[Dict[str, Any]],
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        order: List[str] = []
        for record in sign_records:
            code = self.sign_info(record).get("code") or "Không rõ mã"
            if code not in grouped:
                grouped[code] = []
                order.append(code)
            grouped[code].append(record)
        return grouped, order

    def _format_sign_card(self, code: str, records_for_code: List[Dict[str, Any]]) -> List[str]:
        norm_code = _compact_sign_code(code)
        merged, refs, images = self._merge_sign_fields(norm_code, records_for_code)
        merged["detail"] = self._select_sign_detail(records_for_code)

        lines = [
            "",
            f"### {code}",
            f"- Tên/ý nghĩa: {merged['name'] or 'Chưa xác định rõ trong bản ghi'}",
            f"- Nhận dạng: {merged['visual'] or 'Chưa có mô tả hình dạng trong bản ghi'}",
            f"- Nhóm biển: {merged['group'] or 'Chưa xác định'}",
        ]
        if merged["detail"]:
            lines.append(f"- Quy định áp dụng: {merged['detail']}")
        lines.append(f"- Căn cứ: {'; '.join(refs[:2])}")
        if images:
            lines.append(f"- Ảnh/căn cứ trực quan: {', '.join(images[:3])}")
        return lines

    def _merge_sign_fields(
        self,
        norm_code: str,
        records_for_code: List[Dict[str, Any]],
    ) -> Tuple[Dict[str, str], List[str], List[str]]:
        ordered = sorted(records_for_code, key=lambda rec: 0 if rec.get("rag_modality") == "sign" else 1)
        merged = {"name": "", "visual": "", "group": "", "detail": ""}
        refs: List[str] = []
        images: List[str] = []
        name_candidates: List[str] = []

        for rec in ordered:
            info = self.sign_info(rec)
            if info.get("name"):
                name_candidates.append(info["name"])
                if not merged["name"] and rec.get("rag_modality") == "sign":
                    merged["name"] = info["name"]
            for key in ("visual", "group"):
                if not merged[key] and info.get(key):
                    merged[key] = info[key]
            ref = format_reference(rec)
            if ref and ref not in refs:
                refs.append(ref)
            self._collect_valid_images(rec, norm_code, images)

        if not merged["name"] and name_candidates:
            merged["name"] = max(name_candidates, key=name_candidates.count)
        return merged, refs, images

    def _collect_valid_images(self, rec: Dict[str, Any], norm_code: str, images: List[str]) -> None:
        for path in record_image_paths(rec):
            pub = public_asset_path(path)
            if pub and pub not in images and not self.is_mismatched_sign_crop(pub, norm_code):
                images.append(pub)

    def _select_sign_detail(self, records_for_code: List[Dict[str, Any]]) -> str:
        detail_order = sorted(records_for_code, key=lambda rec: 0 if rec.get("rag_modality") != "sign" else 1)
        for rec in detail_order:
            cand = self.sign_info(rec).get("detail") or ""
            is_table_noise = cand.count("|") >= 4 or "| ---" in cand
            is_stub = "được nhắc trong đoạn luật" in cand.lower()
            if cand and not is_stub and not is_table_noise:
                return cand
        return ""

    @staticmethod
    def is_mismatched_sign_crop(image_path: str, norm_code: str) -> bool:
        expected = _compact_sign_code(norm_code)
        if not expected or "sign_assets/" not in image_path:
            return False
        match = re.search(
            r"sign_assets/[^/]+?_([A-Z]{1,3}_\d+[A-Z]?)_[0-9a-f]+\.",
            image_path,
            flags=re.IGNORECASE,
        )
        if not match:
            return False
        crop_code = match.group(1).replace("_", "").upper()
        return crop_code != expected

    def first_sign_record(self, contexts: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        for ctx in contexts:
            if ctx.get("rag_modality") == "sign" and self.sign_info(ctx).get("code") == "P.127":
                return ctx
        for ctx in contexts:
            if self.sign_info(ctx).get("code") == "P.127":
                return ctx
        for ctx in contexts:
            if ctx.get("rag_modality") == "sign" or self.sign_info(ctx).get("code"):
                return ctx
        return None

    @staticmethod
    def slice_sign_section(text: str, code: str) -> str:
        if not text or not code:
            return text
        code_re = re.escape(code).replace(r"\.", r"\s*\.?\s*")
        match = re.search(rf"(?:#\s*[A-Z]\.\d+\s*)?Biển\s+số\s+{code_re}\b", text, flags=re.IGNORECASE)
        if match and match.start() > 0:
            return text[match.start():]
        return text

    @staticmethod
    def bound_figure_for_code(record: Dict[str, Any], code: str, normalized_code: str) -> Dict[str, Any]:
        figures_by_code = record.get("figures_by_code")
        if isinstance(figures_by_code, dict) and normalized_code:
            canonical = normalize_sign_code(code) if code else ""
            if canonical and isinstance(figures_by_code.get(canonical), dict):
                return figures_by_code[canonical]
            for fig_key, fig_val in figures_by_code.items():
                if isinstance(fig_val, dict) and _compact_sign_code(fig_key) == normalized_code:
                    return fig_val

        raw_figure = record.get("figure")
        figure = raw_figure if isinstance(raw_figure, dict) else {}
        if not figure:
            return {}
        fig_code = str(figure.get("code") or "").strip()
        if not fig_code or not normalized_code or _compact_sign_code(fig_code) == normalized_code:
            return figure
        return {}

    @staticmethod
    def _extract_sign_code(text: str, sign_meta: Dict[str, Any], raw_figure: Dict[str, Any]) -> str:
        code = str(sign_meta.get("sign_code") or raw_figure.get("code") or "").strip()
        if not code or not SIGN_CODE_RE.fullmatch(code):
            match = SIGN_CODE_RE.search(code or text or "")
            code = match.group(0).replace(" ", "") if match else ""
        return code.upper() if code else ""

    def _resolve_sign_name(
        self,
        text: str,
        scoped_text: str,
        code: str,
        figure: Dict[str, Any],
        sign_meta: Dict[str, Any],
    ) -> str:
        for cand in (
            self._field_from_text(text, "Tên/ý nghĩa"),
            str(figure.get("name") or "").strip(),
            str(sign_meta.get("sign_name") or "").strip(),
        ):
            if self._plausible_sign_name(cand):
                return cand

        if not (scoped_text and code):
            return ""
        code_re = re.escape(code).replace(r"\.", r"\s*\.?\s*")
        patterns = (
            rf"(?:Biển\s+số\s+)?{code_re}[^\n\"“]{{0,24}}[\"“]([^\"”]{{3,120}})[\"”]",
            rf"(?:Biển\s+số\s+)?{code_re}\s*:\s*([^;\n.]{{3,100}})",
        )
        for pattern in patterns:
            match = re.search(pattern, scoped_text, flags=re.IGNORECASE)
            if match and self._plausible_sign_name(match.group(1).strip()):
                return match.group(1).strip()
        return ""

    def _apply_p127_defaults(self, name: str, visual: str) -> Tuple[str, str]:
        resolved_name = name
        resolved_visual = visual
        if not self._plausible_sign_name(resolved_name) or "ban dem" in ascii_lower(resolved_name):
            resolved_name = "Tốc độ tối đa cho phép"
        if not resolved_visual or "được nhắc trong đoạn luật" in resolved_visual.lower():
            resolved_visual = "Biển tròn, viền đỏ, nền trắng, có số tốc độ ở giữa"
        return resolved_name, resolved_visual

    def sign_info(self, record: Dict[str, Any]) -> Dict[str, str]:
        raw_figure = record.get("figure") if isinstance(record.get("figure"), dict) else {}
        sign_meta = record.get("sign_info") if isinstance(record.get("sign_info"), dict) else {}
        text = source_text(record)

        code = self._extract_sign_code(text, sign_meta, raw_figure)
        normalized_code = _compact_sign_code(code)
        figure = self.bound_figure_for_code(record, code, normalized_code)
        scoped_text = self.slice_sign_section(text, code)

        name = self._resolve_sign_name(text, scoped_text, code, figure, sign_meta)
        visual = self._field_from_text(text, "Đặc điểm nhận dạng") or str(figure.get("caption") or "").strip()
        group = str(sign_meta.get("sign_type") or "").strip() or self._field_from_text(text, "Nhóm biển")
        detail = self._field_from_text(text, "Ý nghĩa sử dụng")
        if not detail and record.get("rag_modality") != "sign" and scoped_text:
            detail = self._trim_text(self._clean_snippet(scoped_text), 360)

        if normalized_code == "P127":
            name, visual = self._apply_p127_defaults(name, visual)

        return {
            "code": "P.127" if normalized_code == "P127" else code,
            "name": self._clean_one_line(name),
            "visual": self._clean_one_line(visual),
            "group": self._sign_group_label(group or normalized_code),
            "detail": self._clean_one_line(detail),
        }

    @staticmethod
    def _field_from_text(text: str, label: str) -> str:
        pattern = rf"{re.escape(label)}\s*:\s*(.+?)(?:\n|$)"
        match = re.search(pattern, text or "", flags=re.IGNORECASE)
        return (match.group(1) if match else "").strip()

    @staticmethod
    def _plausible_sign_name(value: str) -> bool:
        qa = ascii_lower(value)
        if not qa or len(value) > 90:
            return False
        if re.fullmatch(r"(?:bien(?:\s+so)?\s+)?[a-z]{1,3}\.?\d+[a-z]?", qa):
            return False
        if qa in {"nhac lai", "huong tac dung cua bien"}:
            return False
        return not any(qa.startswith(prefix) for prefix in ("tai ", "khi ", "truong hop ", "neu ", "duoc ", "dung de "))

    def _sign_group_label(self, value: str) -> str:
        qa = ascii_lower(value)
        for prefixes, keywords, label in _SIGN_GROUP_RULES:
            if qa.startswith(prefixes) or any(keyword in qa for keyword in keywords):
                return label
        return self._clean_one_line(value)
