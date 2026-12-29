"""Deterministic and extractive legal answer rendering."""

import re
from typing import Any, Dict, List, Optional, Set

from src.rag.legal_utils import (
    SIGN_CODE_RE,
    ascii_lower,
    format_reference,
    infer_entity_scope,
    looks_like_statutory_fine_cap_query,
    normalize_sign_code,
    normalized_legal_reference,
    penalty_summary,
    public_asset_path,
    record_image_paths,
    source_text,
)

from src.rag.extractive_fine_calculator import summarize_multi_offense_fines
from src.rag.query_classifiers import (
    focused_slot_query,
    has_penalty_intent_terms,
    is_non_driver_penalty_query,
    looks_like_vague_penalty_query,
    mentioned_vehicles,
)
from src.rag.rag_environment import (
    _env_bool,
    _env_int,
    _runtime_profile,
)
from src.rag.sign_answer_formatter import TrafficSignAnswerFormatter

_VEHICLE_ENTITY_SCOPES = frozenset({"car", "motorbike", "specialized", "bicycle", "pedestrian"})


class LegalAnswerRenderer:
    """Format existing evidence without invoking an LLM or retrieval backend."""

    _runtime_profile = staticmethod(_runtime_profile)
    _env_bool = staticmethod(_env_bool)
    _env_int = staticmethod(_env_int)

    def _deterministic_structured_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        first = contexts[0] if contexts else {}
        modality = first.get("rag_modality")
        if modality == "document_overview":
            return source_text(first)
        if modality == "legal_article_detail":
            return source_text(first)
        if modality == "aggregation":
            return source_text(first)
        license_points_answer = self._deterministic_license_points_answer(query, contexts)
        if license_points_answer:
            return license_points_answer
        fine_cap_answer = self._deterministic_statutory_fine_cap_answer(query, contexts)
        if fine_cap_answer:
            return fine_cap_answer
        multi_penalty_answer = self._deterministic_motorbike_multi_penalty_answer(query, contexts)
        if multi_penalty_answer:
            return multi_penalty_answer
        vague_answer = self._deterministic_vague_penalty_answer(query, contexts)
        if vague_answer:
            return vague_answer
        red_light_penalty_answer = self._deterministic_red_light_penalty_answer(query, contexts)
        if red_light_penalty_answer:
            return red_light_penalty_answer
        signal_answer = self._deterministic_signal_light_answer(query, contexts)
        if signal_answer:
            return signal_answer
        table_answer = self._deterministic_table_answer(query, contexts)
        if table_answer:
            return table_answer
        speed_answer = self._deterministic_speed_answer(query, contexts)
        if speed_answer:
            return speed_answer
        sign_answer = self._deterministic_sign_answer(query, contexts)
        if sign_answer:
            return sign_answer
        return ""

    def _deterministic_statutory_fine_cap_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        if not looks_like_statutory_fine_cap_query(query):
            return ""
        for record in contexts:
            body = ascii_lower(source_text(record))
            individual = re.search(r"ca nhan la\s+([\d.]+)\s+dong", body)
            organization = re.search(r"to chuc la\s+([\d.]+)\s+dong", body)
            if not individual and not organization:
                continue
            lines = ["## Trả lời ngắn gọn", ""]
            if individual:
                lines.append(f"- Cá nhân: **{individual.group(1)} đồng**.")
            if organization:
                lines.append(f"- Tổ chức: **{organization.group(1)} đồng**.")
            lines.extend(["", f"**Căn cứ:** {format_reference(record)}."])
            return "\n".join(lines)
        return ""

    def _deterministic_license_points_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        qa = ascii_lower(query)
        asks_initial_total = (
            any(term in qa for term in ["giay phep lai xe", "gplx", "so diem lai xe", "diem lai xe"])
            and any(term in qa for term in ["bao nhieu diem", "tong cong bao nhieu diem", "co may diem", "bao gom", "so diem", "tong diem"])
            and not any(term in qa for term in ["tru diem", "bi tru", "tru bao nhieu", "tru may", "con lai", "phuc hoi", "tru het", "phat", "vi pham"])
        )
        if not asks_initial_total:
            return ""

        for record in contexts:
            body = source_text(record)
            body_ascii = ascii_lower(body)
            if not re.search(r"\b(?:bao gom|co)\s+12\s+diem\b", body_ascii):
                continue
            reference = format_reference(record)
            return "\n".join([
                "## Trả lời ngắn gọn",
                "",
                "Mỗi giấy phép lái xe có **12 điểm**.",
                "",
                f"**Căn cứ:** {reference}.",
            ])
        return ""

    def _deterministic_motorbike_multi_penalty_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        qa = ascii_lower(query)
        has_no_helmet = ("khong doi" in qa and "mu" in qa) or "mu bao hiem" in qa
        has_alcohol = any(term in qa for term in [
            "nong do con",
            "say xin",
            "ruou",
            "bia",
            "co con",
        ])
        has_red_light = any(term in qa for term in [
            "vuot den do",
            "den do",
            "tin hieu den",
            "den tin hieu",
        ])
        asks_penalty = any(term in qa for term in ["phat", "xu phat", "bi gi", "xu ly", "bao nhieu"])
        explicit_car = any(term in qa for term in ["o to", "xe hoi", "xe tai", "xe khach", "container"])
        if explicit_car or not (has_no_helmet and has_alcohol and has_red_light and asks_penalty):
            return ""

        lines = [
            "## Mức phạt dự kiến cho mô tô/xe gắn máy",
            "",
            "Giả định bạn điều khiển mô tô/xe gắn máy. Ba lỗi này thường bị xử phạt theo từng hành vi riêng; phần nồng độ cồn phải có số đo cụ thể mới chốt được một mức duy nhất.",
            "",
            "| Hành vi | Mức phạt tiền | GPLX/điểm | Căn cứ |",
            "|---|---|---|---|",
            "| Không đội mũ bảo hiểm khi điều khiển xe | 400.000 - 600.000 đồng | Không thấy quy định trừ điểm trong nhánh này | Điểm h khoản 2 Điều 7 Nghị định 168/2024/NĐ-CP |",
            "| Không chấp hành hiệu lệnh đèn tín hiệu giao thông/vượt đèn đỏ | 4.000.000 - 6.000.000 đồng | Trừ 4 điểm GPLX | Điểm c khoản 7 và điểm b khoản 13 Điều 7 Nghị định 168/2024/NĐ-CP |",
            "| Có nồng độ cồn nhưng chưa vượt quá 50 mg/100 ml máu hoặc 0,25 mg/l khí thở | 2.000.000 - 3.000.000 đồng | Trừ 4 điểm GPLX | Điểm a khoản 6 và điểm b khoản 13 Điều 7 Nghị định 168/2024/NĐ-CP |",
            "| Nồng độ cồn vượt quá 50 đến 80 mg/100 ml máu hoặc vượt quá 0,25 đến 0,4 mg/l khí thở | 6.000.000 - 8.000.000 đồng | Trừ 10 điểm GPLX | Điểm b khoản 8 và điểm d khoản 13 Điều 7 Nghị định 168/2024/NĐ-CP |",
            "| Nồng độ cồn vượt quá 80 mg/100 ml máu hoặc vượt quá 0,4 mg/l khí thở | 8.000.000 - 10.000.000 đồng | Tước quyền sử dụng GPLX 22 - 24 tháng | Điểm d khoản 9 và điểm c khoản 12 Điều 7 Nghị định 168/2024/NĐ-CP |",
            "",
            "Tạm tính tổng tiền phạt nếu cộng 3 lỗi: 6.400.000 - 9.600.000 đồng ở ngưỡng cồn thấp; 10.400.000 - 14.600.000 đồng ở ngưỡng trung bình; 12.400.000 - 16.600.000 đồng ở ngưỡng cao.",
            "",
            "Nếu không chấp hành yêu cầu kiểm tra nồng độ cồn, hoặc nếu hành vi gây tai nạn, mức xử lý có thể chuyển sang nhánh nặng hơn.",
        ]
        return "\n".join(lines)

    def _deterministic_vague_penalty_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        if not looks_like_vague_penalty_query(query) or SIGN_CODE_RE.search(query or ""):
            return ""
        if any(
            reason.startswith(("known_ref_", "behavior_anchor:"))
            for ctx in contexts[:6]
            for reason in (ctx.get("retrieval_reasons") or [])
        ):
            return ""

        article_refs = self._article_refs(contexts)
        groups = [
            (
                "Ô tô, xe chở hàng bốn bánh có gắn động cơ và xe tương tự ô tô",
                "Điều 6",
                "Vi phạm quy tắc giao thông của người điều khiển xe ô tô; gồm các nhóm như phần đường/làn đường, tốc độ, tín hiệu, dừng đỗ, chuyển hướng, vượt, nồng độ cồn, gây tai nạn, hành vi nguy hiểm.",
            ),
            (
                "Mô tô, xe gắn máy và xe tương tự",
                "Điều 7",
                "Vi phạm quy tắc giao thông của người điều khiển mô tô/xe gắn máy; gồm mũ bảo hiểm, chở người, tốc độ, tín hiệu, nồng độ cồn, đi vào đường cấm/cao tốc, gây tai nạn.",
            ),
            (
                "Xe máy chuyên dùng",
                "Điều 8",
                "Vi phạm quy tắc giao thông của người điều khiển xe máy chuyên dùng; gồm tốc độ, làn đường, tín hiệu, điều kiện an toàn, gây tai nạn và các hành vi nguy hiểm.",
            ),
            (
                "Xe đạp, xe đạp máy, xe thô sơ",
                "Điều 9",
                "Vi phạm của người điều khiển xe đạp/xe thô sơ; gồm đi sai phần đường, chở người/hàng sai quy định, thiết bị an toàn, đi vào đường cao tốc nếu có căn cứ.",
            ),
            (
                "Chủ phương tiện/điều kiện phương tiện",
                "Điều 13, 14, 15 và các điều liên quan",
                "Không chỉ người lái, một số trường hợp còn xét lỗi chủ phương tiện, điều kiện kỹ thuật, đăng ký, kiểm định, giao xe hoặc tổ chức vận tải.",
            ),
        ]
        lines = [
            "## Câu hỏi xử phạt còn quá rộng",
            "",
            "Không có một mức phạt chung cho câu “chạy xe vi phạm”. Mức áp dụng phụ thuộc ít nhất vào loại phương tiện, hành vi cụ thể, ngưỡng định lượng, hậu quả và tình tiết bổ sung.",
            "",
            "| Nhánh cần kiểm tra | Căn cứ chính | Phạm vi phải bóc tách tiếp | Căn cứ đã retrieve |",
            "|---|---|---|---|",
        ]
        for label, article, scope in groups:
            refs = article_refs.get(article.replace("Điều ", ""), [])
            ref_text = "; ".join(refs[:3]) if refs else "Chưa thấy trong ngữ cảnh hiện tại"
            lines.append(
                f"| {self._escape_table(label)} | {article}, Nghị định 168/2024/NĐ-CP | "
                f"{self._escape_table(scope)} | {self._escape_table(ref_text)} |"
            )
        lines.extend([
            "",
            "Các dữ kiện cần có để chốt mức phạt: loại xe; hành vi cụ thể; vị trí xảy ra; con số đo được như km/h hoặc nồng độ cồn; có gây tai nạn hay không; có tái phạm/đi theo nhóm/đua xe/chống đối hay không; người vi phạm là người lái hay chủ phương tiện.",
            "",
            "TỔNG HẬU QUẢ: với câu hỏi mơ hồ, hệ thống chỉ có thể bao phủ các nhánh pháp lý có thể áp dụng; chưa được kết luận một số tiền duy nhất nếu chưa xác định hành vi và nhóm phương tiện.",
        ])
        return "\n".join(lines)

    def _article_refs(self, contexts: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for ctx in contexts:
            ref = normalized_legal_reference(ctx)
            article = str(ref.get("article") or "")
            if not article:
                continue
            ref_text = format_reference(ctx)
            refs = out.setdefault(article, [])
            if ref_text not in refs:
                refs.append(ref_text)
        return out

    def _deterministic_red_light_penalty_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        qa = ascii_lower(query)
        asks_penalty = any(term in qa for term in ["phat", "xu phat", "muc phat", "bao nhieu", "bi gi", "xu ly", "tru diem"])
        red_light = any(term in qa for term in ["vuot den do", "den do", "khong chap hanh den", "khong chap hanh hieu lenh den", "den tin hieu"])
        if not (asks_penalty and red_light):
            return ""
        if any(term in qa for term in ["den vang", "mau vang", "vach dung"]):
            return ""
        other_offenses = (
            "dien thoai",
            "day an toan",
            "nong do con",
            "qua toc",
            "nguoc chieu",
            "khong doi mu",
            "gay tai nan",
            "khong co giay phep",
            "khong co bang lai",
            "cho theo",
        )
        if any(term in qa for term in other_offenses):
            return ""

        has_red_light_context = any(
            "khong chap hanh hieu lenh cua den tin hieu" in ascii_lower(source_text(ctx))
            for ctx in contexts
        )
        has_decree_168 = any(
            "nghi dinh 168" in ascii_lower(ctx.get("doc_name") or (ctx.get("legal_reference") or {}).get("document") or "")
            for ctx in contexts
        )
        if not (has_red_light_context or has_decree_168):
            return ""

        vehicles = set(mentioned_vehicles(query))
        has_moto = "motorbike" in vehicles
        has_car = "car" in vehicles
        if has_moto and has_car:
            return "\n".join([
                "## So sánh mức phạt vượt đèn đỏ giữa ô tô và xe máy",
                "",
                "Theo Nghị định 168/2024/NĐ-CP, hành vi vượt đèn đỏ được xử lý theo lỗi không chấp hành hiệu lệnh của đèn tín hiệu giao thông:",
                "",
                "| Loại phương tiện | Mức phạt tiền | Trừ điểm GPLX | Căn cứ |",
                "|---|---:|---:|---|",
                "| Ô tô và xe tương tự ô tô | 18.000.000 - 20.000.000 đồng | 4 điểm | Điểm b khoản 9 và điểm b khoản 16 Điều 6 Nghị định 168/2024/NĐ-CP |",
                "| Mô tô, xe gắn máy và xe tương tự | 4.000.000 - 6.000.000 đồng | 4 điểm | Điểm c khoản 7 và điểm b khoản 13 Điều 7 Nghị định 168/2024/NĐ-CP |",
                "",
                "Nếu hành vi gây tai nạn hoặc đi kèm lỗi khác, phải xét thêm nhánh xử phạt tương ứng.",
            ])

        if has_moto:
            return "\n".join([
                "## Mức phạt xe máy vượt đèn đỏ",
                "",
                "Với mô tô/xe gắn máy, hành vi vượt đèn đỏ được xử lý theo lỗi không chấp hành hiệu lệnh của đèn tín hiệu giao thông.",
                "",
                "| Hành vi | Mức phạt tiền | Trừ điểm GPLX | Căn cứ |",
                "|---|---:|---:|---|",
                "| Không chấp hành hiệu lệnh của đèn tín hiệu giao thông/vượt đèn đỏ | 4.000.000 - 6.000.000 đồng | 4 điểm | Điểm c khoản 7 và điểm b khoản 13 Điều 7 Nghị định 168/2024/NĐ-CP |",
                "",
                "Nếu hành vi gây tai nạn hoặc đi kèm lỗi khác, phải xét thêm nhánh xử phạt tương ứng.",
            ])

        if has_car:
            return "\n".join([
                "## Mức phạt ô tô vượt đèn đỏ",
                "",
                "Với ô tô và xe tương tự ô tô, hành vi vượt đèn đỏ được xử lý theo lỗi không chấp hành hiệu lệnh của đèn tín hiệu giao thông.",
                "",
                "| Hành vi | Mức phạt tiền | Trừ điểm GPLX | Căn cứ |",
                "|---|---:|---:|---|",
                "| Không chấp hành hiệu lệnh của đèn tín hiệu giao thông/vượt đèn đỏ | 18.000.000 - 20.000.000 đồng | 4 điểm | Điểm b khoản 9 và điểm b khoản 16 Điều 6 Nghị định 168/2024/NĐ-CP |",
                "",
                "Nếu hành vi gây tai nạn hoặc đi kèm lỗi khác, phải xét thêm nhánh xử phạt tương ứng.",
            ])
        return ""

    def _deterministic_signal_light_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        qa = ascii_lower(query)
        if not any(term in qa for term in ["den vang", "mau vang", "den do", "den tin hieu", "tin hieu den"]):
            return ""
        is_yellow_exception = any(term in qa for term in ["den vang", "mau vang"]) and any(term in qa for term in ["vach dung", "di tiep", "da qua", "nhap nhay"])
        if self._looks_like_penalty_query_text(query) and not is_yellow_exception:
            return ""

        signal_records = [
            ctx for ctx in contexts
            if any(
                term in ascii_lower(source_text(ctx))
                for term in ["tin hieu den mau vang", "tin hieu den mau do", "den tin hieu giao thong"]
            )
        ]
        if not signal_records:
            return ""

        refs: List[str] = []
        for record in signal_records[:5]:
            ref = format_reference(record)
            if ref not in refs:
                refs.append(ref)

        text_blob = " ".join(self._clean_snippet(source_text(record)) for record in signal_records[:6])
        has_yellow = "tin hieu den mau vang" in ascii_lower(text_blob)
        has_red = "tin hieu den mau do" in ascii_lower(text_blob) or "mau do la cam di" in ascii_lower(text_blob)
        has_flash = "mau vang nhap nhay" in ascii_lower(text_blob)
        if not (has_yellow or has_red):
            return ""

        lines = ["## Quy tắc đèn tín hiệu", "", "Kết luận áp dụng:"]
        if has_yellow:
            lines.append(
                "- Đèn vàng cố định: phải dừng lại trước vạch dừng; nếu đang ở trên vạch dừng hoặc đã đi qua vạch dừng khi đèn chuyển vàng thì được đi tiếp."
            )
        if has_flash:
            lines.append(
                "- Đèn vàng nhấp nháy: được đi nhưng phải quan sát, giảm tốc độ hoặc dừng lại để nhường đường cho người đi bộ, xe lăn của người khuyết tật và phương tiện khác."
            )
        if has_red:
            lines.append(
                "- Đèn đỏ: cấm đi; phải dừng lại trước vạch dừng. Nếu không có vạch dừng thì dừng trước đèn tín hiệu theo chiều đi."
            )
        lines.extend(["", "Căn cứ chính:"])
        lines.extend(f"- {ref}" for ref in refs[:5])
        return "\n".join(lines)

    def _deterministic_table_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        qa = ascii_lower(query)
        if not ("bang" in qa and "toc do" in qa and "cao toc" in qa):
            return ""
        relevant = [
            ctx for ctx in contexts
            if "cao toc" in ascii_lower(source_text(ctx) + " " + str(ctx.get("rag_text") or ""))
            and "toc do" in ascii_lower(source_text(ctx) + " " + str(ctx.get("rag_text") or ""))
        ]
        if "toi da" not in qa or not relevant:
            return ""
        refs = []
        for ctx in relevant[:5]:
            ref = format_reference(ctx)
            if ref not in refs:
                refs.append(ref)
        lines = [
            "## Bảng tốc độ tối đa trên cao tốc",
            "",
            "Trong các nguồn đã truy xuất, tôi chưa thấy bảng quy định một con số tốc độ tối đa chung áp dụng cho mọi đường cao tốc.",
            "Nguồn QCVN tìm được thể hiện nguyên tắc biển chỉ dẫn trên cao tốc có thể ghi tốc độ tối đa, tốc độ tối thiểu, và nếu từng làn có tốc độ khác nhau thì biển thể hiện tốc độ tương ứng theo làn.",
            "",
            "Vì vậy câu trả lời đúng theo nguồn hiện có là: phải đối chiếu biển báo/biển chỉ dẫn tại tuyến hoặc làn đường cụ thể; hệ thống chưa có bảng số km/h cố định để kết luận một mức chung.",
        ]
        if refs:
            lines.extend(["", "Căn cứ đã tìm thấy:"])
            lines.extend(f"- {ref}" for ref in refs[:5])
        return "\n".join(lines)

    def _deterministic_speed_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        qa = ascii_lower(query)
        if any(term in qa for term in ["gay tai nan", "tai nan"]):
            return ""
        has_speed_anchor = any(term in qa for term in ["qua toc", "vuot toc", "p127", "p.127"])
        has_speed_word = "toc do" in qa
        asks_penalty = any(term in qa for term in ["phat", "xu phat", "vi pham", "bi gi", "xu ly", "muc phat"])
        if not ("qua toc" in qa or "vuot toc" in qa or (has_speed_anchor and asks_penalty) or (has_speed_word and asks_penalty)):
            return ""
        rows = self._speed_penalty_rows(contexts)
        vehicles = set(mentioned_vehicles(query))
        has_car = "car" in vehicles
        has_moto = "motorbike" in vehicles
        if has_car and not has_moto:
            car_rows = [r for r in rows if r["vehicle"].startswith("Ô tô")]
            if car_rows:
                rows = car_rows
        elif has_moto and not has_car:
            moto_rows = [r for r in rows if r["vehicle"].startswith("Mô tô")]
            if moto_rows:
                rows = moto_rows
        sign = self._first_sign_record(contexts)
        if not rows and not sign:
            return ""

        lines = ["## Biển P.127 và xử phạt chạy quá tốc độ"]
        if sign:
            sign_info = self._sign_info(sign)
            lines.extend([
                "",
                "### 1. Ý nghĩa biển báo",
                f"- Mã biển: {sign_info.get('code') or 'P.127'}.",
                f"- Tên/ý nghĩa: {sign_info.get('name') or 'Tốc độ tối đa cho phép'}.",
                f"- Nhận dạng: {sign_info.get('visual') or 'biển tròn, viền đỏ, nền trắng, có số tốc độ ở giữa'}.",
                f"- Căn cứ: {format_reference(sign)}.",
            ])
            images = [public_asset_path(path) for path in record_image_paths(sign)]
            if images:
                lines.append(f"- Ảnh/căn cứ trực quan: {', '.join(images[:3])}.")
        else:
            lines.extend([
                "",
                "### 1. Ý nghĩa biển báo",
                "- P.127 là biển tốc độ tối đa cho phép; người điều khiển không được vượt trị số tốc độ ghi trên biển nếu không có căn cứ ngoại lệ áp dụng.",
            ])

        lines.extend([
            "",
            "### 2. Bảng xử phạt tìm thấy trong nguồn",
            "Nếu câu hỏi chưa nêu loại phương tiện hoặc ngưỡng km/h, bảng dưới đây liệt kê toàn bộ nhánh tốc độ đã truy vấn được theo nhóm xe.",
            "",
            "| Nhóm phương tiện | Hành vi/ngưỡng tốc độ | Mức phạt tiền | Bổ sung/trừ điểm | Căn cứ |",
            "|---|---|---|---|---|",
        ])
        for row in rows[:32]:
            lines.append(
                "| {vehicle} | {threshold} | {fine} | {extra} | {ref} |".format(
                    vehicle=self._escape_table(row["vehicle"]),
                    threshold=self._escape_table(row["threshold"]),
                    fine=self._escape_table(row["fine"]),
                    extra=self._escape_table(row["extra"]),
                    ref=self._escape_table(row["ref"]),
                )
            )
        if not rows:
            lines.append("| Chưa xác định | Chưa tìm thấy bản ghi xử phạt tốc độ trong ngữ cảnh retrieve | Chưa tìm thấy | Chưa tìm thấy | Chưa tìm thấy |")

        lines.extend([
            "",
            "### 3. Cách chốt mức áp dụng",
            "- Chọn đúng nhóm phương tiện trước: ô tô/xe tương tự ô tô; mô tô/xe gắn máy; xe máy chuyên dùng.",
            "- Đối chiếu tốc độ thực tế với trị số ghi trên biển P.127 để xác định phần vượt quá theo km/h.",
            "- Nếu có tình tiết gây tai nạn, đua/đuổi nhau, đi theo nhóm hoặc xe ưu tiên, phải tra nhánh riêng vì hậu quả pháp lý có thể khác.",
            "",
            "TỔNG HẬU QUẢ: có thể bị phạt tiền; bị áp dụng hình thức bổ sung hoặc trừ điểm GPLX nếu bản ghi tương ứng có nêu; trường hợp gây tai nạn hoặc hành vi nguy hiểm sẽ bị xử lý theo nhánh nặng hơn trong nguồn.",
        ])
        return "\n".join(lines)

    def _speed_penalty_rows(self, contexts: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        vehicle_labels = {
            "6": "Ô tô, xe chở hàng bốn bánh có gắn động cơ và xe tương tự ô tô",
            "7": "Mô tô, xe gắn máy và xe tương tự",
            "8": "Xe máy chuyên dùng",
        }
        parent_by_key: Dict[tuple, Dict[str, Any]] = {}
        for ctx in contexts:
            ref = normalized_legal_reference(ctx)
            article = str(ref.get("article") or "")
            clause = str(ref.get("clause") or "")
            doc = ascii_lower(ref.get("document") or ctx.get("doc_name") or "")
            if "nghi dinh 168" in doc and article in vehicle_labels and clause and not ref.get("point"):
                parent_by_key[(article, clause)] = ctx

        rows: List[Dict[str, str]] = []
        seen = set()
        for ctx in contexts:
            ref = normalized_legal_reference(ctx)
            article = str(ref.get("article") or "")
            clause = str(ref.get("clause") or "")
            doc = ascii_lower(ref.get("document") or ctx.get("doc_name") or "")
            if "nghi dinh 168" not in doc or article not in vehicle_labels:
                continue
            text = source_text(ctx)
            norm = ascii_lower(text)
            if not self._is_speed_penalty_text(norm):
                continue
            threshold = self._speed_threshold(text)
            if not threshold:
                continue
            parent = parent_by_key.get((article, clause))
            fine = self._fine_text(parent, ctx)
            extra = self._extra_penalty_text(ctx, parent)
            ref_text = format_reference(ctx)
            key = (article, threshold, ref_text)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "vehicle": vehicle_labels[article],
                "threshold": threshold,
                "fine": fine,
                "extra": extra,
                "ref": ref_text,
                "_rank": str(self._speed_row_rank(article, threshold)),
            })
        rows.sort(key=lambda row: float(row.get("_rank") or 99))
        return rows

    def _is_speed_penalty_text(self, norm: str) -> bool:
        if not norm or "toc do thap hon" in norm:
            return False
        return any(term in norm for term in [
            "chay qua toc do quy dinh",
            "chay qua toc do duoi nhau",
            "chay qua toc do",
            "qua toc do quy dinh",
        ])

    def _speed_threshold(self, text: str) -> str:
        norm = ascii_lower(text)
        normalized = re.sub(r"\s+", " ", text or "").strip(" ;.")
        patterns = [
            (r"tu\s*0?5\s*km/?h\s*den\s*duoi\s*10\s*km/?h", "Từ 05 km/h đến dưới 10 km/h"),
            (r"tu\s*10\s*km/?h\s*den\s*20\s*km/?h", "Từ 10 km/h đến 20 km/h"),
            (r"tren\s*20\s*km/?h\s*den\s*35\s*km/?h", "Trên 20 km/h đến 35 km/h"),
            (r"tren\s*35\s*km/?h", "Trên 35 km/h"),
            (r"tren\s*20\s*km/?h", "Trên 20 km/h"),
        ]
        for pattern, label in patterns:
            if re.search(pattern, norm):
                return label
        if "thanh nhom" in norm and "chay qua toc do" in norm:
            return "Chạy thành nhóm từ 02 xe trở lên quá tốc độ quy định"
        if "duoi nhau" in norm and "chay qua toc do" in norm:
            return "Chạy quá tốc độ đuổi nhau"
        if "gay tai nan" in norm and "chay qua toc do" in norm:
            return "Chạy quá tốc độ quy định gây tai nạn giao thông"
        if "chay qua toc do" in norm:
            return self._clean_one_line(normalized[:180])
        return ""

    def _speed_row_rank(self, article: str, threshold: str) -> float:
        article_rank = {"6": 0, "7": 10, "8": 20}.get(article, 90)
        qa = ascii_lower(threshold)
        if "05" in threshold or "duoi 10" in qa:
            return article_rank + 1
        if "10" in qa and "20" in qa and "tren 20" not in qa:
            return article_rank + 2
        if "tren 20" in qa and "35" in qa:
            return article_rank + 3
        if "tren 35" in qa:
            return article_rank + 4
        if "tren 20" in qa:
            return article_rank + 5
        if "thanh nhom" in qa:
            return article_rank + 6
        if "duoi nhau" in qa:
            return article_rank + 7
        if "gay tai nan" in qa:
            return article_rank + 8
        return article_rank + 9

    def _fine_text(self, *records: Optional[Dict[str, Any]]) -> str:
        for record in records:
            if not record:
                continue
            summary = penalty_summary(record)
            text = self._clean_one_line(str(summary.get("raw_penalty_text") or ""))
            if self._usable_penalty_text(text):
                return text
            low = summary.get("fine_min_vnd")
            high = summary.get("fine_max_vnd")
            if low or high:
                return f"{self._format_vnd(low)} - {self._format_vnd(high)}"
        return "Chưa tìm thấy số tiền trong bản ghi đã retrieve"

    def _extra_penalty_text(self, record: Dict[str, Any], parent: Optional[Dict[str, Any]]) -> str:
        bits: List[str] = []
        for candidate in [record, parent]:
            if not candidate:
                continue
            penalties = candidate.get("penalties") if isinstance(candidate.get("penalties"), dict) else {}
            for item in penalties.get("additional_penalties") or []:
                cleaned = self._clean_one_line(str(item))
                if cleaned and cleaned not in bits:
                    bits.append(cleaned)
            summary = penalty_summary(candidate)
            point = summary.get("point_deduction")
            if point:
                text = f"Trừ {point} điểm GPLX" if str(point).isdigit() else f"Trừ điểm GPLX: {point}"
                if text not in bits:
                    bits.append(text)
            suspension = summary.get("license_suspension")
            if suspension:
                text = f"Tước/đình chỉ GPLX: {suspension}"
                if text not in bits:
                    bits.append(text)
        return "; ".join(bits[:4]) if bits else "Chưa thấy trong bản ghi đã retrieve"

    def _usable_penalty_text(self, text: str) -> bool:
        qa = ascii_lower(text)
        if not text:
            return False
        if any(term in qa for term in ["chua xac dinh", "theo quy dinh", "phu thuoc", "van ban hien hanh"]):
            return False
        return bool(re.search(r"\d", text))

    def _format_vnd(self, value: Any) -> str:
        if value in (None, ""):
            return "?"
        try:
            return f"{int(value):,}".replace(",", ".") + " đồng"
        except (ValueError, TypeError):
            return str(value)

    @property
    def _sign_formatter(self) -> TrafficSignAnswerFormatter:
        formatter = self.__dict__.get("_sign_formatter_instance")
        if formatter is None:
            formatter = TrafficSignAnswerFormatter(
                clean_snippet=self._clean_snippet,
                trim_text=self._trim_text,
                clean_one_line=self._clean_one_line,
            )
            self._sign_formatter_instance = formatter
        return formatter

    def _deterministic_sign_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        return self._sign_formatter.deterministic_sign_answer(query, contexts)

    def _is_mismatched_sign_crop(self, image_path: str, norm_code: str) -> bool:
        return self._sign_formatter.is_mismatched_sign_crop(image_path, norm_code)

    def _first_sign_record(self, contexts: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return self._sign_formatter.first_sign_record(contexts)

    def _sign_info(self, record: Dict[str, Any]) -> Dict[str, str]:
        return self._sign_formatter.sign_info(record)

    def _clean_one_line(self, value: str) -> str:
        return re.sub(r"\s+", " ", value or "").strip(" ;.")

    def _escape_table(self, value: Any) -> str:
        return self._clean_one_line(str(value or "")).replace("|", "\\|")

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
