"""Shared pure query-classification and vehicle-scope helpers for RAG routing."""

import re
from typing import List

from src.rag.legal_utils import ascii_lower, looks_like_statutory_fine_cap_query

_DOCUMENT_MARKERS = (
    "nghi dinh",
    "nd ",
    "luat",
    "thong tu",
    "qcvn",
    "168/2024",
    "168-2024",
    "336/2025",
    "336-2025",
    "35/2024",
    "36/2024",
    "51/2024",
)

_VEHICLE_LABELS = {
    "car": "ô tô, xe chở hàng bốn bánh có gắn động cơ và các loại xe tương tự ô tô",
    "motorbike": "mô tô, xe gắn máy và các loại xe tương tự xe mô tô/xe gắn máy",
    "specialized": "xe máy chuyên dùng",
    "bicycle": "xe đạp, xe đạp máy và xe thô sơ khác",
    "pedestrian": "người đi bộ",
}

_VEHICLE_ARTICLE_HINTS = {
    "car": "Điều 6 và Điều 13",
    "motorbike": "Điều 7 và Điều 14",
    "specialized": "Điều 8 và Điều 15",
    "bicycle": "Điều 9",
    "pedestrian": "Điều 10",
}


def mentioned_vehicles(query: str) -> List[str]:
    qa = ascii_lower(query)
    vehicles: List[str] = []
    if re.search(r"\b(?:o to|xe hoi|xe con|xe tai|xe khach|container)\b", qa):
        vehicles.append("car")
    if re.search(r"\b(?:xe may|mo to|gan may)\b", qa):
        vehicles.append("motorbike")
    if re.search(r"\bmay chuyen dung\b", qa):
        vehicles.append("specialized")
    if re.search(r"\b(?:xe dap|tho so)\b", qa):
        vehicles.append("bicycle")
    if re.search(r"\b(?:nguoi di bo|di bo)\b", qa):
        vehicles.append("pedestrian")
    return vehicles


def has_penalty_intent_terms(qa: str, *, include_amount: bool = False) -> bool:
    terms = ["phat", "xu phat", "muc phat", "tru diem", "tuoc", "tam giu", "xu ly", "vi pham"]
    if include_amount:
        terms.append("bao nhieu tien")
    if any(term in qa for term in terms):
        return True
    return bool(re.search(r"\bbi gi\b", qa))


def vehicle_scope(query: str) -> str:
    vehicles = mentioned_vehicles(query)
    if len(vehicles) == 1:
        return vehicles[0]
    return ""


def looks_like_speed_query(qa: str) -> bool:
    return any(term in qa for term in ("toc do", "qua toc", "vuot toc", "p127", "p.127"))


def vehicle_groups_for_query(query: str, *, prefer_explicit_scope: bool = False) -> List[str]:
    explicit = mentioned_vehicles(query)
    if explicit and (prefer_explicit_scope or len(explicit) >= 2):
        return explicit
    qa = ascii_lower(query)
    groups = ["car", "motorbike", "specialized"]
    if not looks_like_speed_query(qa) or any(
        term in qa for term in ("tat ca", "toan bo", "phuong tien", "chay xe")
    ):
        groups.append("bicycle")
    return groups


def vehicle_label(vehicle: str) -> str:
    return _VEHICLE_LABELS.get(vehicle, vehicle)


def vehicle_article_hint(vehicle: str) -> str:
    return _VEHICLE_ARTICLE_HINTS.get(vehicle, "")


def looks_like_penalty_behavior(text: str) -> bool:
    qa = ascii_lower(text)
    phrase_terms = (
        "di vao",
        "khong doi",
        "khong chap hanh",
        "doi mu",
        "nong do",
        "su dung",
        "nhuong duong",
    )
    if any(term in qa for term in phrase_terms):
        return True
    return bool(re.search(r"\b(?:di|vuot|dung|do|re|quay|chay|uong)\b", qa))


def looks_like_table_query_norm(qa: str, *, raw_query: str = "") -> bool:
    table_terms = (
        "phu luc",
        "bieu mau",
        "v85",
        "he so",
        "tong so gio",
        "tong thoi gian dao tao",
        "chuong trinh dao tao",
    )
    if any(term in qa for term in table_terms):
        return True
    if "kich thuoc" in qa and any(
        term in qa for term in ("bien", "chu", "bang", "phu luc", "qcvn", "thong so", "quy chuan")
    ):
        return True
    raw_lower = (raw_query or "").lower()
    # When Vietnamese diacritics are present, 'bằng' (by/using/license) is never 'bảng' (table).
    if not ("bằng" in raw_lower and "bảng" not in raw_lower):
        scrubbed = re.sub(
            r"\bbang\s+(?:"
            r"quang\s+cao|hieu|ten|dien\s+tu|chi\s+dan|so(?:\s+xe)?|"
            r"lai|a[12]?|b[12e]?|c[1e]?|d[12e]?|e|gplx|giay\s+phep|"
            r"o\s+to|xe|mo\s+to|gan\s+may|phuong\s+tien|"
            r"tien|van\s+ban|den|coi|tay|mat|mieng|"
            r"hinh\s+thuc|vat\s+lieu|phuong\s+phap|cach|tieng"
            r")\b|\btuoc\s+bang\b",
            " ",
            qa,
        )
        if re.search(r"\bbang\b", scrubbed):
            return True
    if "toc do toi da" in qa and any(
        term in qa for term in ("cao toc", "ngoai khu dong dan cu", "trong khu dong dan cu", "bang")
    ):
        return True
    return bool(any(term in qa for term in ("hang gplx", "hang giay phep", "hang xe")) and any(term in qa for term in ("bang", "phu luc", "tong so gio", "chuong trinh", "so sanh", "danh sach")))


def looks_like_procedure_query(qa: str) -> bool:
    return any(
        key in qa
        for key in (
            "thu tuc",
            "ho so",
            "cap doi",
            "cap lai",
            "sat hach",
            "dang ky",
            "thoi han",
            "nang hang",
            "dao tao",
            "hoc vien",
            "du sat hach",
            "lai xe an toan",
            "bao cao",
            "luu tru",
            "cap chung chi",
            "giay phep lai xe qua han",
            "gplx qua han",
        )
    )


def looks_like_aggregation(qa: str) -> bool:
    if looks_like_statutory_fine_cap_query(qa):
        return False
    if bool(re.search(r"\btop\s*[-_ ]?\s*k\b", qa)) or any(
        term in qa
        for term in ("truy xuat", "he thong chi co top", "chi co top", "top k nho", "top-k nho")
    ):
        return False
    ranking_terms = (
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
    )
    target_terms = (
        "muc phat",
        "phat tien",
        "tru diem",
        "tuoc",
        "dieu luat",
        "dieu nao",
        "hanh vi",
        "vi pham",
        "bien bao",
    )
    ranking_query = any(term in qa for term in ranking_terms) and any(term in qa for term in target_terms)
    catalog_terms = (
        "cac hanh vi",
        "nhung hanh vi",
        "hanh vi nao",
        "danh sach hanh vi",
        "toan bo hanh vi",
        "liet ke hanh vi",
    )
    sanction_terms = (
        "tuoc",
        "tru diem",
        "tich thu",
        "tam giu",
        "hinh phat bo sung",
        "hinh thuc xu phat bo sung",
    )
    catalog_query = any(term in qa for term in catalog_terms) and any(term in qa for term in sanction_terms)
    return ranking_query or catalog_query


def looks_like_source_image(qa: str) -> bool:
    cleaned = re.sub(r"ghi nhan hinh anh(?: nguoi lai xe)?", " ", qa)
    if re.search(r"\banh\b", cleaned):
        return True
    return any(
        term in cleaned
        for term in ("hinh anh", "trang goc", "van ban goc", "can cu goc", "file goc", "scan", "crop")
    )


def looks_like_license_points_fact(qa: str) -> bool:
    if any(
        term in qa
        for term in ("tru diem", "bi tru", "tru bao nhieu", "tru may", "phuc hoi", "con lai", "phat", "vi pham", "gay tai nan")
    ):
        return False
    license_terms = ("giay phep lai xe", "gplx", "diem lai xe")
    point_terms = ("bao nhieu diem", "so diem", "tong diem", "co may diem")
    return any(term in qa for term in license_terms) and any(term in qa for term in point_terms)


_VAGUE_PENALTY_GENERIC_TOKENS = frozenset({
    "xe", "o", "to", "may", "mo", "gan", "phuong", "tien", "chay", "di", "lai",
    "vi", "pham", "phat", "xu", "muc", "bao", "nhieu", "nhu", "the", "nao",
    "sao", "bi", "gi", "giao", "thong", "duong", "bo", "luat", "thi", "co", "khong",
    "nguoi", "dieu", "khien", "cua", "la", "duoc", "nhung", "cac", "se",
    "toi", "ban", "minh", "neu", "khi", "trong", "tren", "voi", "va", "hay", "hoac",
    "sai", "quy", "dinh", "ly", "ra", "tham", "gia",
})


def is_non_driver_penalty_query(qa: str) -> bool:
    return any(
        term in qa
        for term in (
            "nghi dinh 336",
            "336/2025",
            "336-2025",
            "phan mem",
            "ung dung",
            "ket noi van tai",
            "kinh doanh van tai",
            "don vi kinh doanh",
            "doanh nghiep",
            "thoi hieu",
            "tham quyen",
            "thu phi",
            "ben xe",
        )
    )


def looks_like_vague_penalty_query(query: str) -> bool:
    qa = ascii_lower(query)
    asks_penalty = has_penalty_intent_terms(qa)
    has_vehicle_word = any(term in qa for term in ("xe", "phuong tien", "chay"))
    if not (asks_penalty and has_vehicle_word):
        return False
    if re.search(r"\bdieu\s+\d+", qa):
        return False
    tokens = [tok for tok in re.findall(r"[a-z0-9]+", qa) if tok not in _VAGUE_PENALTY_GENERIC_TOKENS]
    return len(tokens) < 2


def focused_slot_query(query: str) -> str:
    """Extracts the distinct subquery target without shared original-query context tails."""
    text = (query or "").strip()
    if not text:
        return ""
    stripped = re.split(
        r"\.\s*(?:Ngữ cảnh(?: câu hỏi gốc)?|Câu hỏi gốc)\s*:",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    prefix_match = re.search(
        r"(?:riêng\s+(?:hành vi|vấn đề)|câu hỏi con đang thiếu số tiền)\s*:\s*(.+)$",
        stripped,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if prefix_match:
        return prefix_match.group(1).strip()
    return stripped


def looks_like_priority_query(qa: str) -> bool:
    """Detects emergency/right-of-way priority queries without misfiring on 'công an trình báo/xử phạt'."""
    direct_terms = (
        "xe uu tien",
        "quyen uu tien",
        "tin hieu uu tien",
        "coi uu tien",
        "den uu tien",
        "nhuong duong",
        "cuu thuong",
        "chua chay",
        "xe cuu hoa",
        "xe cong an",
        "xe quan su",
        "doan xe co xe canh sat",
        "doan xe tang",
        "xe ho de",
    )
    if any(term in qa for term in direct_terms):
        return True
    return bool("uu tien" in qa and any(term in qa for term in ("xe", "duong", "giao nhau", "bao hieu", "tin hieu", "thu tu")))


def looks_like_definition_query(qa: str) -> bool:
    """Detects statutory concept/definition queries without misfiring on 'Top 10 ... là gì?'."""
    if looks_like_statutory_fine_cap_query(qa) or looks_like_license_points_fact(qa):
        return True
    if any(term in qa for term in ("khai niem", "dinh nghia", "nghia la gi", "duoc hieu the nao", "duoc hieu la gi")):
        return True
    if "la gi" in qa:
        if looks_like_aggregation(qa) or looks_like_document_overview(qa):
            return False
        return not has_penalty_intent_terms(qa, include_amount=True)
    return False


def looks_like_out_of_scope(qa: str) -> bool:
    non_traffic_vehicle_terms = (
        "thue truoc ba",
        "lai suat",
        "vay ngan hang",
        "vay mua xe",
        "tra gop",
        "gia xe",
        "bang gia xe",
        "mua ban xe",
        "bao duong",
        "sua chua",
        "sua xe",
        "chay nhot",
        "thay nhot",
        "keu lach cach",
        "dong co",
        "khuyen mai",
        "bao hiem than vo",
        "bao hiem vat chat",
        "bao hiem tu nguyen",
        "phi bao hiem than vo",
        "hang nao tot",
        "nen mua hang nao",
        "gia bao nhieu 1 nam",
    )
    traffic_law_terms = (
        "giao thong",
        "duong bo",
        "cao toc",
        "quoc lo",
        "bien bao",
        "bien cam",
        "bien hieu lenh",
        "bien chi dan",
        "bien phu",
        "bao hieu",
        "tin hieu",
        "den do",
        "den vang",
        "den xanh",
        "nga tu",
        "vach dung",
        "vach ke",
        "lan duong",
        "cam duong",
        "rao chan",
        "coc tieu",
        "vong xuyen",
        "toc do",
        "gplx",
        "giay phep lai xe",
        "bang lai",
        "hoc lai",
        "tap lai",
        "sat hach",
        "nang hang",
        "dao tao lai xe",
        "nong do con",
        "tai nan",
        "va cham",
        "vi pham",
        "xu phat",
        "bi phat",
        "muc phat",
        "tru diem",
        "tuoc",
        "van tai",
        "hanh khach",
        "hang hoa",
        "hang ky gui",
        "ky gui",
        "ben xe",
        "tram dung nghi",
        "nghi dinh 168",
        "nghi dinh 336",
        "qcvn",
        "luat trat tu",
        "luat duong bo",
        "thong tu 35",
        "thong tu 51",
    )
    if any(term in qa for term in non_traffic_vehicle_terms) and not any(
        term in qa for term in traffic_law_terms
    ):
        return True

    unrelated_terms = (
        "nau an",
        "nau pho",
        "mon an",
        "thoi tiet",
        "gia vang",
        "chung khoan",
        "lap trinh",
        "python",
        "javascript",
        "bong da",
        "lich thi dau",
        "du lich",
        "khach san",
        "y te",
        "thuoc",
        "benh",
        "hon nhan",
        "ly hon",
        "dat dai",
        "hop dong lao dong",
    )

    positive_domain = (
        any(term in qa for term in traffic_law_terms)
        or any(term in qa for term in ("xe", "o to", "mo to", "gan may", "phuong tien", "tai xe", "nguoi lai"))
        or bool(re.search(r"\bhang\s+(?:a[12]?|b[12e]?|c[1e]?|d[12e]?|e)\b", qa))
        or looks_like_procedure_query(qa)
        or looks_like_table_query_norm(qa)
        or looks_like_aggregation(qa)
        or is_non_driver_penalty_query(qa)
        or has_penalty_intent_terms(qa, include_amount=True)
    )
    if positive_domain and not (
        any(term in qa for term in unrelated_terms)
        and not any(term in qa for term in traffic_law_terms)
    ):
        return False
    if any(term in qa for term in unrelated_terms):
        return True
    legalish_terms = ("phat", "xu phat", "vi pham", "quy dinh", "thu tuc", "ho so", "dieu luat", "boi thuong", "mien")
    if any(term in qa for term in legalish_terms):
        return False
    if len(qa.split()) <= 3:
        return False
    return not any(term in qa for term in ("luat", "nghi dinh", "thong tu", "quy chuan", "can cu"))


def looks_like_document_overview(qa: str) -> bool:
    has_document = any(term in qa for term in _DOCUMENT_MARKERS)
    has_overview = any(
        term in qa
        for term in (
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
        )
    )
    return has_document and has_overview


def looks_like_legal_detail(qa: str) -> bool:
    if not re.search(r"\bdieu\s+\d+[a-z]?\b", qa):
        return False
    has_document = any(term in qa for term in _DOCUMENT_MARKERS)
    has_detail_word = any(
        term in qa
        for term in (
            "chi tiet",
            "toan van",
            "day du",
            "noi dung",
            "quy dinh gi",
            "noi gi",
            "phan tich dieu",
            "tom tat dieu",
        )
    )
    return has_document and (has_detail_word or len(qa.split()) <= 12)
