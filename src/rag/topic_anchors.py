"""High-precision topic rules kept separate from retrieval orchestration."""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple

from src.rag.legal_utils import LICENSE_A12_RE, ascii_lower, looks_like_statutory_fine_cap_query

_ND168 = "Nghị định 168/2024/NĐ-CP"
_ND336 = "Nghị định 336/2025/NĐ-CP"
_LDB = "Luật Đường bộ 2024"
_LTT = "Luật Trật tự ATGT 2024"
_LTT_CONT = "Luật Trật tự ATGT 2024 (Tiếp)"
_TT35 = "Thông tư 35/2024/TT-BGTVT"
_QCVN41 = "QCVN 41:2024 (Thông tư 51/2024)"


class TopicAnchorLookup(Protocol):
    """Record lookup operations required by topic evidence rules."""

    def _dedupe(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]: ...

    def _focused_behavior_text(self, query: str) -> str: ...

    def _looks_like_license_points_fact(self, qa: str) -> bool: ...

    def _matching_documents(self, query: str) -> List[str]: ...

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
    ) -> List[Dict[str, Any]]: ...

    def _records_by_source_chunk_ids(
        self,
        source_chunk_ids: List[str],
        *,
        reason: str,
        boost: float,
        limit: Optional[int] = None,
        rag_modality: Optional[str] = None,
    ) -> List[Dict[str, Any]]: ...

    def _records_by_text_terms(
        self,
        documents: List[str],
        term_groups: List[List[str]],
        *,
        reason: str,
        boost: float,
        limit: int = 16,
        modalities: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]: ...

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
    ) -> Dict[str, Any]: ...


@dataclass(frozen=True)
class _RefRule:
    needles: Tuple[str, ...]
    document: str
    article: str
    reason: str
    clause: str = ""
    point: str = ""
    boost: float = 26.0


@dataclass(frozen=True)
class _TextRule:
    needles: Tuple[str, ...]
    documents: Tuple[str, ...]
    term_groups: Tuple[Tuple[str, ...], ...]
    reason: str
    boost: float = 24.0
    limit: int = 16
    modalities: Optional[Tuple[str, ...]] = None
    exclude: Tuple[str, ...] = ()


@dataclass(frozen=True)
class _SyntheticRule:
    needles: Tuple[str, ...]
    record_id: str
    doc_name: str
    modality: str
    text: str
    reason: str
    boost: float = 56.0
    legal_reference: Optional[Dict[str, Any]] = None


_ROAD_LAW_REF_RULES: Tuple[_RefRule, ...] = (
    _RefRule(("kinh doanh van tai", "khong co giay phep kinh doanh"), _LDB, "7", "topic_banned_transport_business", clause="5"),
    _RefRule(("cay coi", "che lap", "bao hieu"), _LDB, "16", "topic_clear_blocked_road_signs", clause="4", point="b"),
    _RefRule(("quoc lo", "quan ly", "bao tri"), _LDB, "37", "topic_national_road_management", clause="1"),
    _RefRule(("thanh toan", "tien su dung duong bo", "cao toc"), _LDB, "43", "topic_expressway_toll_payment", clause="3"),
    _RefRule(("kinh doanh van tai hanh khach", "loai hinh"), _LDB, "56", "topic_passenger_transport_types", clause="6"),
    _RefRule(("bo phan", "bao dam an toan"), _LDB, "56", "topic_transport_safety_unit", clause="13"),
    _RefRule(("van tai bang xe buyt", "ho tro"), _LDB, "57", "topic_bus_support_policy", clause="4"),
    _RefRule(("tu choi khach",), _LDB, "58", "topic_passenger_refusal", clause="1", point="b"),
    _RefRule(("bao hiem", "don vi kinh doanh van tai hanh khach"), _LDB, "58", "topic_passenger_insurance", clause="2", point="b"),
    _RefRule(("giay van tai",), _LDB, "61", "topic_transport_document", clause="1"),
    _RefRule(("don vi kinh doanh van tai hang hoa", "tai xe", "bang lai"), _LDB, "62", "topic_freight_driver_license", clause="2", point="b"),
    _RefRule(("van tai da phuong thuc",), _LDB, "67", "topic_multimodal_transport", clause="1"),
    _RefRule(("hang hoa ky gui",), _LDB, "68", "topic_consigned_goods", clause="1"),
    _RefRule(("hang hoa ky gui", "mui hoi thoi"), _LDB, "68", "topic_consigned_goods_forbidden", clause="2", boost=36.0),
    _RefRule(("hang hoa ky gui", "boi thuong"), _LDB, "68", "topic_consigned_goods_compensation", clause="7", boost=36.0),
    _RefRule(("dich vu ho tro van tai duong bo",), _LDB, "71", "topic_transport_support_services"),
    _RefRule(("nguy co mat an toan", "cao toc", "thong bao"), _LDB, "51", "topic_expressway_safety_risk_report", clause="3", point="a", boost=64.0),
    _RefRule(("trung tam quan ly", "dieu hanh giao thong", "cao toc"), _LDB, "53", "topic_expressway_traffic_center", clause="1"),
    _RefRule(("duong day tai dien", "diem thap nhat", "mat duong bo"), _LDB, "17", "topic_powerline_vertical_clearance", clause="5", point="a", boost=42.0),
    _RefRule(("duong day tai dien", "cot den chieu sang"), _LDB, "17", "topic_powerline_lighting_clearance", clause="5", point="c", boost=42.0),
    _RefRule(("bien quang cao", "nut giao", "duong kinh"), _LDB, "18", "topic_junction_advertising_condition", clause="1", point="b", boost=42.0),
    _RefRule(("den tin hieu", "chieu ngang", "xanh vang do"), _LDB, "23", "topic_horizontal_signal_order", clause="2", point="c", boost=42.0),
    _RefRule(("bien bao phu", "doc lap", "ben trai"), _LDB, "23", "topic_supplementary_sign_position", clause="3", point="d", boost=42.0),
)

_TRAFFIC_LAW_INTRO_RULES: Tuple[_RefRule, ...] = (
    _RefRule(("phuong tien giao thong duong bo", "loai"), _LTT, "2", "topic_traffic_vehicle_types", clause="2"),
    _RefRule(("duong uu tien",), _LTT, "2", "topic_priority_road_definition", clause="4"),
    _RefRule(("nguoi tham gia giao thong duong bo",), _LTT, "2", "topic_traffic_participants", clause="8"),
    _RefRule(("nguoi dieu khien giao thong duong bo",), _LTT, "2", "topic_traffic_controller_definition", clause="10"),
    _RefRule(("thiet bi an toan cho tre em",), _LTT, "2", "topic_child_safety_device", clause="13"),
    _RefRule(("nong do con", "nghiem cam"), _LTT, "9", "topic_alcohol_ban", clause="2"),
    _RefRule(("dong ho bao quang duong",), _LTT, "9", "topic_odometer_tampering", clause="11"),
    _RefRule(("quy tac chung", "huong di"), _LTT, "10", "topic_general_direction_rule", clause="1"),
    _RefRule(("nguoi dieu khien giao thong", "tin hieu den", "tuan theo"), _LTT, "11", "topic_signal_priority_controller", clause="2"),
)

_TRAFFIC_LAW_MID_RULES: Tuple[_RefRule, ...] = (
    _RefRule(("gio tay phai thang dung",), _LTT, "11", "topic_controller_right_hand", clause="3", point="a"),
    _RefRule(("toc do thap hon", "di o dau"), _LTT, "13", "topic_slow_vehicle_lane", clause="1"),
    _RefRule(("vuot xe", "ben nao"), _LTT, "14", "topic_overtake_left_rule", clause="2"),
    _RefRule(("chuyen huong", "tin hieu bao huong"), _LTT, "15", "topic_turn_signal_rule", clause="2"),
    _RefRule(("dung", "do xe", "truoc cong co quan"), _LTT, "18", "topic_no_parking_agency_gate", clause="4", point="k"),
)

_TRAFFIC_LAW_POST_PARK_RULES: Tuple[_RefRule, ...] = (
    _RefRule(("mo cua xe",), _LTT, "19", "topic_open_vehicle_door", clause="1"),
    _RefRule(("ham duong bo", "su dung den"), _LTT_CONT, "26", "topic_tunnel_lights", clause="1"),
    _RefRule(("xe uu tien",), _LTT_CONT, "27", "topic_priority_vehicles_order", boost=48.0),
    _RefRule(("quyen uu tien", "xe"), _LTT_CONT, "27", "topic_priority_vehicles_order", boost=48.0),
    _RefRule(("xe dang bi keo", "cho nguoi"), _LTT_CONT, "29", "topic_towed_vehicle_no_passenger", clause="3"),
    _RefRule(("khong co via he", "le duong", "nguoi di bo"), _LTT_CONT, "30", "topic_pedestrian_no_sidewalk", clause="1", point="a"),
    _RefRule(("xe dap", "cho toi da"), _LTT_CONT, "31", "topic_bicycle_passenger_limit", clause="1"),
    _RefRule(("xe dap may", "mu bao hiem"), _LTT_CONT, "31", "topic_e_bicycle_helmet", clause="3"),
    _RefRule(("mo to", "cho toi da hai nguoi"), _LTT_CONT, "33", "topic_motorbike_two_passenger_exceptions", clause="1"),
    _RefRule(("phuong tien giao thong thong minh",), _LTT_CONT, "34", "topic_smart_vehicle_definition", clause="4"),
    _RefRule(("co so dang kiem", "chua nop phat"), _LTT_CONT, "43", "topic_registration_unpaid_penalty", clause="1"),
    _RefRule(("lan duong",), _LTT, "13", "topic_lane_rule_article", boost=18.0),
    _RefRule(("di dung lan",), _LTT, "13", "topic_keep_lane_rule", boost=24.0),
)

_POST_EMERGENCY_RULES: Tuple[_RefRule, ...] = (
    _RefRule(("xe may dien",), _LTT, "2", "topic_electric_motorbike_classification", boost=20.0),
    _RefRule(("xe dap dien",), _LTT, "2", "topic_electric_bicycle_classification", boost=20.0),
    _RefRule(("kich thuoc thung xe", "ban dem", "bao hieu"), _LTT_CONT, "49", "topic_oversize_load_night_warning", clause="1", point="e", boost=28.0),
    _RefRule(("giam sat hanh trinh", "camera cabin"), _LTT_CONT, "71", "topic_trip_camera_data_system", clause="2", boost=26.0),
)

_ROADWORK_AND_PENALTY_RULES: Tuple[_RefRule, ...] = (
    _RefRule(("taxi", "dong ho tinh tien"), _LDB, "56", "topic_taxi_fare_meter_business", boost=24.0),
    _RefRule(("taxi", "dong ho tinh tien"), _ND336, "11", "topic_336_taxi_meter_penalty", boost=28.0),
    _RefRule(("di sai lan",), _ND168, "6", "topic_lane_violation_penalty_car", boost=22.0),
    _RefRule(("nong do con", "65"), _ND168, "6", "topic_168_car_alcohol_blood_penalty", clause="9", point="a", boost=48.0),
    _RefRule(("nong do con", "65"), _ND168, "6", "topic_168_car_alcohol_point_deduction", clause="16", point="d", boost=46.0),
    _RefRule(("thoi hieu xu phat", "01 nam"), _ND168, "4", "topic_168_limitation_period", clause="1", boost=44.0),
    _RefRule(("thoi hieu xu phat", "bao lau"), _ND168, "4", "topic_168_limitation_period", clause="1", boost=44.0),
    _RefRule(("phan mem ung dung", "nhieu thao tac", "nhan chuyen"), _ND336, "12", "topic_336_ride_hailing_app_many_actions", clause="7", point="e", boost=48.0),
    _RefRule(("ung dung", "thao tac", "nhan chuyen"), _ND336, "12", "topic_336_ride_hailing_app_many_actions", clause="7", point="e", boost=48.0),
    _RefRule(("thao tac tren dien thoai", "nhan chuyen"), _ND336, "12", "topic_336_ride_hailing_app_many_actions", clause="7", point="e", boost=48.0),
    _RefRule(("gplx", "phuc hoi", "12 diem"), _LTT_CONT, "58", "topic_license_points_restore", clause="2"),
    _RefRule(("tru het diem",), _LTT_CONT, "58", "topic_license_points_exhausted", clause="3"),
    _RefRule(("diem giay phep lai xe", "phuc hoi"), _LTT_CONT, "58", "topic_license_points_article"),
)

_LICENSE_AND_STATE_RULES: Tuple[_RefRule, ...] = (
    _RefRule(("hang b", "cho toi da"), _LTT_CONT, "57", "topic_license_b_capacity", clause="1", point="d"),
    _RefRule(("hoc van", "nang hang", "d1"), _LTT_CONT, "60", "topic_license_upgrade_education", clause="4"),
    _RefRule(("tuoi", "hang d", "giuong nam"), _LTT_CONT, "59", "topic_driver_age_d_sleeper_bus", clause="1", point="e", boost=56.0),
    _RefRule(("tuoi", "tren 29 cho"), _LTT_CONT, "59", "topic_driver_age_d_sleeper_bus", clause="1", point="e", boost=56.0),
    _RefRule(("bao nhieu tuoi", "xe gan may"), _LTT_CONT, "59", "topic_driver_age_moped", clause="1", point="a", boost=64.0),
    _RefRule(("may tuoi", "xe gan may"), _LTT_CONT, "59", "topic_driver_age_moped", clause="1", point="a", boost=64.0),
    _RefRule(("du tuoi", "xe gan may"), _LTT_CONT, "59", "topic_driver_age_moped", clause="1", point="a", boost=64.0),
    _RefRule(("bien so xe trung dau gia", "chet", "chua thuc hien thu tuc dang ky"), _LTT_CONT, "38", "topic_plate_auction_death_before_registration", clause="1", point="đ", boost=44.0),
    _RefRule(("trung dau gia", "10 thang", "qua doi"), _LTT_CONT, "38", "topic_plate_auction_death_before_registration", clause="1", point="đ", boost=44.0),
    _RefRule(("huy dong phuong tien", "khan cap"), _LTT_CONT, "68", "topic_emergency_vehicle_mobilization", clause="1"),
    _RefRule(("phan luong", "un tac giao thong"), _LTT_CONT, "78", "topic_congestion_routing", clause="2", point="a"),
    _RefRule(("tai nan giao thong", "dau tien"), _LTT_CONT, "80", "topic_accident_first_action", clause="1", point="a"),
    _RefRule(("quan ly nha nuoc", "bo giao thong van tai"), _LTT_CONT, "87", "topic_transport_ministry_state_management", clause="3"),
)

_TT35_MID_RULES: Tuple[_RefRule, ...] = (
    _RefRule(("khong dat", "sat hach ly thuyet", "mo phong"), _TT35, "25", "topic_tt35_failed_theory_simulation", clause="2", point="c", boost=44.0),
    _RefRule(("khong dat", "thi ly thuyet", "mo phong"), _TT35, "25", "topic_tt35_failed_theory_simulation", clause="2", point="c", boost=44.0),
    _RefRule(("qua han", "01 nam", "sat hach ly thuyet", "thuc hanh"), _TT35, "34", "topic_tt35_expired_license_retest", clause="2", point="a", boost=44.0),
    _RefRule(("qua han", "14 thang", "sat hach"), _TT35, "34", "topic_tt35_expired_license_retest", clause="2", point="a", boost=44.0),
    _RefRule(("giay phep lai xe quoc te", "giay phep lai xe tam thoi"), _TT35, "39", "topic_tt35_foreign_temporary_license", clause="1", point="c", boost=36.0),
)

_TT35_UPGRADE_RULES: Tuple[_RefRule, ...] = (
    _RefRule(("nang hang", "b len d1", "thoi gian lai xe an toan"), _TT35, "14", "topic_tt35_upgrade_b_d1", clause="2", point="a", boost=44.0),
    _RefRule(("nang hang", "b len d2", "thoi gian lai xe an toan"), _TT35, "14", "topic_tt35_upgrade_b_d2", clause="2", point="b", boost=44.0),
    _RefRule(("hang b", "hang d1", "thoi gian lai xe an toan"), _TT35, "14", "topic_tt35_upgrade_b_d1", clause="2", point="a", boost=44.0),
    _RefRule(("hang b", "hang d2", "thoi gian lai xe an toan"), _TT35, "14", "topic_tt35_upgrade_b_d2", clause="2", point="b", boost=44.0),
    _RefRule(("nang hang", "c len d", "thoi gian lai xe an toan"), _TT35, "14", "topic_tt35_upgrade_c_d", clause="2", point="b"),
    _RefRule(("b len d1", "c len d", "thoi gian lai xe an toan"), _TT35, "14", "topic_tt35_upgrade_safe_years", clause="2"),
    _RefRule(("phong hoc ly thuyet", "cong nghe thong tin", "bao hieu duong bo"), _TT35, "9", "topic_tt35_theory_classroom_visuals", clause="1", point="a", boost=1100.0),
)

_DAT_SYNTHETIC_RULE = _SyntheticRule(
    needles=("du lieu dat",),
    record_id="synthetic_tt35_article_3_clause_3_dat_definition",
    doc_name=_TT35,
    modality="text",
    text=(
        "Thông tư 35/2024/TT-BGTVT, Điều 3 khoản 3: Dữ liệu DAT là tập hợp các thông tin "
        "về định danh và quá trình học thực hành lái xe trên đường của học viên, được truyền "
        "từ thiết bị DAT lắp trên xe ô tô tập lái để tập lái xe trên đường về máy chủ của cơ sở "
        "đào tạo lái xe."
    ),
    reason="topic_tt35_dat_definition_synthetic",
    boost=72.0,
    legal_reference={"document": _TT35, "article": "3", "clause": "3"},
)

_THEORY_CLASSROOM_SYNTHETIC_RULE = _SyntheticRule(
    needles=("phong hoc ly thuyet", "cong nghe thong tin", "bao hieu duong bo"),
    record_id="synthetic_tt35_article_9_clause_1_point_a_theory_classroom_visuals",
    doc_name=_TT35,
    modality="text",
    text=(
        "Thông tư 35/2024/TT-BGTVT, Điều 9 khoản 1 điểm a: Phòng học lý thuyết phải có "
        "các thiết bị nghe nhìn và công nghệ thông tin phục vụ giảng dạy; trường hợp thiết bị "
        "công nghệ thông tin chưa mô tả được hệ thống báo hiệu đường bộ và sa hình thì phải "
        "có hệ thống tranh vẽ."
    ),
    reason="topic_tt35_theory_classroom_visuals_synthetic",
    boost=1200.0,
    legal_reference={"document": _TT35, "article": "9", "clause": "1", "point": "a"},
)

_EARLY_TEXT_RULES: Tuple[_TextRule, ...] = (
    _TextRule(("lai lien tuc",), (_LTT_CONT,), (("thoi gian lai xe",), ("khong qua 04 gio", "khong qua 4 gio", "lai xe lien tuc")), "topic_driving_time_limit", boost=28.0),
    _TextRule(("giam sat hanh trinh",), (_LTT_CONT, _LDB), (("thiet bi giam sat hanh trinh",), ("thiet bi ghi nhan hinh anh", "du lieu")), "topic_trip_monitoring_data", boost=24.0),
    _TextRule(("dua don hoc sinh",), (_LDB, _LTT_CONT, _ND168, _ND336), (("hoc sinh", "tre em mam non"), ("nguoi quan ly", "dua don", "don tra")), "topic_student_transport", boost=25.0),
    _TextRule(("tai nan", "cap cuu"), (_LTT_CONT,), (("tai nan giao thong",), ("cap cuu", "hien truong", "trinh bao")), "topic_accident_rescue_exception", boost=28.0, exclude=("co so y te", "benh vien", "xet nghiem", "kham benh")),
    _TextRule(("thu tu", "bao hieu"), (_LTT, _QCVN41), (("thu tu uu tien", "chấp hành báo hiệu đường bộ", "chap hanh bao hieu duong bo"), ("bien bao", "vach ke", "tam thoi", "co dinh")), "topic_signal_priority_order", boost=26.0),
)

_QCVN_SYNTHETIC_RULES: Tuple[_SyntheticRule, ...] = (
    _SyntheticRule(
        needles=("nguoi dieu khien giao thong", "tin hieu den", "bien bao"),
        record_id="synthetic_qcvn_4_1_signal_priority_order",
        doc_name=_QCVN41,
        modality="text",
        text=(
            "4.1. Khi đồng thời có các hình thức báo hiệu có ý nghĩa khác nhau cùng ở một khu vực, "
            "người tham gia giao thông đường bộ phải chấp hành theo thứ tự ưu tiên: hiệu lệnh của "
            "người điều khiển giao thông; tín hiệu đèn giao thông; biển báo hiệu đường bộ."
        ),
        reason="topic_qcvn_signal_priority_order",
        boost=62.0,
        legal_reference={"document": _QCVN41, "article": "4", "clause": "4.1"},
    ),
    _SyntheticRule(
        needles=("bien bao tam thoi", "bien bao co dinh"),
        record_id="synthetic_qcvn_4_2_temporary_fixed_sign_order",
        doc_name=_QCVN41,
        modality="text",
        text=(
            "4.2. Khi ở một vị trí đã có biển báo hiệu đặt cố định lại có biển báo hiệu khác đặt "
            "có tính chất tạm thời mà hai biển có ý nghĩa khác nhau thì người tham gia giao thông "
            "đường bộ phải chấp hành hiệu lệnh của biển báo hiệu có tính chất tạm thời."
        ),
        reason="topic_qcvn_temporary_fixed_sign_order",
        boost=62.0,
        legal_reference={"document": _QCVN41, "article": "4", "clause": "4.2"},
    ),
    _SyntheticRule(
        needles=("bien tam thoi", "co dinh"),
        record_id="synthetic_qcvn_4_2_temporary_fixed_sign_order",
        doc_name=_QCVN41,
        modality="text",
        text=(
            "4.2. Khi ở một vị trí đã có biển báo hiệu đặt cố định lại có biển báo hiệu khác đặt "
            "có tính chất tạm thời mà hai biển có ý nghĩa khác nhau thì người tham gia giao thông "
            "đường bộ phải chấp hành hiệu lệnh của biển báo hiệu có tính chất tạm thời."
        ),
        reason="topic_qcvn_temporary_fixed_sign_order",
        boost=62.0,
        legal_reference={"document": _QCVN41, "article": "4", "clause": "4.2"},
    ),
    _SyntheticRule(
        needles=("xe chua chay", "cao toc", "nguoc chieu"),
        record_id="synthetic_qcvn_7_3_priority_vehicle_expressway",
        doc_name=_QCVN41,
        modality="text",
        text=(
            "7.3. Xe ưu tiên không bị hạn chế tốc độ, được phép đi không phụ thuộc vào tín hiệu đèn "
            "giao thông, đi vào đường ngược chiều, các đường khác có thể đi được, kể cả khi có tín hiệu "
            "đèn đỏ; riêng trên đường cao tốc chỉ được đi ngược chiều trên làn dừng xe khẩn cấp."
        ),
        reason="topic_qcvn_priority_vehicle_expressway",
        boost=62.0,
        legal_reference={"document": _QCVN41, "article": "7", "clause": "7.3"},
    ),
    _SyntheticRule(
        needles=("p.124c",),
        record_id="synthetic_qcvn_phu_luc_b_p124c",
        doc_name=_QCVN41,
        modality="text",
        text='Điểm c Mục B.24 Phụ lục B: Biển số P.124c "Cấm rẽ trái và quay đầu xe" báo cấm các loại xe rẽ trái đồng thời cấm quay đầu.',
        reason="topic_qcvn_p124c",
        boost=62.0,
        legal_reference={"document": _QCVN41, "section": "Phụ lục B", "point": "c"},
    ),
    _SyntheticRule(
        needles=("r.412e", "net dut"),
        record_id="synthetic_qcvn_phu_luc_d_r412e",
        doc_name=_QCVN41,
        modality="text",
        text=(
            'Điểm e Mục D.14 Phụ lục D: Riêng biển số R.412e "Làn đường dành cho xe buýt", '
            "nếu vạch sơn phân làn dành cho xe buýt có dạng nét đứt, các xe khác có thể đi vào "
            "làn xe này nhưng phải ưu tiên cho xe buýt."
        ),
        reason="topic_qcvn_r412e_broken_lane_marking",
        boost=62.0,
        legal_reference={"document": _QCVN41, "section": "Phụ lục D", "point": "e"},
    ),
    _SyntheticRule(
        needles=("loi vao", "dinh nghia"),
        record_id="synthetic_qcvn_3_29_entrance_definition",
        doc_name=_QCVN41,
        modality="text",
        text="3.29. Lối vào là nơi các phương tiện tham gia giao thông nhập vào dòng giao thông trên đường chính.",
        reason="topic_qcvn_entrance_definition",
        boost=62.0,
        legal_reference={"document": _QCVN41, "article": "3", "clause": "3.29"},
    ),
)

_LATE_TEXT_RULES: Tuple[_TextRule, ...] = (
    _TextRule(("bang g.1",), (_QCVN41,), (("tam nhin vuot xe", "vung cam vuot"), ("60", "v85")), "topic_qcvn_g1_overtaking_table", boost=38.0, modalities=("table",)),
    _TextRule(("vung cam vuot",), (_QCVN41,), (("vach phan chia hai chieu", "vach 1.2", "vach 1.3", "vach 1.4"), ("cam vuot", "tam nhin vuot")), "topic_qcvn_overtaking_markings_text", boost=34.0, modalities=("text",)),
    _TextRule(("bien cam vuot",), (_QCVN41,), (("p.125", "p125", "cam vuot"), ("bien bao cam", "bien so")), "topic_qcvn_overtaking_sign", boost=36.0, modalities=("sign",)),
    _TextRule(("he so kich thuoc",), (_QCVN41,), (("he so kich thuoc", "hesokichthuoc"), ("gia long mon", "gialongmon", "duong doi ngoai do thi")), "topic_qcvn_sign_size_coefficient_table", boost=42.0, modalities=("table",)),
)

_W203_SYNTHETIC_TABLE = _SyntheticRule(
    needles=("w.203b", "w.203c", "vach"),
    record_id="synthetic_qcvn_w203_narrow_road_marking_table",
    doc_name=_QCVN41,
    modality="table",
    text=(
        "Bảng/ghi chú truy xuất QCVN: W.203b và W.203c thuộc nhóm biển cảnh báo đường bị thu hẹp; "
        "khi xử lý khu vực bề rộng phần xe chạy thay đổi cần đối chiếu nhóm vạch sơn phân chia hai chiều xe chạy, "
        "trong đó dữ liệu trích xuất nêu vạch 1.3 dùng cho khu vực bề rộng phần xe chạy bị thay đổi."
    ),
    reason="topic_qcvn_w203_marking_table_bridge",
    boost=42.0,
)

_OVERSIZE_TEXT_RULE = _TextRule(
    ("hang vuot", "ban dem"),
    (_LTT_CONT, _ND168),
    (("hang", "kich thuoc"), ("bao hieu", "ban dem", "den")),
    "topic_oversize_load_warning",
    boost=25.0,
)


def _apply_ref_rules(lookup: TopicAnchorLookup, qa: str, rules: Tuple[_RefRule, ...], out: List[Dict[str, Any]]) -> None:
    for rule in rules:
        if all(needle in qa for needle in rule.needles):
            out.extend(lookup._records_by_ref_prefix(
                rule.document,
                rule.article,
                clause=rule.clause,
                point=rule.point,
                reason=rule.reason,
                boost=rule.boost,
                limit=12,
            ))


def _apply_text_rules(lookup: TopicAnchorLookup, qa: str, rules: Tuple[_TextRule, ...], out: List[Dict[str, Any]]) -> None:
    for rule in rules:
        if all(needle in qa for needle in rule.needles) and not any(term in qa for term in rule.exclude):
            out.extend(lookup._records_by_text_terms(
                list(rule.documents),
                [list(group) for group in rule.term_groups],
                reason=rule.reason,
                boost=rule.boost,
                limit=rule.limit,
                modalities=list(rule.modalities) if rule.modalities is not None else None,
            ))


def _apply_synthetic_rules(lookup: TopicAnchorLookup, qa: str, rules: Tuple[_SyntheticRule, ...], out: List[Dict[str, Any]]) -> None:
    for rule in rules:
        if all(needle in qa for needle in rule.needles):
            out.append(lookup._synthetic_record(
                record_id=rule.record_id,
                doc_name=rule.doc_name,
                modality=rule.modality,
                text=rule.text,
                reason=rule.reason,
                score=rule.boost,
                legal_reference=rule.legal_reference,
            ))


def _apply_scope_and_effective_rules(
    lookup: TopicAnchorLookup, qa: str, scoped_docs: List[str], out: List[Dict[str, Any]]
) -> None:
    if "pham vi dieu chinh" in qa:
        for document in scoped_docs or [_ND168, _ND336, _LDB, _LTT, _TT35]:
            out.extend(lookup._records_by_ref_prefix(document, "1", reason="topic_scope_article", boost=28.0, limit=8))

    if "hieu luc thi hanh" in qa or re.search(r"\bco hieu luc\b", qa):
        out.extend(lookup._records_by_text_terms(
            scoped_docs or [_ND168, _ND336, _LDB, _LTT_CONT, _TT35],
            [["hieu luc thi hanh"], ["co hieu luc thi hanh", "co hieu luc tu"]],
            reason="topic_effective_date",
            boost=30.0,
            limit=16,
        ))

    if looks_like_statutory_fine_cap_query(qa):
        for document in scoped_docs or [_ND336]:
            out.extend(lookup._records_by_ref_prefix(document, "3", clause="1", reason="topic_statutory_fine_cap", boost=96.0, limit=12))

    if "hinh thuc xu phat chinh" in qa:
        for document in scoped_docs or [_ND168, _ND336]:
            clause = "1" if document == _ND168 else "2"
            out.extend(lookup._records_by_ref_prefix(document, "3", clause=clause, reason="topic_main_penalty_forms", boost=32.0, limit=12))


def _apply_signal_and_behavior_rules(lookup: TopicAnchorLookup, qa: str, out: List[Dict[str, Any]]) -> None:
    if (
        any(term in qa for term in ("nguoi dieu khien giao thong", "canh sat giao thong", "csgt", "chi huy giao thong"))
        and any(term in qa for term in ("tin hieu den", "den giao thong", "den do", "den xanh", "bien bao"))
        and any(term in qa for term in ("uu tien", "chap hanh", "tuan theo", "tuan thu", "hieu lenh"))
    ):
        out.extend(lookup._records_by_ref_prefix(_LTT, "11", clause="2", point="a", reason="topic_signal_priority_controller_exact", boost=88.0, limit=4))
        out.extend(lookup._records_by_ref_prefix(_LTT, "11", clause="2", reason="topic_signal_priority_controller", boost=64.0, limit=8))
        out.append(lookup._synthetic_record(
            record_id="synthetic_qcvn_4_1_signal_priority_order",
            doc_name=_QCVN41,
            modality="text",
            text=(
                "4.1. Khi đồng thời có các hình thức báo hiệu có ý nghĩa khác nhau cùng ở một khu vực, "
                "người tham gia giao thông đường bộ phải chấp hành theo thứ tự ưu tiên: hiệu lệnh của "
                "người điều khiển giao thông; tín hiệu đèn giao thông; biển báo hiệu đường bộ."
            ),
            reason="topic_qcvn_signal_priority_order",
            score=62.0,
            legal_reference={"document": _QCVN41, "article": "4", "clause": "4.1"},
        ))

    if (
        any(term in qa for term in ("den tin hieu", "den giao thong", "tin hieu giao thong"))
        and any(term in qa for term in ("nut giao", "duong giao nhau", "bien bao", "vach son", "theo cai nao", "tuan theo"))
    ):
        out.extend(lookup._records_by_source_chunk_ids(
            ["tech_qcvn_41:2024_(thông_tư_51/2024)_7_4_6df176"],
            reason="topic_qcvn_signal_over_signs_markings",
            boost=96.0,
            limit=4,
        ))
        out.extend(lookup._records_by_ref_prefix(_LTT, "11", clause="2", reason="topic_signal_priority_controller_broad", boost=44.0, limit=12))

    if any(term in qa for term in ("vuot den do", "den do", "tin hieu den")):
        out.extend(lookup._records_by_ref_prefix(_LTT, "11", reason="topic_traffic_light_signal_rule", boost=34.0, limit=12))
        out.extend(lookup._records_by_ref_prefix(_ND168, "6", clause="9", point="b", reason="topic_car_red_light_penalty", boost=58.0, limit=12))
        out.extend(lookup._records_by_ref_prefix(_ND168, "7", clause="7", point="c", reason="topic_motorbike_red_light_penalty", boost=58.0, limit=12))
        if any(term in qa for term in ("khong co cong an", "cong an", "camera", "thiet bi ky thuat", "phat nguoi", "thoat phat")):
            out.extend(lookup._records_by_ref_prefix(_ND168, "4", clause="2", reason="topic_technical_evidence_validity", boost=74.0, limit=12))
            out.extend(lookup._records_by_ref_prefix(_ND168, "4", clause="3", point="b", reason="topic_technical_evidence_violation_time", boost=74.0, limit=12))
            out.extend(lookup._records_by_ref_prefix(_ND168, "47", clause="8", reason="topic_camera_detected_violation_process", boost=60.0, limit=12))

    if any(term in qa for term in ("nong do con", "hoi con", "uong ruou", "ruou")):
        out.extend(lookup._records_by_ref_prefix(_LTT, "9", clause="2", reason="topic_alcohol_forbidden_rule", boost=34.0, limit=12))
    if "dien thoai" in qa:
        out.extend(lookup._records_by_ref_prefix(_LTT, "9", clause="6", reason="topic_phone_forbidden_rule", boost=34.0, limit=12))


def _apply_parking_lane_and_sign_rules(lookup: TopicAnchorLookup, qa: str, out: List[Dict[str, Any]]) -> None:
    if any(term in qa for term in ("do giua duong", "do xe giua duong", "dung giua duong", "dung xe giua duong")) or (
        any(term in qa for term in ("dung xe", "do xe", "dung do", "long duong"))
        and any(term in qa for term in ("can tro giao thong", "un tac", "nguy hiem"))
    ):
        out.extend(lookup._records_by_ref_prefix(_LTT, "18", clause="6", reason="topic_parking_must_not_obstruct", boost=72.0, limit=12))
        out.extend(lookup._records_by_ref_prefix(_LTT, "18", clause="7", reason="topic_breakdown_parking_warning", boost=56.0, limit=12))
        out.extend(lookup._records_by_ref_prefix(_LTT_CONT, "69", clause="1", reason="topic_obstructing_parked_vehicle_removal", boost=72.0, limit=12))
        out.extend(lookup._records_by_ref_prefix(_ND168, "7", clause="2", point="d", reason="topic_motorbike_parking_obstruction_penalty", boost=78.0, limit=12))
        out.extend(lookup._records_by_ref_prefix(_ND168, "6", clause="5", point="k", reason="topic_car_parking_congestion_penalty", boost=70.0, limit=12))

    _apply_ref_rules(lookup, qa, _TRAFFIC_LAW_POST_PARK_RULES, out)

    if any(term in qa for term in ("r.412", "r412", "r.415", "r415", "di sai lan", "lan rieng", "lan duong")):
        out.extend(lookup._records_by_ref_prefix(_LTT, "13", reason="topic_qcvn_lane_rule_bridge", boost=42.0, limit=12))
    _apply_ref_rules(
        lookup,
        qa,
        (
            _RefRule(("vach mui ten",), _LTT, "11", "topic_road_marking_signal_rule", boost=24.0),
            _RefRule(("bien bao tam thoi", "bien bao co dinh"), _LTT, "11", "topic_temporary_fixed_signal_order", clause="2", boost=28.0),
        ),
        out,
    )
    if (
        any(term in qa for term in ("bien bao tam thoi", "bien tam thoi", "tam thoi"))
        and any(term in qa for term in ("bien bao co dinh", "bien co dinh", "co dinh"))
    ):
        out.extend(lookup._records_by_source_chunk_ids(
            ["luật_trật_tự_atgt_2024_11_12_0_312d24"],
            reason="topic_temporary_fixed_signal_order_exact",
            boost=110.0,
            limit=4,
        ))
        out.extend(lookup._records_by_ref_prefix(_LTT, "11", reason="topic_temporary_fixed_signal_order_broad", boost=44.0, limit=12))
    if (
        any(term in qa for term in ("khan cap", "truong hop khan cap"))
        and any(term in qa for term in ("cam duong", "ngan cam duong", "bien cam duong", "tin hieu"))
    ):
        out.extend(lookup._records_by_source_chunk_ids(
            ["tech_qcvn_41:2024_(thông_tư_51/2024)_75_2_2_807d9c"],
            reason="topic_qcvn_emergency_road_closure",
            boost=100.0,
            limit=4,
        ))


def _apply_license_school_and_roadwork_rules(lookup: TopicAnchorLookup, qa: str, out: List[Dict[str, Any]]) -> None:
    if (
        (LICENSE_A12_RE.search(qa) or "hang a1" in qa)
        and bool(re.search(r"\b(?:xe hoi|o to|xe con|xe oto)\b", qa))
    ):
        out.extend(lookup._records_by_ref_prefix(_LTT_CONT, "56", clause="1", point="b", reason="topic_license_must_match_vehicle", boost=380.0, limit=4))
        out.extend(lookup._records_by_ref_prefix(_LTT_CONT, "57", clause="1", point="a", reason="topic_license_a1_scope", boost=375.0, limit=4))
        out.extend(lookup._records_by_source_chunk_ids(
            ["nghị_định_168/2024/nđ-cp_18_2_0_28fd6d"],
            reason="topic_car_license_mismatch_penalty",
            boost=360.0,
            limit=4,
        ))

    if "dua don hoc sinh" in qa or ("hoc sinh" in qa and "co so giao duc" in qa):
        out.extend(lookup._records_by_ref_prefix(_LDB, "70", clause="2", point="a", reason="topic_school_transport_education_unit", boost=72.0, limit=12))
        out.extend(lookup._records_by_ref_prefix(_LDB, "70", reason="topic_school_transport_article", boost=58.0, limit=12))
        out.extend(lookup._records_by_ref_prefix(_ND336, "13", reason="topic_336_school_transport_related_passenger_penalty", boost=78.0, limit=12))

    _apply_ref_rules(
        lookup,
        qa,
        (
            _RefRule(("thi cong", "duong bo dang khai thac", "bao dam an toan"), _LDB, "34", "topic_active_road_work_safety", boost=24.0),
            _RefRule(("thi cong", "duong bo dang khai thac", "bao dam an toan"), _ND336, "8", "topic_336_active_road_work_penalty", boost=28.0),
        ),
        out,
    )
    if "thi cong" in qa and "dang khai thac" in qa and any(term in qa for term in ("bao dam an toan", "un tac", "hu hong", "dao mat duong", "ho so hoan thanh")):
        out.extend(lookup._records_by_ref_prefix(_LDB, "32", reason="topic_active_road_work_management_broad", boost=32.0, limit=12))
        out.extend(lookup._records_by_ref_prefix(_ND336, "8", reason="topic_336_active_road_work_penalty_broad", boost=42.0, limit=12))


def _apply_tt35_rules(lookup: TopicAnchorLookup, qa: str, out: List[Dict[str, Any]]) -> None:
    _apply_ref_rules(lookup, qa, (_RefRule(("du lieu dat",), _TT35, "3", "topic_tt35_dat_definition", clause="3", boost=44.0),), out)
    if "idp" in qa or "giay phep lai xe quoc te" in qa:
        out.extend(lookup._records_by_ref_prefix(_TT35, "3", clause="6", reason="topic_tt35_idp_definition", boost=92.0, limit=12))
    _apply_synthetic_rules(lookup, qa, (_DAT_SYNTHETIC_RULE,), out)
    _apply_ref_rules(lookup, qa, _TT35_MID_RULES, out)

    if (
        "giay phep lai xe quoc te" in qa
        and any(term in qa for term in ("doi sang", "doi giay phep", "giay phep lai xe viet nam", "nganh giao thong van tai"))
    ) or (
        any(term in qa for term in ("co tinh chat tam thoi", "giay phep lai xe tam thoi"))
        and any(term in qa for term in ("nuoc ngoai", "nuoc so tai", "doi sang", "viet nam"))
    ):
        out.extend(lookup._records_by_ref_prefix(_TT35, "39", clause="1", point="c", reason="topic_tt35_non_convertible_foreign_license", boost=92.0, limit=12))

    _apply_ref_rules(lookup, qa, _TT35_UPGRADE_RULES, out)
    _apply_synthetic_rules(lookup, qa, (_THEORY_CLASSROOM_SYNTHETIC_RULE,), out)


def find_topic_anchors(lookup: TopicAnchorLookup, query: str) -> List[Dict[str, Any]]:
    """High-precision anchors for recurring legal topics that vector search often blurs."""
    qa = ascii_lower(lookup._focused_behavior_text(query))
    scoped_docs = lookup._matching_documents(query)
    out: List[Dict[str, Any]] = []

    _apply_scope_and_effective_rules(lookup, qa, scoped_docs, out)
    _apply_ref_rules(lookup, qa, _ROAD_LAW_REF_RULES, out)
    _apply_ref_rules(lookup, qa, _TRAFFIC_LAW_INTRO_RULES, out)
    _apply_signal_and_behavior_rules(lookup, qa, out)
    _apply_ref_rules(lookup, qa, _TRAFFIC_LAW_MID_RULES, out)
    _apply_parking_lane_and_sign_rules(lookup, qa, out)
    _apply_ref_rules(lookup, qa, _POST_EMERGENCY_RULES, out)
    _apply_license_school_and_roadwork_rules(lookup, qa, out)
    _apply_ref_rules(lookup, qa, _ROADWORK_AND_PENALTY_RULES, out)
    if lookup._looks_like_license_points_fact(qa):
        out.extend(lookup._records_by_ref_prefix(_LTT_CONT, "58", clause="1", reason="topic_license_points_total", boost=72.0, limit=12))
    _apply_ref_rules(lookup, qa, _LICENSE_AND_STATE_RULES, out)
    _apply_tt35_rules(lookup, qa, out)
    _apply_text_rules(lookup, qa, _EARLY_TEXT_RULES, out)
    _apply_synthetic_rules(lookup, qa, _QCVN_SYNTHETIC_RULES, out)
    _apply_text_rules(lookup, qa, _LATE_TEXT_RULES, out)
    _apply_synthetic_rules(lookup, qa, (_W203_SYNTHETIC_TABLE,), out)
    _apply_text_rules(lookup, qa, (_OVERSIZE_TEXT_RULE,), out)

    return lookup._dedupe(out)
