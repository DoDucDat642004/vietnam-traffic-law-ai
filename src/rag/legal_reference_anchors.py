"""Deterministic reference selection rules for normalized legal queries."""
from dataclasses import dataclass
import re
from typing import List, Tuple

from src.rag.query_classifiers import has_penalty_intent_terms

ReferenceAnchor = Tuple[str, str, str, str, str, float]

_ND168 = "Nghị định 168/2024/NĐ-CP"
_ND336 = "Nghị định 336/2025/NĐ-CP"
_LDB = "Luật Đường bộ 2024"
_LTT = "Luật Trật tự ATGT 2024"
_LTT_CONT = "Luật Trật tự ATGT 2024 (Tiếp)"
_TT35 = "Thông tư 35/2024/TT-BGTVT"
_QCVN41 = "QCVN 41:2024 (Thông tư 51/2024)"

_CAR_TERMS = ("o to", "xe o to", "xe hoi")
_MOTO_TERMS = ("mo to", "xe may", "gan may")


def _anchor(
    document: str,
    article: str,
    reason: str,
    clause: str = "",
    point: str = "",
    boost: float = 5.0,
) -> ReferenceAnchor:
    return (document, article, reason, clause, point, boost)


@dataclass(frozen=True)
class ReferenceRule:
    """Declarative match rule mapping normalized query terms to legal anchors."""

    any_groups: Tuple[Tuple[str, ...], ...] = ()
    all_terms: Tuple[str, ...] = ()
    anchors: Tuple[ReferenceAnchor, ...] = ()
    nested: Tuple["ReferenceRule", ...] = ()


REFERENCE_RULES: Tuple[ReferenceRule, ...] = (
    ReferenceRule(
        any_groups=(("chua du tuoi", "khong du tuoi", "duoi 18", "17 tuoi", "nguoi 17", "phan khoi lon"),),
        anchors=(
            _anchor(_LTT_CONT, "57", "known_ref_license_class", boost=16.0),
            _anchor(_LTT_CONT, "59", "known_ref_driver_age", clause="1", point="b", boost=34.0),
            _anchor(_LTT_CONT, "59", "known_ref_driver_age_clause", clause="1", boost=26.0),
        ),
        nested=(
            ReferenceRule(
                any_groups=(_CAR_TERMS,),
                anchors=(
                    _anchor(_ND168, "18", "known_ref_17yo_car_penalty", boost=32.0),
                    _anchor(_ND168, "32", "known_ref_owner_gives_vehicle_unqualified_driver", boost=12.0),
                ),
            ),
        ),
    ),
    ReferenceRule(
        any_groups=(("giao xe", "chu xe giao", "de nguoi khong du dieu kien", "chu phuong tien giao"),),
        anchors=(_anchor(_ND168, "32", "known_ref_owner_handover", boost=26.0),),
        nested=(
            ReferenceRule(
                any_groups=(_MOTO_TERMS,),
                anchors=(_anchor(_ND168, "32", "known_ref_owner_handover_motorbike", clause="10", boost=42.0),),
            ),
            ReferenceRule(
                any_groups=(_CAR_TERMS,),
                anchors=(_anchor(_ND168, "32", "known_ref_owner_handover_car", clause="14", point="i", boost=42.0),),
            ),
        ),
    ),
    ReferenceRule(
        any_groups=(("tu du 14 tuoi", "duoi 16 tuoi"),),
        anchors=(_anchor(_ND168, "18", "known_ref_underage_penalty", clause="1", boost=24.0),),
    ),
    ReferenceRule(
        any_groups=(("tu du 16 tuoi", "duoi 18 tuoi"), ("o to", "xe o to")),
        anchors=(
            _anchor(_ND168, "18", "known_ref_underage_car_penalty", clause="6", boost=24.0),
            _anchor(_ND168, "48", "known_ref_underage_car_amendment", clause="9", boost=22.0),
        ),
    ),
    ReferenceRule(
        any_groups=(("khong co giay phep lai xe", "khong co gplx", "khong co bang lai", "khong bang lai", "chua co bang lai"),),
        anchors=(
            _anchor(_ND168, "18", "known_ref_no_license_penalty", boost=22.0),
            _anchor(_ND168, "48", "known_ref_no_license_amendment", clause="9", boost=20.0),
        ),
    ),
    ReferenceRule(
        any_groups=(("het han su dung", "gplx het han", "giay phep lai xe het han", "giay phep lai xe da het han"),),
        anchors=(
            _anchor(_ND168, "18", "known_ref_expired_license_penalty", boost=22.0),
            _anchor(_ND168, "48", "known_ref_expired_license_amendment", clause="9", boost=20.0),
        ),
    ),
    ReferenceRule(
        any_groups=(("ma tuy", "chat ma tuy", "chat kich thich"), _CAR_TERMS),
        anchors=(_anchor(_ND168, "6", "known_ref_drug_car_penalty", clause="11", point="c", boost=26.0),),
    ),
    ReferenceRule(
        any_groups=(("vuot den do", "khong chap hanh hieu lenh cua den tin hieu", "den tin hieu"),),
        nested=(
            ReferenceRule(
                any_groups=(_CAR_TERMS,),
                anchors=(_anchor(_ND168, "6", "known_ref_red_light_car_penalty", clause="9", point="b", boost=30.0),),
            ),
            ReferenceRule(
                any_groups=(_MOTO_TERMS,),
                anchors=(_anchor(_ND168, "7", "known_ref_red_light_motorbike_penalty", clause="7", point="c", boost=30.0),),
            ),
        ),
    ),
    ReferenceRule(
        any_groups=(("nong do con", "hoi con", "say xin", "uong ruou"), _MOTO_TERMS),
        anchors=(
            _anchor(_ND168, "7", "known_ref_alcohol_motorbike_penalty_cl6a", clause="6", point="a", boost=28.0),
            _anchor(_ND168, "7", "known_ref_alcohol_motorbike_penalty_cl8b", clause="8", point="b", boost=28.0),
            _anchor(_ND168, "7", "known_ref_alcohol_motorbike_penalty_cl9d", clause="9", point="d", boost=26.0),
            _anchor(_ND168, "7", "known_ref_alcohol_motorbike_penalty_cl12c", clause="12", point="c", boost=20.0),
            _anchor(_ND168, "7", "known_ref_alcohol_motorbike_penalty_cl13", clause="13", boost=18.0),
        ),
    ),
    ReferenceRule(
        any_groups=(("nong do con", "hoi con", "say xin", "uong ruou"), _CAR_TERMS),
        anchors=(
            _anchor(_ND168, "6", "known_ref_alcohol_car_penalty_cl6c", clause="6", point="c", boost=28.0),
            _anchor(_ND168, "6", "known_ref_alcohol_car_penalty_cl9a", clause="9", point="a", boost=28.0),
            _anchor(_ND168, "6", "known_ref_alcohol_car_penalty_cl11a", clause="11", point="a", boost=26.0),
            _anchor(_ND168, "6", "known_ref_alcohol_car_penalty_cl16", clause="16", boost=18.0),
        ),
    ),
    ReferenceRule(
        any_groups=(("hang a1", "bang a1"), ("truoc 2025", "a1 cu", "cap truoc", "150", "175", "chuyen tiep")),
        anchors=(
            _anchor(_LTT_CONT, "57", "known_ref_license_a1_new", clause="1", point="a", boost=26.0),
            _anchor(_LTT_CONT, "89", "known_ref_license_a1_transitional", clause="2", point="a", boost=32.0),
            _anchor(_LTT_CONT, "89", "known_ref_license_a1_exchange", clause="3", point="a", boost=20.0),
        ),
    ),
    ReferenceRule(
        all_terms=("dien thoai",),
        any_groups=(_CAR_TERMS,),
        anchors=(_anchor(_ND168, "6", "known_ref_phone_car_penalty", clause="5", point="h", boost=30.0),),
    ),
    ReferenceRule(
        all_terms=("dien thoai",),
        any_groups=(_MOTO_TERMS,),
        anchors=(_anchor(_ND168, "7", "known_ref_phone_motorbike_penalty", clause="4", point="đ", boost=30.0),),
    ),
    ReferenceRule(
        all_terms=("cao toc",),
        any_groups=(("lui xe", "nguoc chieu", "quay dau"), _CAR_TERMS),
        anchors=(_anchor(_ND168, "6", "known_ref_car_reverse_wrong_way_expressway", clause="11", point="đ", boost=72.0),),
    ),
    ReferenceRule(
        all_terms=("mu bao hiem",),
        any_groups=(_MOTO_TERMS,),
        anchors=(_anchor(_ND168, "7", "known_ref_helmet_motorbike_penalty", clause="2", point="h", boost=30.0),),
    ),
    ReferenceRule(
        any_groups=(("cho theo tu 03", "cho theo 03", "cho theo 3 nguoi", "cho theo ba nguoi", "cho 3 nguoi", "cho ba nguoi"), _MOTO_TERMS),
        anchors=(_anchor(_ND168, "7", "known_ref_three_passengers_motorbike", clause="3", point="b", boost=26.0),),
    ),
    ReferenceRule(
        all_terms=("cao toc",),
        any_groups=(_MOTO_TERMS,),
        anchors=(_anchor(_ND168, "7", "known_ref_motorbike_expressway_penalty", clause="7", point="b", boost=30.0),),
    ),
    ReferenceRule(
        all_terms=("cao toc",),
        any_groups=(("nguoi di bo", "di bo"),),
        anchors=(_anchor(_ND168, "10", "known_ref_pedestrian_expressway_penalty", clause="2", point="a", boost=30.0),),
    ),
    ReferenceRule(
        all_terms=("vat nuoi", "keo xe"),
        anchors=(_anchor(_ND168, "11", "known_ref_animal_drawn_unattended", clause="1", point="e", boost=26.0),),
    ),
    ReferenceRule(
        all_terms=("duong bo",),
        any_groups=(("do rac", "chat phe thai", "phe thai"),),
        anchors=(_anchor(_ND168, "12", "known_ref_dumping_waste_road", clause="11", point="a", boost=26.0),),
    ),
    ReferenceRule(
        all_terms=("xep hang hoa", "vuot tai"),
        anchors=(_anchor(_ND168, "26", "known_ref_loading_overweight", boost=24.0),),
        nested=(
            ReferenceRule(
                any_groups=(("100%", "tren 100"),),
                anchors=(_anchor(_ND168, "26", "known_ref_loading_overweight_over_100", clause="5", boost=28.0),),
            ),
        ),
    ),
    ReferenceRule(
        all_terms=("mo cua xe",),
        any_groups=(_CAR_TERMS,),
        anchors=(_anchor(_ND168, "6", "known_ref_open_door_car_penalty", clause="1", point="q", boost=24.0),),
    ),
    ReferenceRule(
        any_groups=(("that day an toan", "day dai an toan"),),
        anchors=(_anchor(_LTT, "10", "known_ref_seatbelt_rule", clause="2", boost=34.0),),
    ),
    ReferenceRule(
        any_groups=(("den vang", "mau vang"), ("dung", "di tiep", "tin hieu")),
        anchors=(_anchor(_LTT, "11", "known_ref_yellow_light_rule", clause="4", point="b", boost=36.0),),
    ),
    ReferenceRule(
        any_groups=(("bang lai", "gplx", "giay phep lai xe"),),
        nested=(
            ReferenceRule(
                any_groups=(("bao nhieu diem", "quy diem", "co bao nhieu diem"),),
                anchors=(_anchor(_LTT_CONT, "58", "known_ref_license_point_quota", clause="1", boost=42.0),),
            ),
            ReferenceRule(
                all_terms=("phuc hoi",),
                any_groups=(("12 diem", "du 12 diem", "bao lau"),),
                anchors=(_anchor(_LTT_CONT, "58", "known_ref_license_point_restore", clause="2", boost=42.0),),
            ),
            ReferenceRule(
                any_groups=(("tru het diem", "het diem"),),
                anchors=(_anchor(_LTT_CONT, "58", "known_ref_license_point_exhausted", clause="3", boost=42.0),),
            ),
        ),
    ),
    ReferenceRule(
        any_groups=(("vuot den do", "tin hieu den", "nong do con", "hoi con", "say xin", "khong doi mu", "mu bao hiem", "nguoc chieu", "duong cam", "p102", "p.102"),),
        anchors=(_anchor(_ND168, "7", "known_ref_motorbike_penalty", boost=0.9),),
    ),
    ReferenceRule(
        any_groups=(("vi pham toc do", "qua toc", "chay qua toc", "vuot toc"),),
        anchors=(
            _anchor(_ND168, "6", "known_ref_speed_penalty_car", boost=2.5),
            _anchor(_ND168, "7", "known_ref_speed_penalty_motorbike", boost=2.5),
            _anchor(_ND168, "8", "known_ref_speed_penalty_specialized", boost=2.5),
        ),
    ),
    ReferenceRule(
        any_groups=(("tuoc quyen su dung", "tuoc giay phep", "tuoc gplx"), ("tru diem",), ("nhieu hanh vi", "cung luc", "uu tien ap dung")),
        anchors=(_anchor(_ND168, "5", "known_ref_168_concurrent_suspension_vs_points", clause="2", boost=64.0),),
    ),
    ReferenceRule(
        all_terms=("bien so xe",),
        any_groups=(("10.000.000", "12.000.000", "10 000 000", "12 000 000"),),
        anchors=(_anchor(_ND168, "31", "known_ref_plate_owner_penalty", clause="1", boost=22.0),),
    ),
    ReferenceRule(
        any_groups=(("khong dong cua", "cua len xuong", "cho nguoi tren mui", "tren mui xe", "kinh doanh van tai hanh khach"),),
        anchors=(_anchor(_ND168, "20", "known_ref_passenger_transport_penalty", boost=18.0),),
        nested=(
            ReferenceRule(
                any_groups=(("khong dong cua", "cua len xuong"),),
                anchors=(_anchor(_ND168, "20", "known_ref_passenger_door_penalty", clause="5", point="a", boost=24.0),),
            ),
            ReferenceRule(
                any_groups=(("cho nguoi tren mui", "tren mui xe"),),
                anchors=(_anchor(_ND168, "20", "known_ref_passenger_roof_penalty", clause="5", point="b", boost=24.0),),
            ),
        ),
    ),
    ReferenceRule(
        any_groups=(("trong tai", "qua tai", "vuot tai"),),
        anchors=(_anchor(_ND168, "21", "known_ref_overweight_penalty", boost=20.0),),
    ),
)

POST_OWNER_RULES: Tuple[ReferenceRule, ...] = (
    ReferenceRule(
        any_groups=(("hoa chat doc hai", "chat de chay", "chat de no", "hanh khach"),),
        anchors=(_anchor(_ND168, "33", "known_ref_passenger_goods_penalty", boost=20.0),),
    ),
    ReferenceRule(
        all_terms=("dua xe",),
        anchors=(
            _anchor(_ND168, "35", "known_ref_illegal_racing_penalty", clause="3", boost=24.0),
            _anchor(_ND168, "48", "known_ref_illegal_racing_extra", clause="13", boost=22.0),
        ),
    ),
    ReferenceRule(
        any_groups=(("tham tra vien an toan giao thong", "thiet bi nghe", "thiet bi nhin"),),
        anchors=(_anchor(_ND336, "7", "known_ref_336_training_device", clause="1", point="a", boost=26.0),),
    ),
    ReferenceRule(
        any_groups=(("lenh van chuyen", "khong xac nhan"),),
        anchors=(_anchor(_ND336, "12", "known_ref_336_transport_order", clause="4", point="d", boost=24.0),),
    ),
    ReferenceRule(
        all_terms=("ben xe", "xuat ben"),
        any_groups=(("thoi gian bieu do", "bieu do chay xe"),),
        anchors=(_anchor(_ND336, "12", "known_ref_336_wrong_departure_schedule", clause="4", point="đ", boost=26.0),),
    ),
    ReferenceRule(
        any_groups=(("nghi dinh 336", "336/2025", "336-2025"),),
        nested=(
            ReferenceRule(
                any_groups=(("tham tra an toan giao thong", "khong lap ho so tai lieu"),),
                anchors=(_anchor(_ND336, "7", "known_ref_336_audit_penalty", clause="2", point="g", boost=22.0),),
            ),
            ReferenceRule(
                any_groups=(("lenh van chuyen", "khong xac nhan"),),
                anchors=(_anchor(_ND336, "12", "known_ref_336_transport_order", clause="4", point="d", boost=22.0),),
            ),
            ReferenceRule(
                any_groups=(("chu tich uy ban nhan dan cap xa", "ubnd cap xa"),),
                anchors=(_anchor(_ND336, "17", "known_ref_336_commune_authority", clause="1", point="b", boost=24.0),),
            ),
        ),
    ),
    ReferenceRule(
        any_groups=(("luat duong bo", "35/2024/qh15", "35-2024-qh15"),),
        nested=(
            ReferenceRule(
                all_terms=("quoc lo",),
                anchors=(_anchor(_LDB, "8", "known_ref_national_road", clause="1", point="a", boost=20.0),),
            ),
            ReferenceRule(
                any_groups=(("bao hieu duong bo", "chu dau tu du an duong bo"),),
                anchors=(_anchor(_LDB, "23", "known_ref_road_sign_responsibility", boost=22.0),),
            ),
            ReferenceRule(
                any_groups=(("thuy loi", "cat ngang duong bo", "boi hoan"),),
                anchors=(
                    _anchor(_LDB, "34", "known_ref_crossing_compensation", clause="2", point="d", boost=22.0),
                    _anchor(_LDB, "34", "known_ref_crossing_compensation_parent", boost=24.0),
                ),
            ),
        ),
    ),
)

TT35_ANCHORS: Tuple[Tuple[Tuple[str, ...], str, str, str], ...] = (
    (("bao cao cong tac dao tao", "cuc duong bo"), "4", "1", "đ"),
    (("dan toc thieu so", "bao cao dang ky sat hach"), "6", "3", "d"),
    (("qua thoi han 01 nam", "hoan thanh khoa dao tao"), "7", "5", ""),
    (("khong ap dung", "doi tuong"), "2", "2", ""),
    (("phong hoc phap luat",), "8", "1", "a"),
    (("nang hang giay phep lai xe", "b len c1"), "8", "1", "a"),
    (("phong hoc ky thuat lai xe",), "9", "1", "b"),
    (("thoi gian lai xe an toan", "b len d1"), "14", "2", "a"),
    (("thoi gian lai xe an toan", "c len d"), "14", "2", "b"),
    (("nang hang", "d1", "d2", "ban sao bang cap"), "15", "2", "b"),
    (("sat hach hang a1", "bao nhieu bai"), "17", "2", "a"),
    (("bai sat hach thuc hanh", "hang b1"), "17", "2", "b"),
    (("phan mem mo phong", "tinh huong giao thong"), "17", "4", ""),
    (("be", "c1e", "ce", "d1e", "d2e", "de", "thuc hanh tren duong"), "17", "3", "b"),
    (("hoi dong sat hach", "thanh lap"), "19", "1", ""),
    (("hoi dong sat hach", "giai the"), "19", "1", "b"),
    (("so luong nguoi giam sat", "sat hach lai xe o to"), "24", "2", ""),
    (("can bo giam sat", "len xe sat hach"), "24", "4", "d"),
    (("ket qua sat hach ly thuyet", "bao luu"), "25", "1", "d"),
    (("hang b so tu dong", "khuyet tat"), "26", "2", "a"),
    (("dan toc thieu so", "khong biet doc"), "27", "2", ""),
    (("do tuoi", "du sat hach"), "28", "1", ""),
    (("bien ban tong hop ket qua", "luu tru"), "30", "5", "b"),
    (("quyet dinh cong nhan trung tuyen", "luu tru"), "30", "5", "a"),
    (("du lieu giam sat sat hach", "luu tru"), "30", "5", "c"),
    (("so quan ly giay phep lai xe",), "32", "1", ""),
    (("hang b so tu dong", "so san"), "32", "5", ""),
    (("trung tuyen", "cap giay phep lai xe"), "34", "1", "b"),
    (("chua thuc hien xong quyet dinh xu phat", "cap lai"), "35", "3", ""),
    (("qua han duoi 01 nam",), "36", "3", "a"),
    (("het han duoi 01 nam",), "36", "3", "a"),
    (("het han su dung duoi 01 nam",), "36", "3", "a"),
    (("ho so co sai sot",), "36", "3", "b"),
    (("doi giay phep lai xe", "thoi han"), "36", "3", "c"),
    (("giay phep lai xe quan su", "xuat ngu"), "37", "1", "a"),
    (("hang cx", "doi sang"), "37", "1", "b"),
    (("giay phep lai xe quan su", "giay kham suc khoe"), "37", "2", "c"),
    (("nguoi nuoc ngoai", "the cu tru"), "39", "1", "a"),
    (("giay phep lai xe quoc te", "doi sang"), "39", "1", "c"),
    (("giay phep lai xe quoc te", "co tinh chat tam thoi"), "39", "1", "c"),
    (("giay phep lai xe quoc gia", "co tinh chat tam thoi"), "39", "1", "c"),
    (("thu hoi gplx", "ra quyet dinh"), "40", "1", "a"),
    (("nop lai gplx", "thu hoi"), "40", "1", "b"),
    (("hang xe duoc phep dieu khien", "idp"), "42", "", ""),
    (("idp", "vat lieu"), "43", "1", ""),
    (("thoi han cap idp",), "43", "1", ""),
    (("idp", "tay xoa"), "43", "3", ""),
    (("idp", "rach nat"), "43", "3", ""),
    (("giay phep lai xe quoc te", "tay xoa"), "43", "3", ""),
    (("giay phep lai xe quoc te", "rach nat"), "43", "3", ""),
    (("idp", "lanh tho viet nam"), "44", "", ""),
    (("tong so gio", "xe may chuyen dung"), "46", "2", ""),
    (("ket qua kiem tra cap chung chi",), "48", "4", "b"),
    (("so cap chung chi", "luu tru"), "51", "3", "a"),
    (("chung chi boi duong", "cap sau"), "52", "", ""),
    (("du lieu dao tao", "luu tru"), "57", "1", ""),
    (("du lieu ve dao tao", "sat hach lai xe"), "57", "1", ""),
    (("du lieu he thong thong tin giay phep lai xe", "luu tru"), "57", "2", ""),
    (("du lieu ve giay phep lai xe", "thoi gian toi da"), "57", "3", ""),
    (("du lieu quan ly dat", "luu tru"), "61", "1", "c"),
    (("doi ngu sat hach vien", "tap huan"), "61", "2", "c"),
    (("cong khai lich sat hach",), "62", "2", "g"),
    (("hieu luc thi hanh",), "66", "1", ""),
    (("van ban de nghi xac minh", "nhan ho so"), "33", "2", ""),
)

TRAFFIC_LAW_ANCHORS: Tuple[Tuple[Tuple[str, ...], str, str, str, str], ...] = (
    (("pham vi dieu chinh",), _LTT, "1", "", ""),
    (("tai nan giao thong duong bo", "dinh nghia"), _LTT, "2", "12", ""),
    (("bien bao co dinh", "bien bao tam thoi"), _LTT, "11", "12", ""),
    (("bien bao nguy hiem",), _LTT, "11", "5", "b"),
    (("vach ke phan lan", "xe tho so"), _LTT, "13", "3", ""),
    (("vuot xe", "phia ben phai"), _LTT, "14", "2", ""),
    (("bien so xe", "co quan dang"), _LTT_CONT, "36", "2", "a"),
    (("nen mau vang", "chu va so mau den"), _LTT_CONT, "36", "2", "c"),
    (("bien so dinh danh", "chuyen quyen so huu"), _LTT_CONT, "36", "3", "b"),
    (("quy diem", "giay phep lai xe"), _LTT_CONT, "58", "1", ""),
    (("tin bao", "to giac"), _LTT_CONT, "66", "4", ""),
    (("quyen", "dung xe kiem tra"), _LTT_CONT, "72", "1", ""),
    (("dieu tra tai nan", "giu lai giay phep lai xe"), _LTT_CONT, "83", "2", "c"),
    (("bao cao so lieu", "nan nhan tai nan"), _LTT_CONT, "84", "3", ""),
    (("hieu luc", "ngay nao"), _LTT_CONT, "88", "1", ""),
    (("hang a2 cu", "doi sang"), _LTT_CONT, "89", "3", "b"),
)

QCVN41_RULES: Tuple[ReferenceRule, ...] = (
    ReferenceRule(
        any_groups=(("qcvn 41", "thong tu 51", "51/2024"),),
        nested=(
            ReferenceRule(
                all_terms=("tam nhin vuot xe an toan",),
                anchors=(_anchor(_QCVN41, "3.23", "known_ref_qcvn_overtaking_sight", boost=22.0),),
            ),
            ReferenceRule(
                all_terms=("tieu phan quang dang mui ten",),
                anchors=(
                    _anchor(_QCVN41, "56.3", "known_ref_qcvn_arrow_delineator_parent", boost=22.0),
                    _anchor(_QCVN41, "56.3.3", "known_ref_qcvn_arrow_delineator", boost=22.0),
                ),
            ),
        ),
    ),
)


def _rule_matches(qa: str, rule: ReferenceRule) -> bool:
    if rule.all_terms and not all(term in qa for term in rule.all_terms):
        return False
    return all(any(term in qa for term in group) for group in rule.any_groups)


def _collect_rules(qa: str, rules: Tuple[ReferenceRule, ...], specs: List[ReferenceAnchor]) -> None:
    for rule in rules:
        if not _rule_matches(qa, rule):
            continue
        specs.extend(rule.anchors)
        if rule.nested:
            _collect_rules(qa, rule.nested, specs)


def _collect_owner_modification_rules(qa: str, specs: List[ReferenceAnchor]) -> None:
    sound_light = "anh sang" in qa or (
        "thiet bi am thanh" in qa
        and any(term in qa for term in ("lap dat", "tren xe", "chu xe", "chu phuong tien", "gay mat trat tu"))
    )
    shape_change = (
        any(term in qa for term in ("tu y", "thay doi", "cai tao"))
        and any(term in qa for term in ("khung", "hinh dang", "kich thuoc"))
        and any(term in qa for term in ("xe", "phuong tien", "o to", "mo to", "gan may"))
    )
    if not (sound_light or shape_change):
        return
    specs.append(_anchor(_ND168, "32", "known_ref_vehicle_owner_penalty", boost=18.0))
    if sound_light:
        specs.append(_anchor(_ND168, "32", "known_ref_sound_light_owner_penalty", clause="3", boost=24.0))
    if shape_change:
        specs.append(_anchor(_ND168, "32", "known_ref_vehicle_shape_change_penalty", clause="16", point="c", boost=24.0))


def _collect_scoped_document_anchors(qa: str, specs: List[ReferenceAnchor]) -> None:
    tt35_scope = any(term in qa for term in ("thong tu 35", "35/2024/tt-bgtvt", "35-2024-tt-bgtvt"))
    for needles, article, clause, point in TT35_ANCHORS:
        if all(needle in qa for needle in needles) and (tt35_scope or needles != ("hieu luc thi hanh",)):
            specs.append(_anchor(_TT35, article, "known_ref_tt35_topic", clause=clause, point=point, boost=22.0))

    if any(term in qa for term in ("luat trat tu", "36/2024/qh15", "36-2024-qh15")):
        for needles, document, article, clause, point in TRAFFIC_LAW_ANCHORS:
            if all(needle in qa for needle in needles):
                specs.append(_anchor(document, article, "known_ref_traffic_law_topic", clause=clause, point=point, boost=22.0))


def _collect_accident_rules(qa: str, specs: List[ReferenceAnchor]) -> None:
    if not any(term in qa for term in ("gay tai nan", "tai nan giao thong", "tai nan cho nguoi khac", "hien truong tai nan")):
        return
    if any(term in qa for term in ("nghiem cam", "hanh vi bi cam", "co so y te", "benh vien", "xet nghiem", "kham benh")):
        return
    asks_responsibility = any(
        term in qa for term in ("trach nhiem", "hien truong", "nghia vu", "co mat", "thay tai nan", "dau tien")
    )
    asks_penalty = has_penalty_intent_terms(qa, include_amount=True)
    if asks_penalty and not asks_responsibility:
        if any(term in qa for term in _CAR_TERMS):
            specs.append(_anchor(_ND168, "6", "known_ref_car_accident_penalty", clause="10", boost=36.0))
            specs.append(_anchor(_ND168, "6", "known_ref_car_accident_points", clause="16", boost=22.0))
            if "mo cua xe" in qa:
                specs.append(_anchor(_ND168, "6", "known_ref_car_open_door_accident", clause="10", point="b", boost=40.0))
        if any(term in qa for term in _MOTO_TERMS):
            specs.append(_anchor(_ND168, "7", "known_ref_moto_accident_penalty", clause="10", boost=36.0))
            specs.append(_anchor(_ND168, "7", "known_ref_moto_accident_points", clause="13", boost=22.0))
        specs.append(_anchor(_LTT_CONT, "80", "known_ref_accident_responsibility", boost=8.0))
        return
    specs.append(_anchor(_LTT_CONT, "80", "known_ref_accident_responsibility", boost=38.0))
    if any(term in qa for term in ("co mat", "hien truong", "thay tai nan")):
        specs.append(_anchor(_LTT_CONT, "80", "known_ref_accident_witness_responsibility", clause="2", boost=42.0))


def _collect_age_and_owner_rules(qa: str, specs: List[ReferenceAnchor]) -> None:
    minor_ages = [int(raw) for raw in re.findall(r"\b(1[0-7])\s*tuoi\b", qa)]
    is_14_to_16 = any(14 <= age < 16 for age in minor_ages) or any(term in qa for term in ("tu du 14 tuoi", "duoi 16 tuoi"))
    is_16_to_18 = any(16 <= age < 18 for age in minor_ages) or any(term in qa for term in ("tu du 16 tuoi", "duoi 18 tuoi", "chua du 18"))
    has_generic_underage = any(term in qa for term in ("chua du tuoi", "khong du tuoi"))

    if is_14_to_16 or (has_generic_underage and "gan may" in qa):
        specs.append(_anchor(_LTT_CONT, "59", "known_ref_driver_age_moped", clause="1", point="a", boost=38.0))
        specs.append(_anchor(_LTT_CONT, "59", "known_ref_driver_age_clause", clause="1", boost=30.0))
        specs.append(_anchor(_ND168, "18", "known_ref_underage_14_16_penalty", clause="1", boost=40.0))
    elif is_16_to_18:
        specs.append(_anchor(_LTT_CONT, "59", "known_ref_driver_age", clause="1", point="b", boost=34.0))
        if any(term in qa for term in _CAR_TERMS):
            specs.append(_anchor(_ND168, "18", "known_ref_underage_car_penalty", clause="6", boost=36.0))
        elif any(term in qa for term in _MOTO_TERMS):
            specs.append(_anchor(_ND168, "18", "known_ref_underage_moto_penalty", clause="4", boost=34.0))

    colloquial_owner = (
        any(term in qa for term in ("dung ten xe", "chu xe", "chu phuong tien", "cua bo", "cua me"))
        and (
            bool(minor_ages)
            or has_generic_underage
            or any(term in qa for term in ("phat lay", "khong co bang", "chua co bang", "khong co gplx", "khong du dieu kien"))
        )
    )
    if colloquial_owner:
        specs.append(_anchor(_ND168, "32", "known_ref_owner_handover", boost=26.0))
        if any(term in qa for term in _MOTO_TERMS):
            specs.append(_anchor(_ND168, "32", "known_ref_owner_handover_motorbike", clause="10", boost=42.0))
        if any(term in qa for term in _CAR_TERMS):
            specs.append(_anchor(_ND168, "32", "known_ref_owner_handover_car", clause="14", point="i", boost=42.0))


def _collect_continuous_driving_rules(qa: str, specs: List[ReferenceAnchor]) -> None:
    if not (
        any(term in qa for term in ("lai xe lien tuc", "lai lien tuc", "chay mot mach"))
        and any(term in qa for term in ("tieng", "gio"))
    ):
        return
    specs.append(_anchor(_LTT_CONT, "64", "known_ref_continuous_driving_limit", clause="1", boost=38.0))
    if has_penalty_intent_terms(qa, include_amount=True):
        specs.append(_anchor(_ND168, "21", "known_ref_continuous_driving_driver_penalty", clause="5", point="b", boost=44.0))
        specs.append(_anchor(_ND168, "21", "known_ref_continuous_driving_driver_clause", clause="5", boost=32.0))


_LICENSE_CLASS_TO_POINT: Tuple[Tuple[str, str], ...] = (
    ("a1", "a"),
    ("a", "b"),
    ("b1", "c"),
    ("b", "d"),
    ("c1", "đ"),
    ("c", "e"),
    ("d1", "g"),
    ("d2", "h"),
    ("d", "i"),
    ("be", "k"),
    ("c1e", "l"),
    ("ce", "m"),
    ("d1e", "n"),
    ("d2e", "o"),
    ("de", "p"),
)
_LICENSE_CLASS_POINT_MAP = dict(_LICENSE_CLASS_TO_POINT)
_LICENSE_CLASS_RE = re.compile(r"\bhang\s+(a1|b1|c1e|c1|d1e|d2e|d1|d2|be|ce|de|a|b|c|d)\b")


def _collect_license_class_definition_rules(qa: str, specs: List[ReferenceAnchor]) -> None:
    """Resolve statutory Art. 57 Clause 1 definitions when higher classes cross-reference lower ones."""
    if not any(term in qa for term in ("giay phep lai xe", "gplx", "bang lai")):
        return
    if not any(
        term in qa
        for term in ("cho phep dieu khien", "duoc dieu khien", "duoc lai", "cap cho", "loai xe nao", "loai phuong tien nao")
    ):
        return
    if any(
        term in qa
        for term in (
            "sat hach",
            "dao tao",
            "nang hang",
            "thoi han",
            "truoc 2025",
            "cap truoc",
            "doi sang",
            "do tuoi",
            "bao nhieu tuoi",
            "chuyen tiep",
            "phat",
            "xu phat",
        )
    ):
        return
    for match in _LICENSE_CLASS_RE.finditer(qa):
        point = _LICENSE_CLASS_POINT_MAP.get(match.group(1))
        if point:
            specs.append(_anchor(_LTT_CONT, "57", f"known_ref_license_class_def_{match.group(1)}", clause="1", point=point, boost=34.0))


def known_reference_specs(qa: str) -> List[ReferenceAnchor]:
    """Return deterministic legal reference anchors matching normalized query text."""
    specs: List[ReferenceAnchor] = []
    _collect_rules(qa, REFERENCE_RULES, specs)
    _collect_license_class_definition_rules(qa, specs)
    _collect_age_and_owner_rules(qa, specs)
    _collect_continuous_driving_rules(qa, specs)
    _collect_accident_rules(qa, specs)
    _collect_owner_modification_rules(qa, specs)
    _collect_rules(qa, POST_OWNER_RULES, specs)
    _collect_scoped_document_anchors(qa, specs)
    _collect_rules(qa, QCVN41_RULES, specs)
    return specs
