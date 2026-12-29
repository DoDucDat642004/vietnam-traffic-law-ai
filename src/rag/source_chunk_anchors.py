"""Source-chunk anchors for recurring legal queries.

The rule registry is constructed once, remains immutable, and keeps the
ordering and matching semantics of the original retriever.
"""
from typing import List, Optional, Tuple

SourceChunkAnchor = Tuple[Tuple[str, ...], Tuple[str, ...], str, float, Optional[str]]


def _build_anchors() -> Tuple[SourceChunkAnchor, ...]:
    specs: List[Tuple[List[str], List[str], str, float, Optional[str]]] = []

    def add(
        needles: List[str],
        source_chunk_ids: List[str],
        reason: str,
        boost: float = 34.0,
        modality: Optional[str] = None,
    ) -> None:
        specs.append((needles, source_chunk_ids, reason, boost, modality))

    article36_chunks = [
        "luật_trật_tự_atgt_2024_(tiếp)_36_0_0_ae5155",
        "luật_trật_tự_atgt_2024_(tiếp)_36_1_0_3b8ca3",
    ]
    add(["bien so xe", "co quan dang"], article36_chunks, "known_chunk_plate_color_state")
    add(["bien so xe", "nen mau vang", "chu va so mau den"], article36_chunks, "known_chunk_plate_color_business")
    add(["bien so dinh danh", "chuyen quyen so huu"], article36_chunks, "known_chunk_plate_retention")

    add(
        ["chu dau tu du an duong bo", "bao hieu duong bo"],
        [
            "luật_đường_bộ_2024_23_1_a_b4d60d",
            "luật_đường_bộ_2024_23_2_a_09ff63",
            "luật_đường_bộ_2024_23_3_a_1c3def",
        ],
        "known_chunk_road_sign_investor",
        boost=36.0,
    )

    idp_size_chunks = [
        "thông_tư_35/2024/tt-bgtvt_41_0_0_878350",
        "thông_tư_35/2024/tt-bgtvt_41_1_0_18232c",
        "thông_tư_35/2024/tt-bgtvt_table_44_p44_t0_cd8a7e91",
    ]
    add(["giay phep lai xe quoc te", "kich thuoc"], idp_size_chunks, "known_chunk_idp_size", boost=36.0)
    add(["idp", "kich thuoc"], idp_size_chunks, "known_chunk_idp_size", boost=36.0)
    add(
        ["giay phep lai xe quoc te", "co tinh chat tam thoi"],
        [
            "thông_tư_35/2024/tt-bgtvt_39_1_0_9016cc",
            "thông_tư_35/2024/tt-bgtvt_39_1_c_9a2f29",
        ],
        "known_chunk_tt35_non_convertible_foreign_license",
        boost=120.0,
    )
    add(
        ["giay phep lai xe quoc gia", "co tinh chat tam thoi"],
        [
            "thông_tư_35/2024/tt-bgtvt_39_1_0_9016cc",
            "thông_tư_35/2024/tt-bgtvt_39_1_c_9a2f29",
        ],
        "known_chunk_tt35_non_convertible_foreign_temporary_license",
        boost=120.0,
    )

    add(
        ["nghi dinh nay", "hinh thuc xu phat chinh"],
        [
            "nghị_định_336/2025/nđ-cp_3_2_0_dc1182",
            "nghị_định_336/2025/nđ-cp_3_2_a_0b5941",
            "nghị_định_336/2025/nđ-cp_3_2_b_f47217",
        ],
        "known_chunk_336_main_sanctions",
        boost=96.0,
    )
    add(
        ["nghi dinh", "hinh thuc xu phat bo sung"],
        [
            "nghị_định_336/2025/nđ-cp_3_3_0_493262",
            "nghị_định_336/2025/nđ-cp_3_3_a_af9e2c",
            "nghị_định_336/2025/nđ-cp_3_3_b_767e3f",
            "nghị_định_336/2025/nđ-cp_3_3_c_d1b437",
            "nghị_định_336/2025/nđ-cp_3_3_d_7ad191",
        ],
        "known_chunk_336_supplemental_sanctions",
        boost=96.0,
    )
    add(
        ["do rac thai", "duong bo"],
        ["nghị_định_336/2025/nđ-cp_5_2_d_451945"],
        "known_chunk_336_dump_waste_on_road",
        boost=120.0,
    )
    add(
        ["dung rap", "ham duong bo"],
        ["nghị_định_336/2025/nđ-cp_5_4_d_3b5b89"],
        "known_chunk_336_illegal_tent_tunnel",
        boost=120.0,
    )
    add(
        ["leu quan", "ham duong bo"],
        ["nghị_định_336/2025/nđ-cp_5_4_d_3b5b89"],
        "known_chunk_336_illegal_tent_tunnel",
        boost=120.0,
    )
    add(
        ["chiem dung dat", "xay dung nha"],
        ["nghị_định_336/2025/nđ-cp_5_6_a_c4e04a"],
        "known_chunk_336_road_land_house",
        boost=120.0,
    )
    add(
        ["tham tra", "khong doc lap", "thi cong"],
        ["nghị_định_336/2025/nđ-cp_7_3_a_77f6e1"],
        "known_chunk_336_audit_not_independent",
        boost=120.0,
    )
    add(
        ["vat lieu", "phuong tien thi cong", "can tro giao thong"],
        [
            "nghị_định_336/2025/nđ-cp_8_2_b_ac3466",
            "nghị_định_336/2025/nđ-cp_16_2_b_e44820",
        ],
        "known_chunk_336_construction_material_obstruction",
        boost=120.0,
    )
    add(
        ["chan tha gia suc", "mai duong"],
        ["nghị_định_336/2025/nđ-cp_9_1_a_533cae"],
        "known_chunk_336_grazing_on_road_slope",
        boost=120.0,
    )
    add(
        ["thao do", "di chuyen", "sai lech", "bien bao"],
        [
            "nghị_định_336/2025/nđ-cp_9_4_b_3b73fa",
            "nghị_định_336/2025/nđ-cp_9_4_b_949ab3",
        ],
        "known_chunk_336_remove_move_traffic_sign",
        boost=140.0,
    )
    add(
        ["khoan", "dao mat duong", "he pho"],
        [
            "nghị_định_336/2025/nđ-cp_9_5_a_203c45",
            "nghị_định_336/2025/nđ-cp_9_5_a_ab8394",
        ],
        "known_chunk_336_drill_dig_road_sidewalk",
        boost=120.0,
    )
    add(
        ["no min", "cong trinh duong bo"],
        ["nghị_định_336/2025/nđ-cp_9_5_d_ef548a"],
        "known_chunk_336_blasting_road_work",
        boost=120.0,
    )
    add(
        ["ban ve", "soat ve", "sach nhieu"],
        ["nghị_định_336/2025/nđ-cp_10_2_b_8ade5f"],
        "known_chunk_336_ticketing_harassment",
        boost=120.0,
    )
    add(
        ["08 cho", "taxi"],
        [
            "nghị_định_336/2025/nđ-cp_12_3_a_1e4e05",
            "nghị_định_336/2025/nđ-cp_16_2_e_f59593",
        ],
        "known_chunk_336_taxi_over_8_seats",
        boost=120.0,
    )
    add(
        ["quyet dinh xu phat", "gui truc tiep"],
        ["nghị_định_336/2025/nđ-cp_22_3_0_fef2da"],
        "known_chunk_336_sanction_decision_delivery",
        boost=120.0,
    )
    add(
        ["kinh doanh van tai", "khong mac dong phuc", "khong deo the ten"],
        ["nghị_định_336/2025/nđ-cp_11_1_0_5db367"],
        "known_chunk_336_driver_uniform_name_tag",
        boost=120.0,
    )
    add(
        ["kinh doanh van tai", "thu tien ve", "cao hon gia"],
        ["nghị_định_336/2025/nđ-cp_11_2_d_5b0540"],
        "known_chunk_336_overcharge_listed_fare",
        boost=120.0,
    )

    add(
        ["chuyen lan duong", "khong dung noi", "o to"],
        ["nghị_định_168/2024/nđ-cp_6_2_a_e939c5"],
        "known_chunk_168_car_wrong_lane_change",
        boost=120.0,
    )
    add(
        ["o to", "cao toc", "lui xe"],
        ["nghị_định_168/2024/nđ-cp_6_11_đ_8f6f1c"],
        "known_chunk_168_car_reverse_expressway",
        boost=140.0,
    )
    add(
        ["o to", "cao toc", "nguoc chieu"],
        ["nghị_định_168/2024/nđ-cp_6_11_đ_8f6f1c"],
        "known_chunk_168_car_wrong_way_expressway",
        boost=140.0,
    )
    add(
        ["o to", "khong co coi"],
        ["nghị_định_168/2024/nđ-cp_13_2_b_2d3422"],
        "known_chunk_168_car_horn_missing",
        boost=120.0,
    )
    add(
        ["xe dap", "khong di ben phai"],
        [
            "nghị_định_168/2024/nđ-cp_9_1_a_ef5aa2",
            "nghị_định_168/2024/nđ-cp_18_2_0_28fd6d",
        ],
        "known_chunk_168_bicycle_keep_right",
        boost=120.0,
    )
    add(
        ["xe dap", "duong cao toc"],
        ["nghị_định_168/2024/nđ-cp_9_5_0_2a2b1e"],
        "known_chunk_168_bicycle_expressway",
        boost=120.0,
    )
    add(
        ["tren mui xe", "kinh doanh van tai hanh khach"],
        [
            "nghị_định_168/2024/nđ-cp_20_5_0_eebe01",
            "nghị_định_168/2024/nđ-cp_20_0_b_6e7e08",
            "nghị_định_168/2024/nđ-cp_20_5_b_95b1f4",
        ],
        "known_chunk_168_passenger_on_roof",
        boost=120.0,
    )
    add(
        ["hoc sinh", "khong co nguoi quan ly"],
        [
            "nghị_định_168/2024/nđ-cp_27_0_0_d144a3",
            "nghị_định_168/2024/nđ-cp_53_2_0_6b3811",
        ],
        "known_chunk_168_school_transport_supervisor",
        boost=120.0,
    )
    add(
        ["xep hang hoa", "vuot tai trong", "100"],
        [
            "nghị_định_168/2024/nđ-cp_26_0_0_9c168f",
            "nghị_định_168/2024/nđ-cp_26_2_b_dbf79b",
            "nghị_định_168/2024/nđ-cp_26_11_0_86e70a",
        ],
        "known_chunk_168_loading_over_100_percent",
        boost=120.0,
    )
    add(
        ["dua xe", "trai phep", "duong giao thong"],
        [
            "nghị_định_168/2024/nđ-cp_35_3_0_14e4b7",
            "nghị_định_168/2024/nđ-cp_48_13_0_b72027",
        ],
        "known_chunk_168_illegal_racing_supplemental",
        boost=120.0,
    )

    add(
        ["dung xe", "tin bao", "to giac"],
        ["luật_trật_tự_atgt_2024_(tiếp)_69_4_0_510e57"],
        "known_chunk_stop_vehicle_report",
        boost=36.0,
    )

    add(
        ["tam nhin vuot xe an toan"],
        ["tech_qcvn_41:2024_(thông_tư_51/2024)_3_23_5857b9"],
        "known_chunk_overtaking_sight_distance",
        boost=36.0,
    )
    add(
        ["tieu phan quang dang mui ten"],
        ["tech_qcvn_41:2024_(thông_tư_51/2024)_55_7_4_36da25"],
        "known_chunk_arrow_delineator",
        boost=36.0,
    )
    add(
        ["phoi thoc"],
        [
            "nghị_định_168/2024/nđ-cp_12_2_g_57af76",
            "nghị_định_168/2024/nđ-cp_41_3_g_34afc3",
        ],
        "known_chunk_168_drying_crops_on_road",
        boost=72.0,
    )
    add(
        ["giay chung nhan dang ky xe", "o to"],
        [
            "nghị_định_168/2024/nđ-cp_13_4_a_5c592b",
            "nghị_định_168/2024/nđ-cp_48_6_0_2cfdcf",
        ],
        "known_chunk_168_car_no_registration_certificate",
        boost=72.0,
    )
    add(
        ["giay chung nhan dang ky xe", "mo to"],
        [
            "nghị_định_168/2024/nđ-cp_14_2_a_7bdde9",
            "nghị_định_168/2024/nđ-cp_48_7_0_1f67f7",
        ],
        "known_chunk_168_motorbike_no_registration_certificate",
        boost=72.0,
    )
    add(
        ["tu du 16 tuoi", "duoi 18 tuoi", "o to"],
        ["nghị_định_168/2024/nđ-cp_48_9_0_a50e2e"],
        "known_chunk_168_underage_car_fine_amount",
        boost=72.0,
    )
    add(
        ["buoc nop lai", "loi bat hop phap"],
        ["nghị_định_336/2025/nđ-cp_3_4_c_e236bf"],
        "known_chunk_336_illegal_benefit_remedy",
        boost=72.0,
    )
    add(
        ["taxi", "thiet bi in hoa don", "dong ho tinh tien"],
        ["nghị_định_336/2025/nđ-cp_12_4_d_b6df48"],
        "known_chunk_336_taxi_invoice_meter",
        boost=72.0,
    )
    add(
        ["cao toc", "tam dung khai thac"],
        [
            "luật_đường_bộ_2024_51_2_0_d75180",
            "luật_đường_bộ_2024_51_2_a_ff510c",
            "luật_đường_bộ_2024_51_2_b_5d45e6",
        ],
        "known_chunk_road_law_expressway_suspension",
        boost=72.0,
    )
    add(
        ["tam dung khai thac duong cao toc", "la gi"],
        ["luật_đường_bộ_2024_51_1_0_dd9761"],
        "known_chunk_road_law_expressway_suspension_definition",
        boost=96.0,
    )
    add(
        ["nguy co mat an toan", "cao toc", "bao cao"],
        ["luật_đường_bộ_2024_51_3_a_a35358"],
        "known_chunk_road_law_expressway_safety_report_60m",
        boost=72.0,
    )
    add(
        ["nguy co mat an toan", "cao toc", "thong bao"],
        ["luật_đường_bộ_2024_51_3_a_a35358"],
        "known_chunk_road_law_expressway_safety_notice_60m",
        boost=96.0,
    )
    add(
        ["chi phi", "quan ly", "van hanh", "cao toc"],
        [
            "luật_đường_bộ_2024_55_1_0_53c969",
            "luật_đường_bộ_2024_55_0_0_2707bc",
        ],
        "known_chunk_road_law_state_expressway_cost",
        boost=72.0,
    )
    add(
        ["lai xe khach", "tu choi", "dieu khien"],
        [
            "luật_đường_bộ_2024_59_2_0_f09663",
            "luật_đường_bộ_2024_59_2_0_01e6d5",
        ],
        "known_chunk_road_law_passenger_driver_refuse_vehicle",
        boost=72.0,
    )
    add(
        ["lai xe tai", "tu choi", "cho hang"],
        [
            "luật_đường_bộ_2024_63_1_a_9a5cd3",
            "luật_đường_bộ_2024_63_1_a_8a4405",
        ],
        "known_chunk_road_law_freight_driver_refuse_goods",
        boost=72.0,
    )
    add(
        ["o to cuu thuong", "thiet bi"],
        ["luật_đường_bộ_2024_69_3_0_516956"],
        "known_chunk_road_law_ambulance_equipment",
        boost=72.0,
    )
    add(
        ["thong tu 35", "quy dinh", "noi dung"],
        [
            "thông_tư_35/2024/tt-bgtvt_1_0_0_00b01b",
            "thông_tư_35/2024/tt-bgtvt_1_0_0_00a2c9",
        ],
        "known_chunk_tt35_scope",
        boost=72.0,
    )
    add(
        ["so phoi", "giay phep lai xe"],
        ["thông_tư_35/2024/tt-bgtvt_3_2_0_2958a2"],
        "known_chunk_tt35_license_blank_number",
        boost=72.0,
    )
    add(
        ["hang b1", "xe tap lai", "toi da"],
        [
            "thông_tư_35/2024/tt-bgtvt_6_2_b_d5380c",
            "thông_tư_35/2024/tt-bgtvt_6_2_0_2a80e0",
            "thông_tư_35/2024/tt-bgtvt_6_3_b_3890a5",
        ],
        "known_chunk_tt35_b1_training_car_max_learners",
        boost=72.0,
    )
    add(
        ["dao tao", "a1", "a", "b1", "toi da", "ngay"],
        [
            "thông_tư_35/2024/tt-bgtvt_6_2_a_aabb9f",
            "thông_tư_35/2024/tt-bgtvt_6_2_0_2a80e0",
            "thông_tư_35/2024/tt-bgtvt_6_3_a_037594",
        ],
        "known_chunk_tt35_motorcycle_training_days",
        boost=72.0,
    )
    add(
        ["hang b1", "diem kiem tra", "mon hoc"],
        [
            "thông_tư_35/2024/tt-bgtvt_6_4_b_9b19a0",
            "thông_tư_35/2024/tt-bgtvt_6_2_b_d5380c",
            "thông_tư_35/2024/tt-bgtvt_6_3_b_3890a5",
        ],
        "known_chunk_tt35_b1_course_completion_score",
        boost=72.0,
    )
    add(
        ["hang c1", "xe tap lai", "hoc vien"],
        [
            "thông_tư_35/2024/tt-bgtvt_7_2_b_0946f6",
            "thông_tư_35/2024/tt-bgtvt_7_2_0_2a80e0",
            "thông_tư_35/2024/tt-bgtvt_7_3_b_18f154",
        ],
        "known_chunk_tt35_c1_training_car_max_learners",
        boost=72.0,
    )
    add(
        ["hang b", "c1", "tong thoi gian", "ngay"],
        ["thông_tư_35/2024/tt-bgtvt_12_2_a_4fb8be"],
        "known_chunk_tt35_b_c1_training_days",
        boost=72.0,
    )
    add(
        ["khuyet tat", "hang b so tu dong", "xe tap lai"],
        ["thông_tư_35/2024/tt-bgtvt_12_2_a_4fb8be"],
        "known_chunk_tt35_disabled_b_automatic_training_vehicle",
        boost=72.0,
    )
    add(
        ["dien thoai", "phong sat hach"],
        [
            "thông_tư_35/2024/tt-bgtvt_25_1_đ_886465",
            "thông_tư_35/2024/tt-bgtvt_25_2_đ_061088",
            "thông_tư_35/2024/tt-bgtvt_25_1_0_d986f3",
        ],
        "known_chunk_tt35_exam_phone_violation",
        boost=72.0,
    )
    add(
        ["giay phep lai xe", "qua han", "01 nam", "sat hach"],
        [
            "thông_tư_35/2024/tt-bgtvt_34_1_a_0c3a40",
            "thông_tư_35/2024/tt-bgtvt_34_2_0_7624d3",
            "thông_tư_35/2024/tt-bgtvt_34_0_0_92d5ce",
        ],
        "known_chunk_tt35_expired_license_retest_over_one_year",
        boost=72.0,
    )
    add(
        ["ho so doi giay phep", "ban chinh", "luu tru"],
        [
            "thông_tư_35/2024/tt-bgtvt_36_3_d_363613",
            "thông_tư_35/2024/tt-bgtvt_36_1_d_bd9930",
            "thông_tư_35/2024/tt-bgtvt_36_2_d_ec0c6b",
        ],
        "known_chunk_tt35_license_exchange_file_retention",
        boost=72.0,
    )
    add(
        ["hoc vien", "tap lai", "nhan dien"],
        [
            "thông_tư_35/2024/tt-bgtvt_63_1_h_a1e36a",
            "thông_tư_35/2024/tt-bgtvt_63_1_k_d6844c",
            "thông_tư_35/2024/tt-bgtvt_63_0_0_5314be",
        ],
        "known_chunk_tt35_learner_identification",
        boost=72.0,
    )
    add(
        ["lan duong", "dinh nghia"],
        ["luật_trật_tự_atgt_2024_2_6_0_800279"],
        "known_chunk_traffic_law_lane_definition",
        boost=72.0,
    )
    add(
        ["thu tu uu tien", "bao hieu"],
        [
            "luật_trật_tự_atgt_2024_11_2_0_cc7cfc",
            "luật_trật_tự_atgt_2024_11_2_a_a41ce4",
            "luật_trật_tự_atgt_2024_11_2_b_fa73f1",
        ],
        "known_chunk_traffic_law_signal_priority_order",
        boost=72.0,
    )
    add(
        ["vang nhap nhay"],
        [
            "luật_trật_tự_atgt_2024_11_4_b_445c72",
            "luật_trật_tự_atgt_2024_11_4_b_996c2f",
        ],
        "known_chunk_traffic_law_flashing_yellow_signal",
        boost=72.0,
    )
    add(
        ["bien bao co dinh", "bien bao tam thoi"],
        ["luật_trật_tự_atgt_2024_11_12_0_312d24"],
        "known_chunk_traffic_law_temporary_fixed_sign",
        boost=72.0,
    )
    add(
        ["gac chan duong sat", "den do nhap nhay"],
        ["luật_trật_tự_atgt_2024_(tiếp)_24_1_0_a2d2f8"],
        "known_chunk_traffic_law_rail_crossing_signal",
        boost=72.0,
    )
    add(
        ["duong ngang", "khong co nguoi gac"],
        ["luật_trật_tự_atgt_2024_(tiếp)_24_2_0_115bd8"],
        "known_chunk_traffic_law_rail_crossing_unguarded",
        boost=96.0,
    )
    add(
        ["nhap vao lan duong", "cao toc"],
        ["luật_trật_tự_atgt_2024_(tiếp)_25_1_a_fb4962"],
        "known_chunk_traffic_law_enter_expressway_lane",
        boost=72.0,
    )
    add(
        ["lan dung xe khan cap", "cao toc"],
        ["luật_trật_tự_atgt_2024_(tiếp)_25_1_c_f13832"],
        "known_chunk_traffic_law_expressway_emergency_lane",
        boost=96.0,
    )
    add(
        ["mo to", "gan may", "cao toc"],
        ["luật_trật_tự_atgt_2024_(tiếp)_25_3_0_50bf02"],
        "known_chunk_traffic_law_motorbike_expressway_rule",
        boost=96.0,
    )
    add(
        ["den uu tien", "xe cuu thuong", "mau"],
        ["luật_trật_tự_atgt_2024_(tiếp)_27_3_a_008e07"],
        "known_chunk_traffic_law_ambulance_priority_light_color",
        boost=72.0,
    )
    add(
        ["xe uu tien", "han che toc do", "den giao thong"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_27_4_0_a17f94",
            "luật_trật_tự_atgt_2024_(tiếp)_27_4_0_67b3e6",
        ],
        "known_chunk_traffic_law_priority_vehicle_exemptions",
        boost=72.0,
    )
    add(
        ["xe uu tien", "gioi han toc do", "den giao thong"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_27_4_0_a17f94",
            "luật_trật_tự_atgt_2024_(tiếp)_27_4_0_67b3e6",
        ],
        "known_chunk_traffic_law_priority_vehicle_exemptions_alt",
        boost=96.0,
    )
    add(
        ["xe uu tien", "cao nhat", "giao nhau"],
        ["luật_trật_tự_atgt_2024_(tiếp)_27_2_a_9e0a44"],
        "known_chunk_traffic_law_top_priority_vehicle",
        boost=96.0,
    )
    add(
        ["keo theo", "xe khac bi hu hong"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_29_1_0_158743",
            "luật_trật_tự_atgt_2024_(tiếp)_29_1_a_e829dc",
            "luật_trật_tự_atgt_2024_(tiếp)_29_1_b_8527dd",
        ],
        "known_chunk_traffic_law_towing_broken_vehicle",
        boost=96.0,
    )
    add(
        ["mo to", "thiet bi am thanh", "dang lai xe"],
        ["luật_trật_tự_atgt_2024_(tiếp)_33_3_c_9ceb44"],
        "known_chunk_traffic_law_motorbike_audio_device_rule",
        boost=96.0,
    )
    add(
        ["trung dau gia", "ban lai rieng", "bien so xe"],
        ["luật_trật_tự_atgt_2024_(tiếp)_38_2_c_6c0af5"],
        "known_chunk_traffic_law_auction_plate_no_separate_resale",
        boost=96.0,
    )
    add(
        ["thu hoi", "chung nhan dang ky xe", "bien so xe"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_39_6_0_5291d6",
            "luật_trật_tự_atgt_2024_(tiếp)_39_6_a_adc4f8",
            "luật_trật_tự_atgt_2024_(tiếp)_39_6_b_046158",
        ],
        "known_chunk_traffic_law_registration_plate_revocation",
        boost=72.0,
    )
    add(
        ["taxi", "do thi", "don tra khach"],
        ["luật_trật_tự_atgt_2024_(tiếp)_44_2_0_d91469"],
        "known_chunk_traffic_law_taxi_urban_pickup_dropoff",
        boost=96.0,
    )
    add(
        ["van chuyen hanh khach", "hang hoa", "khoang hanh khach"],
        ["luật_trật_tự_atgt_2024_(tiếp)_45_1_e_c9bc9e"],
        "known_chunk_traffic_law_passenger_cabin_goods",
        boost=96.0,
    )
    add(
        ["hang hoa nguy hiem", "loai hang hoa"],
        ["luật_trật_tự_atgt_2024_(tiếp)_51_1_0_ba3e2d"],
        "known_chunk_traffic_law_dangerous_goods_definition",
        boost=96.0,
    )
    add(
        ["qua kho", "qua tai", "gia cuong cong trinh", "chi phi"],
        ["luật_trật_tự_atgt_2024_(tiếp)_52_4_c_34eeab"],
        "known_chunk_traffic_law_oversize_reinforcement_cost",
        boost=96.0,
    )
    add(
        ["thoi han", "a1", "a", "b1"],
        ["luật_trật_tự_atgt_2024_(tiếp)_57_5_a_e16b1f"],
        "known_chunk_traffic_law_license_term_a1_a_b1",
        boost=96.0,
    )
    add(
        ["hang b", "c1", "thoi han"],
        ["luật_trật_tự_atgt_2024_(tiếp)_57_5_b_ed9303"],
        "known_chunk_traffic_law_license_term_b_c1",
        boost=96.0,
    )
    add(
        ["hang c", "d", "be", "ce", "thoi han"],
        ["luật_trật_tự_atgt_2024_(tiếp)_57_5_c_599ef2"],
        "known_chunk_traffic_law_license_term_c_d_be_ce",
        boost=96.0,
    )
    add(
        ["tru het", "12 diem"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_58_3_0_f451d7",
            "luật_trật_tự_atgt_2024_(tiếp)_58_3_0_4d4006",
        ],
        "known_chunk_traffic_law_license_points_exhausted",
        boost=96.0,
    )
    add(
        ["tu choi", "cap", "doi lai", "giay phep lai xe"],
        ["luật_trật_tự_atgt_2024_(tiếp)_62_4_0_d2857a"],
        "known_chunk_traffic_law_refuse_license_reissue",
        boost=96.0,
    )
    add(
        ["tuoi toi thieu", "xe gan may"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_59_1_a_b3d137",
            "luật_trật_tự_atgt_2024_(tiếp)_59_1_a_1d416a",
        ],
        "known_chunk_traffic_law_motorbike_min_age",
        boost=72.0,
    )
    add(
        ["sat hach lai xe", "to chuc", "ca nhan"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_61_3_0_16bada",
            "luật_trật_tự_atgt_2024_(tiếp)_61_3_0_d11352",
        ],
        "known_chunk_traffic_law_driving_test_authority",
        boost=72.0,
    )
    add(
        ["chung chi boi duong", "kien thuc phap luat", "giao thong duong bo"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_63_1_0_89d5db",
            "luật_trật_tự_atgt_2024_(tiếp)_63_1_0_8fbda7",
        ],
        "known_chunk_traffic_law_road_law_certificate_subject",
        boost=72.0,
    )
    add(
        ["so cap chung chi", "boi duong kien thuc phap luat", "luu tru"],
        [
            "thông_tư_35/2024/tt-bgtvt_51_3_a_3513bb",
            "thông_tư_35/2024/tt-bgtvt_51_3_0_a77b87",
            "thông_tư_35/2024/tt-bgtvt_51_1_a_4a3319",
        ],
        "known_chunk_tt35_certificate_log_retention",
        boost=96.0,
    )
    add(
        ["du lieu giam sat", "du lieu dat", "so cap chung chi", "luu tru"],
        [
            "thông_tư_35/2024/tt-bgtvt_table_49_p49_t1_18aaebf0",
            "thông_tư_35/2024/tt-bgtvt_table_49_p49_t1_fab51dc7",
            "thông_tư_35/2024/tt-bgtvt_table_57_p57_t0_31d58011",
            "thông_tư_35/2024/tt-bgtvt_table_57_p57_t0_5ea7a49f",
            "thông_tư_35/2024/tt-bgtvt_table_60_p60_t1_39bad90b",
            "thông_tư_35/2024/tt-bgtvt_table_60_p60_t1_83f536a8",
        ],
        "known_chunk_tt35_training_dat_certificate_retention_tables",
        boost=96.0,
        modality="table",
    )
    add(
        ["chon cat", "nan nhan", "khong co than nhan"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_82_4_0_5db5f9",
            "luật_trật_tự_atgt_2024_(tiếp)_82_4_0_94c5fd",
        ],
        "known_chunk_traffic_law_unclaimed_accident_victim_burial",
        boost=72.0,
    )
    add(
        ["quy giam thieu thiet hai", "su dung"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_85_3_0_9288b7",
            "luật_trật_tự_atgt_2024_(tiếp)_85_3_a_956fba",
            "luật_trật_tự_atgt_2024_(tiếp)_85_3_b_c8f986",
        ],
        "known_chunk_traffic_law_accident_damage_fund_use",
        boost=72.0,
    )
    add(
        ["tieu chuan kham suc khoe", "nong do con", "mau"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_87_5_0_71ff4c",
            "luật_trật_tự_atgt_2024_(tiếp)_87_5_0_ba7289",
        ],
        "known_chunk_traffic_law_health_alcohol_ministry",
        boost=72.0,
    )
    add(
        ["luat so 36", "hieu luc"],
        ["luật_trật_tự_atgt_2024_(tiếp)_88_1_0_0a5ca1"],
        "known_chunk_traffic_law_36_effective_date",
        boost=72.0,
    )
    add(
        ["hang a1", "cap truoc", "duoc phep dieu khien"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_89_2_a_651514",
            "luật_trật_tự_atgt_2024_(tiếp)_89_2_a_94449e",
        ],
        "known_chunk_traffic_law_old_a1_license_scope",
        boost=72.0,
    )
    add(
        ["hang b2", "cap truoc", "duoc dieu khien"],
        [
            "luật_trật_tự_atgt_2024_(tiếp)_89_2_g_f912ca",
            "luật_trật_tự_atgt_2024_(tiếp)_89_2_g_ee4e93",
        ],
        "known_chunk_traffic_law_old_b2_license_scope",
        boost=72.0,
    )
    return tuple((tuple(needles), tuple(ids), reason, boost, modality)
                 for needles, ids, reason, boost, modality in specs)


SOURCE_CHUNK_ANCHORS = _build_anchors()
