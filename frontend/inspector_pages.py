"""Diagnostic inspector, source explorer, and corpus status views for Traffic Law AI."""

from ui_helpers import (
    QUESTION_BANK,
    SUGGESTED_QUESTION_COUNT,
    document_source_for_reference,
    reference_label,
    Any,
    api_get,
    api_post,
    ascii_lower,
    html_escape,
    image_url,
    re,
    render_analysis,
    render_document_sources,
    render_graph_trace,
    render_header,
    render_html,
    source_catalog_payload,
    source_file_text,
    st,
)


def query_gaps(question: str, analysis: dict[str, Any] | None = None) -> list[str]:
    qa = ascii_lower(question)
    facets = set((analysis or {}).get("facets") or [])
    gaps: list[str] = [
        str(item).strip()
        for item in ((analysis or {}).get("missing_data_hints") or [])
        if str(item or "").strip()
    ]
    vehicle_terms = ["o to", "xe hoi", "xe con", "xe tai", "xe khach", "xe may", "mo to", "gan may", "may chuyen dung", "xe dap", "tho so"]
    if "out_of_scope" in facets:
        gaps.append("Câu hỏi hiện ngoài phạm vi dữ liệu luật giao thông đường bộ; hãy hỏi lại về quy tắc, xử phạt, biển báo, thủ tục hoặc điều luật giao thông.")
        return gaps
    if "aggregation" in facets and not any(term in qa for term in ["nghi dinh", "luat", "thong tu", "qcvn", "168", "336", "35/2024", "36/2024", "51/2024"]):
        gaps.append("Phạm vi thống kê: nên nêu rõ văn bản hoặc nhóm hành vi, ví dụ Nghị định 168/2024/NĐ-CP hoặc xử phạt quá tốc độ.")
    if "aggregation" in facets and any(term in qa for term in ["hay vi pham", "pho bien", "thuong gap"]):
        gaps.append("Hệ thống chỉ có dữ liệu văn bản pháp luật; nếu muốn 'hay vi phạm nhất' ngoài thực tế cần thêm dataset số vụ/biên bản xử phạt.")
    penalty_like = "penalty" in facets or any(term in qa for term in ["phat", "xu phat", "muc phat", "vi pham", "bi gi", "xu ly"])
    if penalty_like and not any(term in qa for term in vehicle_terms):
        gaps.append("Loại phương tiện: ô tô, mô tô/xe gắn máy, xe máy chuyên dùng, xe đạp/xe thô sơ.")
    if any(term in qa for term in ["toc do", "qua toc", "p127", "p.127"]) and not re.search(r"\d+(?:[.,]\d+)?\s*km/?h", qa):
        gaps.append("Tốc độ thực tế, tốc độ ghi trên biển/đoạn đường và bối cảnh đường ngoài đô thị/khu đông dân cư/cao tốc.")
    if any(term in qa for term in ["nong do con", "hoi con", "ruou bia", "say xin"]) and not re.search(r"\d+(?:[.,]\d+)?", qa):
        gaps.append("Ngưỡng nồng độ cồn trong máu hoặc hơi thở nếu muốn chốt đúng mức cao/thấp.")
    if any(term in qa for term in ["tai nan", "gay tai nan"]):
        gaps.append("Hậu quả tai nạn: thương tích, thiệt hại tài sản, có rời hiện trường hay cứu giúp người bị nạn không.")
    if ("sign" in facets or "bien" in qa) and not re.search(r"\b(?:dp|ie|p|w|r|i|s|e)\s*\\.?\s*\d{2,3}", qa):
        gaps.append("Mã biển báo hoặc ảnh biển báo rõ phần hình dạng, màu sắc, ký hiệu/chữ số.")
    deduped: list[str] = []
    seen = set()
    for gap in gaps:
        key = ascii_lower(gap)
        if key and key not in seen:
            seen.add(key)
            deduped.append(gap)
    return deduped


def render_gap_list(gaps: list[str]) -> None:
    if not gaps:
        st.success("Câu hỏi đã có đủ dữ kiện chính để truy vấn.")
        return
    items = "".join(f"<li>{html_escape(gap)}</li>" for gap in gaps)
    render_html(
        f"""
        <div class="gap-list">
            <div class="source-title">Dữ kiện nên bổ sung để câu trả lời chính xác hơn</div>
            <ul>{items}</ul>
        </div>
        """
    )


def render_query_inspector() -> None:
    render_header()
    render_html(
        """
        <div class="action-band">
            <div class="source-title">Kiểm tra truy vấn trước khi hỏi</div>
            <div class="small-note">
                Xem độ khó, các nhánh pháp lý sẽ được truy xuất và những dữ kiện còn thiếu trong câu hỏi.
            </div>
        </div>
        """
    )

    sample_options = [""] + list(st.session_state.get("suggested_questions") or QUESTION_BANK[:SUGGESTED_QUESTION_COUNT])
    selected_sample = st.selectbox("Câu hỏi mẫu", sample_options, format_func=lambda x: x if x else "Chọn câu hỏi mẫu...")
    if selected_sample:
        st.session_state.inspector_query = selected_sample

    question = st.text_area(
        "Câu hỏi cần kiểm tra",
        key="inspector_query",
        height=130,
        placeholder="Ví dụ: Biển P.127 là gì, chạy xe vi phạm thì bị phạt sao?",
    )

    col_a, col_b = st.columns([1, 1])
    analyze = col_a.button("Phân tích truy vấn", type="primary", use_container_width=True, disabled=not question.strip())
    send_to_chat = col_b.button("Đưa sang chat", use_container_width=True, disabled=not question.strip())

    if send_to_chat and question.strip():
        st.session_state.queued_question = question.strip()
        st.session_state.app_mode = "Trò chuyện AI"
        st.rerun()

    if not analyze:
        st.caption("Màn này không gọi sinh câu trả lời, chỉ kiểm tra kế hoạch truy vấn.")
        return

    try:
        response = api_post("/chat/analyze", data={"query": question.strip(), "history": "[]"}, timeout=20)
    except Exception as exc:
        st.error(f"Không thể kết nối backend: {exc}")
        return
    if response.status_code != 200:
        st.error(f"Lỗi backend: {response.text}")
        return

    payload = response.json()
    analysis = payload.get("analysis") or {}
    render_analysis(analysis, compact=False)
    render_gap_list(query_gaps(question, analysis))

    plan = analysis.get("plan") or {}
    slots = analysis.get("evidence_slots") or plan.get("subquestions") or []
    if slots:
        must_answer = sum(1 for slot in slots if slot.get("must_answer", True))
        st.metric("Nhánh bắt buộc trả lời", must_answer)
    with st.expander("JSON phân tích thô", expanded=False):
        st.json(payload)


def fetch_system_status() -> dict[str, Any] | None:
    try:
        response = api_get("/system/status", timeout=25)
    except Exception as exc:
        st.error(f"Không thể kết nối backend: {exc}")
        return None
    if response.status_code != 200:
        st.error(f"Lỗi backend: {response.text}")
        return None
    return response.json()


def render_source_result(result: dict[str, Any], idx: int) -> None:
    score = result.get("retrieval_score")
    score_text = f"score={score:.3f}" if isinstance(score, (int, float)) else ""
    ref = reference_label(result)
    document_source = document_source_for_reference(result)
    source_files = source_file_text(document_source)
    source_url = (document_source or {}).get("source_url") or ""
    meta_bits = [
        result.get("modality") or "text",
        f"tệp {source_files}" if source_files else "",
        f"trang {result.get('page_start')}-{result.get('page_end')}" if result.get("page_start") is not None else "",
        score_text,
    ]
    source_link = (
        f'<div class="small-note"><a href="{html_escape(source_url)}" target="_blank" rel="noopener noreferrer">Mở văn bản gốc</a></div>'
        if source_url else ""
    )
    render_html(
        f"""
        <div class="source-card">
            <div class="source-title">{idx}. {html_escape(ref)}</div>
            <div class="source-meta">{html_escape(" · ".join(bit for bit in meta_bits if bit))}</div>
            {source_link}
            <div class="small-note">{html_escape(result.get("excerpt") or "")}</div>
        </div>
        """
    )
    images = result.get("images") or []
    if images:
        with st.expander(f"Ảnh nguồn {idx}", expanded=False):
            cols = st.columns(3)
            for image_idx, path in enumerate(images[:6]):
                with cols[image_idx % 3]:
                    st.image(image_url(path), caption=path.rsplit("/", 1)[-1], use_container_width=True)


def render_source_explorer() -> None:
    render_header()
    render_html(
        """
        <div class="action-band">
            <div class="source-title">Nguồn pháp lý và graph</div>
            <div class="small-note">
                Lọc văn bản, tra cứu nguồn gốc và xem graph liên kết giữa điều/khoản/điểm, bảng, hình và citation.
            </div>
        </div>
        """
    )

    status = fetch_system_status()
    documents = [""] + [item.get("name", "") for item in (status or {}).get("documents", []) if item.get("name")]
    modalities = [""] + [item.get("name", "") for item in (status or {}).get("modalities", []) if item.get("name")]

    with st.expander("Danh mục tài liệu đang truy xuất", expanded=True):
        render_document_sources((status or {}).get("document_sources") or source_catalog_payload())

    with st.container(border=True):
        col_q, col_doc = st.columns([1.2, 1])
        query = col_q.text_input("Từ khóa nguồn", key="source_query", placeholder="Ví dụ: P.127, vượt quá tốc độ, nồng độ cồn...")
        document = col_doc.selectbox("Văn bản", documents, format_func=lambda x: x if x else "Tất cả văn bản")

        col_a, col_b, col_c, col_d = st.columns(4)
        article = col_a.text_input("Điều/Phụ lục", key="source_article", placeholder="6, 7, Phụ lục B")
        clause = col_b.text_input("Khoản", key="source_clause", placeholder="5")
        point = col_c.text_input("Điểm", key="source_point", placeholder="a")
        modality = col_d.selectbox("Loại nguồn", modalities, format_func=lambda x: x if x else "Tất cả loại")

        flag_cols = st.columns(5)
        has_penalty = flag_cols[0].checkbox("Có chế tài")
        has_sign = flag_cols[1].checkbox("Có biển báo")
        has_table = flag_cols[2].checkbox("Có bảng")
        has_procedure = flag_cols[3].checkbox("Có thủ tục")
        limit = flag_cols[4].slider("Số nguồn", min_value=5, max_value=80, value=30, step=5)

        if st.button("Tìm nguồn", type="primary", use_container_width=True):
            params = {
                "q": query,
                "document": document,
                "article": article,
                "clause": clause,
                "point": point,
                "modality": modality,
                "has_penalty": has_penalty,
                "has_sign": has_sign,
                "has_table": has_table,
                "has_procedure": has_procedure,
                "limit": limit,
            }
            try:
                response = api_get("/sources/search", params=params, timeout=45)
            except Exception as exc:
                st.error(f"Không thể tìm nguồn: {exc}")
            else:
                if response.status_code == 200:
                    st.session_state.source_search_results = response.json().get("results") or []
                    st.session_state.source_graph_trace = None
                else:
                    st.error(f"Lỗi backend: {response.text}")

    results = st.session_state.get("source_search_results") or []
    if results:
        st.subheader(f"Kết quả nguồn ({len(results)})")
        labels = [
            f"{idx + 1}. {reference_label(result)}"
            for idx, result in enumerate(results)
        ]
        selected_idx = st.selectbox("Nguồn để trace graph", range(len(results)), format_func=lambda idx: labels[idx])
        if st.button("Trace graph từ nguồn đang chọn", use_container_width=True):
            source_id = results[selected_idx].get("source_chunk_id") or ""
            try:
                response = api_get("/graph/trace", params={"source_chunk_ids": source_id, "depth": 4, "limit": 100}, timeout=45)
            except Exception as exc:
                st.error(f"Không thể trace graph: {exc}")
            else:
                if response.status_code == 200:
                    st.session_state.source_graph_trace = response.json().get("trace")
                else:
                    st.error(f"Lỗi backend: {response.text}")

        if st.session_state.get("source_graph_trace"):
            with st.expander("Trace graph từ nguồn", expanded=True):
                render_graph_trace(st.session_state.source_graph_trace)

        for idx, result in enumerate(results, start=1):
            render_source_result(result, idx)
    else:
        st.info("Chưa có kết quả. Nhập từ khóa hoặc bộ lọc rồi bấm tìm nguồn.")

    st.divider()
    st.subheader("Trace graph trực tiếp từ truy vấn")
    graph_query = st.text_input("Truy vấn graph", key="graph_query", placeholder="Ví dụ: P.127 vượt tốc độ ô tô xe máy")
    if st.button("Trace graph theo truy vấn", use_container_width=True, disabled=not graph_query.strip()):
        try:
            response = api_get("/graph/trace", params={"query": graph_query, "depth": 4, "limit": 100}, timeout=60)
        except Exception as exc:
            st.error(f"Không thể trace graph: {exc}")
        else:
            if response.status_code == 200:
                payload = response.json()
                render_graph_trace(payload.get("trace"))
            else:
                st.error(f"Lỗi backend: {response.text}")


def render_status_page() -> None:
    render_header()
    status = fetch_system_status()
    if not status:
        return

    graph = status.get("graph") or {}
    render_html(
        """
        <div class="action-band">
            <div class="source-title">Trạng thái dữ liệu và index</div>
            <div class="small-note">
                Theo dõi backend, vector store, graph store và độ phủ nguồn đã nạp.
            </div>
        </div>
        """
    )

    cols = st.columns(5)
    cols[0].metric("API", status.get("status", "unknown"))
    cols[1].metric("Records", status.get("vector_record_count", 0))
    cols[2].metric("Graph nodes", graph.get("node_count", 0))
    cols[3].metric("Graph edges", graph.get("edge_count", 0))
    cols[4].metric("RAG loaded", "Có" if status.get("rag_loaded") else "Chưa")

    qdrant_status = "đang dùng Qdrant" if status.get("using_qdrant") else "không dùng Qdrant"
    openvino_status = "đang dùng OpenVINO" if status.get("using_openvino") else "không dùng OpenVINO"
    st.caption(
        f"Vector backend: {status.get('vector_backend')} ({qdrant_status}) · "
        f"Graph backend: {status.get('graph_backend')} · Collection: {status.get('qdrant_collection')}"
    )
    st.caption(
        f"Embedding: {status.get('embedding_runtime') or status.get('embedding_backend')} ({openvino_status}) · "
        f"Model: {status.get('embedding_model')} · Dimension: {status.get('embedding_dimension')} · "
        f"OpenVINO dir: {status.get('openvino_model_dir')}"
    )
    if graph.get("path"):
        st.caption(f"Graph file: {graph.get('path')}")

    tab_docs, tab_graph, tab_raw = st.tabs(["Văn bản", "Graph", "JSON"])
    with tab_docs:
        st.subheader("Nguồn tài liệu")
        st.dataframe(status.get("document_sources") or source_catalog_payload(), use_container_width=True, hide_index=True)
        st.subheader("Độ phủ corpus")
        st.dataframe(status.get("documents") or [], use_container_width=True, hide_index=True)
        st.dataframe(status.get("modalities") or [], use_container_width=True, hide_index=True)
    with tab_graph:
        st.dataframe(graph.get("node_types") or [], use_container_width=True, hide_index=True)
        st.dataframe(graph.get("edge_types") or [], use_container_width=True, hide_index=True)
    with tab_raw:
        st.json(status)
