import json
import os
import random
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from asset_utils import image_source
from ui_content import PROCESSING_STEPS, QUESTION_BANK, SUGGESTED_QUESTION_COUNT
from src.rag.source_catalog import source_catalog_payload, source_info_for_document

API_URL = os.getenv("TRAFFIC_LAW_API_URL", "http://localhost:8002").rstrip("/")
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


SHOW_ADVANCED_TOOLS = env_bool("SHOW_ADVANCED_TOOLS", False)
SHOW_RETRIEVAL_DETAILS = env_bool("SHOW_RETRIEVAL_DETAILS", False)
ENABLE_PRE_ANALYSIS = env_bool("ENABLE_PRE_ANALYSIS", False)
CHAT_REQUEST_TIMEOUT_SECONDS = int(os.getenv("CHAT_REQUEST_TIMEOUT_SECONDS", "420"))


def ensure_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("queued_question", "")
    st.session_state.setdefault("app_mode", "Trò chuyện AI")
    st.session_state.setdefault("inspector_query", "")
    st.session_state.setdefault("saved_cases", [])
    st.session_state.setdefault("source_search_results", [])
    st.session_state.setdefault("source_graph_trace", None)
    if "suggested_questions" not in st.session_state:
        sample_size = min(SUGGESTED_QUESTION_COUNT, len(QUESTION_BANK))
        st.session_state.suggested_questions = random.sample(QUESTION_BANK, sample_size)


def api_post(path: str, *, data: dict[str, Any] | None = None, files: dict[str, Any] | None = None, timeout: int = 600) -> requests.Response:
    return requests.post(f"{API_URL}{path}", data=data or {}, files=files, timeout=timeout)


def api_get(path: str, *, params: dict[str, Any] | None = None, timeout: int = 600) -> requests.Response:
    return requests.get(f"{API_URL}{path}", params=params or {}, timeout=timeout)


def image_url(path: str) -> str:
    return image_source(path, api_url=API_URL, processed_dir=PROCESSED_DIR)


def html_escape(value: Any) -> str:
    text = str(value or "")
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def ascii_lower(value: str) -> str:
    normalized = unicodedata.normalize("NFD", value or "")
    without_marks = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    without_marks = without_marks.replace("đ", "d").replace("Đ", "D")
    return re.sub(r"\s+", " ", without_marks.lower()).strip()


def render_html(markup: str) -> None:
    compact_markup = "".join(line.strip() for line in markup.splitlines())
    st.markdown(compact_markup, unsafe_allow_html=True)


def source_file_text(source: dict[str, Any] | None) -> str:
    if not source:
        return ""
    files = source.get("raw_files") or source.get("processed_files") or []
    return ", ".join(str(item) for item in files if item)


def source_card_markup(source: dict[str, Any]) -> str:
    title = source.get("name") or "Văn bản pháp luật"
    number = source.get("document_number") or ""
    files = source_file_text(source)
    url = source.get("source_url") or ""
    note = source.get("note") or ""
    url_markup = (
        f' · <a href="{html_escape(url)}" target="_blank" rel="noopener noreferrer">Văn bản gốc</a>'
        if url else ""
    )
    note_markup = f'<div class="small-note">{html_escape(note)}</div>' if note else ""
    return f"""
        <div class="source-card">
            <div class="source-title">{html_escape(title)}</div>
            <div class="source-meta">{html_escape(number)} · Tệp: {html_escape(files)}{url_markup}</div>
            {note_markup}
        </div>
    """


def render_document_sources(sources: list[dict[str, Any]] | None = None, *, compact: bool = False) -> None:
    sources = sources or source_catalog_payload()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for source in sources:
        grouped.setdefault(str(source.get("group") or "Nguồn tài liệu"), []).append(source)
    for group, items in grouped.items():
        st.caption(group)
        for source in items[:3 if compact else len(items)]:
            render_html(source_card_markup(source))


def document_source_for_reference(ref: dict[str, Any]) -> dict[str, Any] | None:
    source = ref.get("document_source")
    if isinstance(source, dict) and source.get("name"):
        return source
    legal_ref = ref.get("legal_reference") or {}
    return source_info_for_document(ref.get("doc_name") or legal_ref.get("document"))


def render_header() -> None:
    render_html(
        """
        <div class="app-header">
            <div class="app-title">Trợ lý Luật Giao thông Việt Nam</div>
            <div class="app-subtitle">
                Hỏi về mức phạt, biển báo, giấy phép lái xe, thủ tục và tình huống giao thông đường bộ.
                Câu trả lời luôn kèm căn cứ để bạn tự đối chiếu.
            </div>
        </div>
        """
    )


def render_stepper(active_index: int, done_until: int = -1) -> None:
    rows = []
    for idx, (title, note) in enumerate(PROCESSING_STEPS):
        if idx <= done_until:
            cls = "step-row step-done"
            marker = "✓"
        elif idx == active_index:
            cls = "step-row step-active"
            marker = str(idx + 1)
        else:
            cls = "step-row step-wait"
            marker = str(idx + 1)
        rows.append(
            f"""
            <div class="{cls}">
                <div class="step-dot">{marker}</div>
                <div>
                    <div class="step-title">{html_escape(title)}</div>
                    <div class="step-note">{html_escape(note)}</div>
                </div>
            </div>
            """
        )
    render_html(f'<div class="stepper">{"".join(rows)}</div>')


def render_analysis(analysis: dict[str, Any] | None, *, compact: bool = False) -> None:
    if not analysis:
        return
    budget = analysis.get("retrieval_budget") or {}
    plan = analysis.get("plan") or {}
    slots = analysis.get("evidence_slots") or plan.get("subquestions") or []
    difficulty = analysis.get("difficulty_label") or analysis.get("difficulty") or "Không rõ"
    facets = ", ".join(analysis.get("facets") or []) or plan.get("intent") or "general"
    wait = analysis.get("max_wait_seconds") or "?"
    contexts = budget.get("max_contexts") or budget.get("top_k") or "?"
    images = budget.get("max_images") or "?"

    render_html(
        f"""
        <div class="info-grid">
            <div class="metric-card">
                <div class="metric-label">Độ khó</div>
                <div class="metric-value">{html_escape(difficulty)}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Nhánh xử lý</div>
                <div class="metric-value">{html_escape(facets)}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Ngân sách căn cứ</div>
                <div class="metric-value">{html_escape(contexts)} nguồn / {html_escape(images)} ảnh</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Thời gian dự kiến</div>
                <div class="metric-value">Tối đa {html_escape(wait)} giây</div>
            </div>
        </div>
        """
    )

    if compact or not slots:
        return

    with st.expander("Kế hoạch truy vấn tuần tự", expanded=True):
        for idx, slot in enumerate(slots[:12], start=1):
            facet = slot.get("facet") or "general"
            query = slot.get("query") or ""
            reason = slot.get("reason") or ""
            render_html(
                f"""
                <div class="source-card">
                    <div class="source-title">{idx}. {html_escape(facet)}</div>
                    <div class="source-meta">{html_escape(reason)}</div>
                    <div class="small-note">{html_escape(query)}</div>
                </div>
                """
            )


def render_reference_gallery(images: list[str], *, max_visible: int = 12) -> None:
    if not images:
        return
    with st.expander(f"Ảnh căn cứ từ văn bản gốc ({len(images)})", expanded=False):
        cols = st.columns(3)
        for idx, img_path in enumerate(images[:max_visible]):
            caption = img_path.rsplit("/", 1)[-1]
            with cols[idx % 3]:
                st.image(image_url(img_path), caption=caption, use_container_width=True)
        if len(images) > max_visible:
            st.caption(f"Còn {len(images) - max_visible} ảnh căn cứ khác.")


def reference_label(ref: dict[str, Any]) -> str:
    if ref.get("reference_text"):
        return str(ref["reference_text"])
    legal_ref = ref.get("legal_reference") or {}
    parts = []
    if legal_ref.get("point"):
        parts.append(f"Điểm {legal_ref.get('point')}")
    if legal_ref.get("clause"):
        parts.append(f"Khoản {legal_ref.get('clause')}")
    if legal_ref.get("article"):
        parts.append(f"Điều {legal_ref.get('article')}")
    if legal_ref.get("document"):
        parts.append(str(legal_ref.get("document")))
    return ", ".join(parts) or ref.get("source_chunk_id") or "Nguồn dữ liệu"


def render_references(references: list[dict[str, Any]]) -> None:
    if not references:
        return
    with st.expander(f"Căn cứ pháp lý ({len(references)})", expanded=True):
        for idx, ref in enumerate(references[:12], start=1):
            reasons = ", ".join(ref.get("retrieval_reasons") or [])
            score = ref.get("retrieval_score")
            score_text = f"score={score:.3f}" if isinstance(score, (int, float)) else ""
            images = ref.get("images") or ([ref.get("image")] if ref.get("image") else [])
            image_text = f"{len(images)} ảnh" if images else "không có ảnh"
            document_source = document_source_for_reference(ref)
            source_files = source_file_text(document_source)
            source_url = (document_source or {}).get("source_url") or ""
            detail_text = f"{ref.get('modality') or 'text'} · {image_text}"
            if source_files:
                detail_text = f"{detail_text} · tệp {source_files}"
            if SHOW_RETRIEVAL_DETAILS and score_text:
                detail_text = f"{detail_text} · {score_text}"
            source_link = (
                f'<div class="small-note"><a href="{html_escape(source_url)}" target="_blank" rel="noopener noreferrer">Mở văn bản gốc</a></div>'
                if source_url else ""
            )
            render_html(
                f"""
                <div class="source-card">
                    <div class="source-title">{idx}. {html_escape(reference_label(ref))}</div>
                    <div class="source-meta">{html_escape(detail_text)}</div>
                    {source_link}
                    {'<div class="small-note">' + html_escape(reasons) + '</div>' if SHOW_RETRIEVAL_DETAILS and reasons else ''}
                </div>
                """
            )


def reference_source_ids(references: list[dict[str, Any]]) -> list[str]:
    ids = [str(ref.get("source_chunk_id") or "") for ref in references if ref.get("source_chunk_id")]
    return list(dict.fromkeys(ids))


def status_badge(status: str) -> tuple[str, str]:
    if status == "supported":
        return "Có căn cứ mạnh", "status-supported"
    if status == "weak":
        return "Căn cứ yếu", "status-weak"
    return "Cần rà soát", "status-review"


def render_graph_trace(trace: dict[str, Any] | None) -> None:
    if not trace or not trace.get("nodes"):
        st.caption("Chưa có dữ liệu graph để hiển thị.")
        return

    nodes = trace.get("nodes") or []
    edges = trace.get("edges") or []
    relation_counts = trace.get("relation_counts") or {}
    node_type_counts = trace.get("node_type_counts") or {}

    cols = st.columns(4)
    cols[0].metric("Graph nodes", len(nodes))
    cols[1].metric("Graph edges", len(edges))
    cols[2].metric("Loại quan hệ", len(relation_counts))
    cols[3].metric("Backend", trace.get("backend") or "graph")

    if relation_counts:
        relation_text = " · ".join(f"{key}: {value}" for key, value in sorted(relation_counts.items())[:10])
        render_html(f'<div class="small-note">Quan hệ: {html_escape(relation_text)}</div>')
    if node_type_counts:
        node_text = " · ".join(f"{key}: {value}" for key, value in sorted(node_type_counts.items())[:10])
        render_html(f'<div class="small-note">Loại node: {html_escape(node_text)}</div>')

    if edges:
        with st.expander("Sơ đồ liên kết graph", expanded=False):
            limited_nodes = nodes[:38]
            allowed = {node.get("id") for node in limited_nodes}

            def dot_id(value: Any) -> str:
                return "n_" + re.sub(r"[^A-Za-z0-9_]", "_", str(value or ""))[:80]

            lines = ["digraph G {", "rankdir=LR;", 'node [shape=box, style="rounded,filled", fillcolor="#f7f8fb", color="#d9dee8", fontname="Arial"];']
            for node in limited_nodes:
                label = f"{node.get('type') or 'node'}\\n{str(node.get('label') or node.get('id') or '')[:72]}"
                lines.append(f'{dot_id(node.get("id"))} [label="{html_escape(label)}"];')
            for edge in edges[:70]:
                if edge.get("source") in allowed and edge.get("target") in allowed:
                    label = str(edge.get("type") or "RELATED")[:24]
                    lines.append(f'{dot_id(edge.get("source"))} -> {dot_id(edge.get("target"))} [label="{html_escape(label)}"];')
            lines.append("}")
            st.graphviz_chart("\n".join(lines), use_container_width=True)

    with st.expander("Các node graph liên quan", expanded=False):
        sorted_nodes = sorted(
            nodes,
            key=lambda item: (
                item.get("graph_cost") if item.get("graph_cost") is not None else 999,
                item.get("graph_distance") if item.get("graph_distance") is not None else 999,
                str(item.get("label") or ""),
            ),
        )
        for node in sorted_nodes[:45]:
            bits = [
                str(node.get("type") or "node"),
                f"dist={node.get('graph_distance')}" if node.get("graph_distance") is not None else "",
                f"cost={node.get('graph_cost')}" if node.get("graph_cost") is not None else "",
                str(node.get("graph_via") or ""),
            ]
            meta = " · ".join(bit for bit in bits if bit)
            render_html(
                f"""
                <div class="source-card">
                    <div class="source-title">{html_escape(node.get("label") or node.get("id"))}</div>
                    <div class="source-meta">{html_escape(meta)}</div>
                    <div class="small-note">{html_escape(node.get("id"))}</div>
                </div>
                """
            )


def render_claim_verifier(message: dict[str, Any]) -> None:
    references = message.get("references") or []
    source_ids = reference_source_ids(references)
    if not message.get("content") or not source_ids:
        return

    message_id = message.get("message_id") or "message"
    cache_key = f"claim_verify_{message_id}"
    with st.expander("Kiểm chứng từng kết luận", expanded=False):
        st.caption("Đối chiếu từng dòng kết luận trong câu trả lời với các nguồn đã retrieve. Đây là kiểm chứng lexical, không thay thế rà soát pháp lý cuối cùng.")
        if st.button("Chạy kiểm chứng căn cứ", key=f"run_{cache_key}"):
            try:
                response = api_post(
                    "/chat/verify",
                    data={
                        "answer": message.get("content", ""),
                        "source_chunk_ids": json.dumps(source_ids, ensure_ascii=False),
                    },
                    timeout=35,
                )
                if response.status_code == 200:
                    st.session_state[cache_key] = response.json()
                else:
                    st.error(f"Lỗi backend: {response.text}")
            except Exception as exc:
                st.error(f"Không thể kiểm chứng: {exc}")

        payload = st.session_state.get(cache_key)
        if not payload:
            return

        cols = st.columns(4)
        cols[0].metric("Kết luận", payload.get("claim_count", 0))
        cols[1].metric("Có căn cứ mạnh", payload.get("supported_count", 0))
        cols[2].metric("Căn cứ yếu", payload.get("weak_count", 0))
        cols[3].metric("Cần rà soát", payload.get("needs_review_count", 0))

        for idx, item in enumerate(payload.get("claims") or [], start=1):
            label, cls = status_badge(item.get("status") or "")
            supports = item.get("supports") or []
            support = supports[0] if supports else {}
            render_html(
                f"""
                <div class="source-card">
                    <div class="source-title">{idx}. {html_escape(item.get("claim"))}</div>
                    <div class="source-meta">
                        <span class="status-pill {cls}">{html_escape(label)}</span>
                        score={html_escape(item.get("score"))}
                    </div>
                    <div class="small-note">{html_escape(support.get("reference_text") or "Chưa tìm thấy nguồn khớp đủ mạnh.")}</div>
                </div>
                """
            )
            if support.get("excerpt"):
                st.caption(support["excerpt"])


def exportable_messages() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in st.session_state.messages:
        item = {key: value for key, value in msg.items() if key != "image"}
        out.append(item)
    return out


def case_markdown(messages: list[dict[str, Any]] | None = None) -> str:
    messages = messages or exportable_messages()
    lines = ["# Hồ sơ hỏi đáp luật giao thông", ""]
    for msg in messages:
        role = "Người dùng" if msg.get("role") == "user" else "Trợ lý"
        lines.extend([f"## {role}", "", str(msg.get("content") or ""), ""])
        refs = msg.get("references") or []
        if refs:
            lines.append("### Căn cứ")
            for idx, ref in enumerate(refs[:30], start=1):
                lines.append(f"{idx}. {reference_label(ref)}")
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def render_case_actions() -> None:
    if not st.session_state.messages:
        return
    messages = exportable_messages()
    markdown_payload = case_markdown(messages)
    col_a, col_b = st.columns([1, 1])
    if col_a.button("Lưu hồ sơ phiên này", use_container_width=True):
        title = next((msg.get("content", "") for msg in messages if msg.get("role") == "user"), "Hồ sơ")
        st.session_state.saved_cases.append({
            "title": title[:80],
            "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "messages": messages,
        })
        st.success("Đã lưu hồ sơ trong phiên làm việc.")
    col_b.download_button(
        "Tải hồ sơ Markdown",
        data=markdown_payload,
        file_name="ho-so-luat-giao-thong.md",
        mime="text/markdown",
        use_container_width=True,
    )
    if SHOW_ADVANCED_TOOLS:
        json_payload = json.dumps(messages, ensure_ascii=False, indent=2)
        st.download_button(
            "Tải JSON kỹ thuật",
            data=json_payload,
            file_name="ho-so-luat-giao-thong.json",
            mime="application/json",
            use_container_width=True,
        )


def render_metadata(metadata: dict[str, Any] | None) -> None:
    if not metadata:
        return
    slot_results = metadata.get("slot_results") or []
    if not slot_results:
        return
    with st.expander("Nhật ký truy xuất theo nhánh", expanded=False):
        for item in slot_results:
            slot = item.get("slot") or {}
            status = item.get("status") or "unknown"
            record_count = item.get("record_count", 0)
            images = item.get("images") or []
            render_html(
                f"""
                <div class="source-card">
                    <div class="source-title">{html_escape(slot.get("id"))} · {html_escape(slot.get("facet"))} · {html_escape(status)}</div>
                    <div class="source-meta">{record_count} nguồn · {len(images)} ảnh</div>
                    <div class="small-note">{html_escape(slot.get("reason") or slot.get("query") or "")}</div>
                </div>
                """
            )


def render_answer_trace(trace: dict[str, Any] | None) -> None:
    if not trace:
        return
    verification = trace.get("verification") or {}
    supported = verification.get("supported_count", 0)
    weak = verification.get("weak_count", 0)
    review = verification.get("needs_review_count", 0)
    claim_count = verification.get("claim_count", 0)
    summary = (
        f"{trace.get('slot_count') or 0} nhánh · "
        f"{trace.get('retrieved_context_count') or 0} nguồn · "
        f"{trace.get('reference_count') or 0} căn cứ · "
        f"{claim_count} kết luận đã kiểm chứng"
    )
    render_html(
        f"""
        <div class="action-band">
            <div class="source-title">Truy vết trả lời</div>
            <div class="small-note">{html_escape(summary)}</div>
        </div>
        """
    )
    with st.expander("Chi tiết phân tích, truy xuất và kiểm chứng", expanded=False):
        cols = st.columns(5)
        cols[0].metric("Nhánh", trace.get("slot_count", 0))
        cols[1].metric("Nguồn", trace.get("retrieved_context_count", 0))
        cols[2].metric("Căn cứ", trace.get("reference_count", 0))
        cols[3].metric("Mạnh/yếu", f"{supported}/{weak}")
        cols[4].metric("Cần rà", review)

        for step in trace.get("steps") or []:
            render_html(
                f"""
                <div class="source-card">
                    <div class="source-title">{html_escape(step.get("name") or "")}</div>
                    <div class="small-note">{html_escape(step.get("summary") or "")}</div>
                </div>
                """
            )

        coverage = trace.get("coverage") or []
        if coverage:
            st.caption("Bao phủ từng nhánh truy vấn")
            for item in coverage[:16]:
                status = item.get("status") or "unknown"
                record_count = item.get("record_count", 0)
                image_count = item.get("image_count", 0)
                render_html(
                    f"""
                    <div class="source-card">
                        <div class="source-title">{html_escape(item.get("slot_id") or "")} · {html_escape(item.get("facet") or "general")} · {html_escape(status)}</div>
                        <div class="source-meta">{record_count} nguồn · {image_count} ảnh</div>
                        <div class="small-note">{html_escape(item.get("reason") or item.get("query") or "")}</div>
                    </div>
                    """
                )

        details = trace.get("verification_details") or []
        if details:
            st.caption("Một số kết luận đã đối chiếu nguồn")
            for idx, item in enumerate(details[:8], start=1):
                label, cls = status_badge(item.get("status") or "")
                render_html(
                    f"""
                    <div class="source-card">
                        <div class="source-title">{idx}. {html_escape(item.get("claim") or "")}</div>
                        <div class="source-meta">
                            <span class="status-pill {cls}">{html_escape(label)}</span>
                            score={html_escape(item.get("score"))}
                        </div>
                    </div>
                    """
                )
