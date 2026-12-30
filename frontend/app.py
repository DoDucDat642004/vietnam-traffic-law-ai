"""Streamlit frontend entrypoint for Vietnam Traffic Law AI."""

import io
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from PIL import Image

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parents[0]
for _p in (str(FRONTEND_DIR), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inspector_pages import (
    render_query_inspector,
    render_source_explorer,
    render_status_page,
)
from ui_content import QUESTION_BANK, SUGGESTED_QUESTION_COUNT
from ui_helpers import (
    API_URL,
    CHAT_REQUEST_TIMEOUT_SECONDS,
    ENABLE_PRE_ANALYSIS,
    SHOW_ADVANCED_TOOLS,
    SHOW_RETRIEVAL_DETAILS,
    api_post,
    ensure_state,
    render_analysis,
    render_answer_trace,
    render_case_actions,
    render_claim_verifier,
    render_document_sources,
    render_graph_trace,
    render_header,
    render_html,
    render_metadata,
    render_reference_gallery,
    render_references,
    render_stepper,
)

st.set_page_config(page_title="Luật Giao Thông AI", layout="wide", page_icon="§")
st.markdown("<style>" + Path(__file__).with_name("styles.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)


def render_message_extras(message: dict[str, Any], *, compact_analysis: bool = True) -> None:
    if SHOW_RETRIEVAL_DETAILS:
        render_analysis(message.get("query_analysis"), compact=compact_analysis)
    if SHOW_RETRIEVAL_DETAILS and message.get("vision"):
        with st.expander("Kết quả nhận diện ảnh", expanded=False):
            st.json(message["vision"])
    if SHOW_RETRIEVAL_DETAILS:
        render_metadata(message.get("metadata"))
    if SHOW_RETRIEVAL_DETAILS and message.get("graph_trace"):
        with st.expander("Đường dẫn graph và liên kết căn cứ", expanded=False):
            render_graph_trace(message.get("graph_trace"))
    if SHOW_RETRIEVAL_DETAILS:
        render_claim_verifier(message)
    render_answer_trace(message.get("answer_trace"))
    render_reference_gallery(message.get("reference_images") or [])
    render_references(message.get("references") or [])


def message_history_payload() -> str:
    payload = [
        {"role": msg.get("role", "user"), "content": msg.get("content", "")}
        for msg in st.session_state.messages[-6:]
        if msg.get("content")
    ]
    return json.dumps(payload, ensure_ascii=False)


def render_sidebar() -> tuple[str, Any, bool, bool]:
    with st.sidebar:
        st.markdown("### Luật giao thông")
        if SHOW_ADVANCED_TOOLS:
            app_mode = st.radio(
                "Chọn màn hình",
                ["Trò chuyện AI", "Kiểm tra truy vấn", "Nguồn & graph", "Trạng thái dữ liệu"],
                key="app_mode",
                label_visibility="collapsed",
            )
        else:
            app_mode = "Trò chuyện AI"
            st.session_state.app_mode = app_mode
            st.caption("Nhập câu hỏi hoặc tải ảnh biển báo để tra cứu.")
        st.divider()

        clear_chat = st.button("Xóa cuộc trò chuyện", use_container_width=True)
        if SHOW_ADVANCED_TOOLS:
            with st.expander("Kết nối backend", expanded=False):
                st.caption(f"Backend: `{API_URL}`")
                if st.button("Kiểm tra backend", use_container_width=True):
                    try:
                        health = requests.get(f"{API_URL}/health", timeout=4).json()
                        st.success(f"Backend sẵn sàng: {health.get('status')}")
                    except Exception as exc:
                        st.error(f"Chưa kết nối được backend: {exc}")

        with st.expander("Nguồn tài liệu", expanded=False):
            render_document_sources(compact=True)

        if st.session_state.get("saved_cases"):
            st.divider()
            st.markdown("### Phiên đã lưu")
            case_options = [
                f"{idx + 1}. {case.get('saved_at')} · {case.get('title')}"
                for idx, case in enumerate(st.session_state.saved_cases)
            ]
            selected_case = st.selectbox("Chọn hồ sơ", range(len(case_options)), format_func=lambda idx: case_options[idx], label_visibility="collapsed")
            if st.button("Mở hồ sơ", use_container_width=True):
                st.session_state.messages = st.session_state.saved_cases[selected_case].get("messages") or []
                st.session_state.app_mode = "Trò chuyện AI"
                st.rerun()

        st.divider()
        st.markdown("### Ảnh biển báo")
        uploaded_file = st.file_uploader("Tải ảnh biển báo", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Ảnh đã tải lên", use_container_width=True)
        analyze_image = st.button("Tra cứu biển báo trong ảnh", disabled=uploaded_file is None, use_container_width=True)

        st.divider()
        st.markdown("### Gợi ý câu hỏi")
        for idx, sample in enumerate(st.session_state.get("suggested_questions") or QUESTION_BANK[:SUGGESTED_QUESTION_COUNT], start=1):
            if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                st.session_state.queued_question = sample

    return app_mode, uploaded_file, analyze_image, clear_chat


def render_chat_history() -> None:
    if not st.session_state.messages:
        render_html(
            """
            <div class="welcome-panel">
                <div class="welcome-title">Bạn cần tra cứu tình huống nào?</div>
                <div class="welcome-note">
                    Hãy hỏi bằng ngôn ngữ tự nhiên, ví dụ mức phạt khi vượt đèn đỏ,
                    ý nghĩa biển báo, thủ tục giấy phép lái xe hoặc một tình huống vi phạm cụ thể.
                </div>
            </div>
            """
        )
        return

    for idx, message in enumerate(st.session_state.messages):
        message.setdefault("message_id", f"{message.get('role', 'msg')}_{idx}")
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("image") is not None:
                st.image(message["image"], caption="Ảnh bạn đã gửi", width=320)
            if message["role"] == "assistant":
                render_message_extras(message)


def run_chat_request(question: str, uploaded_file: Any | None) -> None:
    history_payload = message_history_payload()
    user_msg = {"role": "user", "content": question, "image": None, "message_id": f"u_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"}
    image_bytes = None
    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        try:
            user_msg["image"] = Image.open(io.BytesIO(image_bytes))
        except Exception:
            user_msg["image"] = None

    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(question)
        if user_msg["image"] is not None:
            st.image(user_msg["image"], caption="Ảnh bạn đã gửi", width=320)

    with st.chat_message("assistant"):
        step_box = st.empty()
        result_box = st.container()

        query_analysis = None
        with step_box.container():
            render_stepper(active_index=0)

        if ENABLE_PRE_ANALYSIS and uploaded_file is None:
            try:
                analysis_response = api_post(
                    "/chat/analyze",
                    data={"query": question, "history": history_payload},
                    timeout=14,
                )
                if analysis_response.status_code == 200:
                    query_analysis = analysis_response.json().get("analysis")
            except Exception:
                query_analysis = None

        with step_box.container():
            render_stepper(active_index=1, done_until=0)

        wait_seconds = int((query_analysis or {}).get("max_wait_seconds") or 90)
        request_timeout = min(CHAT_REQUEST_TIMEOUT_SECONDS, max(330, wait_seconds + 180))

        with step_box.container():
            render_stepper(active_index=2, done_until=1)
            st.progress(0.72)
            timer_placeholder = st.empty()
            st.caption("Đang tra cứu căn cứ pháp luật liên quan...")

        response_container = {"response": None, "error": None}

        def make_request():
            try:
                if uploaded_file is not None and image_bytes is not None:
                    files = {"image": (uploaded_file.name, image_bytes, uploaded_file.type)}
                    response_container["response"] = api_post("/chat/image", files=files, data={"query": question}, timeout=request_timeout)
                else:
                    response_container["response"] = api_post(
                        "/chat/text",
                        data={"query": question, "history": history_payload},
                        timeout=request_timeout,
                    )
            except Exception as exc:
                response_container["error"] = exc

        # Run request in background thread to allow live UI updates
        req_thread = threading.Thread(target=make_request)
        req_thread.start()

        start_time = time.time()
        while req_thread.is_alive():
            elapsed = int(time.time() - start_time)
            timer_placeholder.info(f"Đang xử lý... {elapsed} giây")
            time.sleep(1)
        
        response = response_container["response"]
        exc = response_container["error"]

        if exc:
            with step_box.container():
                render_stepper(active_index=2, done_until=1)
            st.error("Backend đang mất quá nhiều thời gian để phản hồi. Vui lòng thử lại với câu hỏi ngắn hơn hoặc chờ vài phút rồi gửi lại.")
            if SHOW_ADVANCED_TOOLS:
                st.caption(str(exc))
            return

        with step_box.container():
            render_stepper(active_index=3, done_until=2)
            st.progress(0.94)
            st.caption("Đang tổng hợp câu trả lời và căn cứ hiển thị...")

        if response.status_code != 200:
            if response.status_code in {408, 504}:
                st.error("Truy vấn này quá nặng cho phiên hiện tại. Hãy tách câu hỏi thành từng hành vi hoặc thử lại sau ít phút.")
            else:
                st.error("Backend chưa trả được câu trả lời cho truy vấn này.")
            if SHOW_ADVANCED_TOOLS:
                st.caption(response.text)
            return

        res_json = response.json()
        answer = res_json.get("answer", "Không có câu trả lời.")
        query_analysis = res_json.get("query_analysis") or query_analysis
        reference_images = res_json.get("reference_images") or res_json.get("images") or []
        references = res_json.get("references") or []
        graph_trace = res_json.get("graph_trace")
        answer_trace = res_json.get("answer_trace")
        metadata = res_json.get("metadata") or {}
        vision = res_json.get("vision")

        with step_box.container():
            render_stepper(active_index=3, done_until=3)
            st.progress(1.0)
            st.caption("Hoàn tất.")

        with result_box:
            st.markdown(answer)
            render_message_extras(
                {
                    "query_analysis": query_analysis,
                    "metadata": metadata,
                    "reference_images": reference_images,
                    "references": references,
                    "graph_trace": graph_trace,
                    "answer_trace": answer_trace,
                    "vision": vision,
                },
                compact_analysis=True,
            )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "reference_images": reference_images,
                "references": references,
                "graph_trace": graph_trace,
                "answer_trace": answer_trace,
                "query_analysis": query_analysis,
                "metadata": metadata,
                "vision": vision,
                "message_id": f"a_{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
            }
        )


ensure_state()
app_mode, uploaded_file, analyze_image, clear_chat = render_sidebar()

if clear_chat:
    st.session_state.messages = []
    st.rerun()

if app_mode == "Kiểm tra truy vấn":
    render_query_inspector()
elif app_mode == "Nguồn & graph":
    render_source_explorer()
elif app_mode == "Trạng thái dữ liệu":
    render_status_page()
else:
    render_header()
    render_case_actions()
    render_chat_history()

    queued_question = st.session_state.pop("queued_question", "")
    prompt = st.chat_input("Hỏi về mức phạt, biển báo, thủ tục, tình huống thực tế...")
    should_run_image = bool(analyze_image and uploaded_file is not None)
    question = queued_question or prompt or ("Giải thích biển báo này giúp tôi." if should_run_image else "")

    if question:
        run_chat_request(question, uploaded_file if should_run_image else None)
