import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import PIL.Image
from dotenv import load_dotenv
genai: Any
types: Any
try:
    from google import genai as _genai
    from google.genai import types as _genai_types

    genai = _genai
    types = _genai_types
except ImportError:  # pragma: no cover - allows offline local execution without google-genai SDK
    from types import SimpleNamespace

    genai = None
    types = SimpleNamespace(
        GenerateContentConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        Part=SimpleNamespace,
    )

from src.rag.custom_legal_retriever import CustomLegalRetriever
from src.rag.hybrid_vector_store import HybridLegalVectorStore
from src.rag.legal_graph_store import DeterministicLegalGraphStore
from src.rag.legal_utils import (
    ascii_lower,
    format_reference,
    penalty_summary,
    public_asset_path,
    record_image_paths,
    source_text,
)
from src.rag.legal_answer_renderer import LegalAnswerRenderer
from src.rag.query_classifiers import looks_like_vague_penalty_query
from src.rag.rag_environment import _runtime_profile, _env_bool, _env_int
from src.rag.model_policy import generate_content_with_fallback
from src.rag.rag_store_config import DEFAULT_EMBEDDING_MODEL, RAGStoreConfig

logger = logging.getLogger("LegalGraphRAG")
load_dotenv(override=False)

class LegalGraphRAG:
    """
    Orchestration layer managing the hybrid retrieval pipeline.
    """

    def __init__(
        self,
        processed_path: Union[str, Path] = "data/processed",
        graph_path: Union[str, Path] = "data/graph/legal_graph.json",
        index_dir: Union[str, Path] = "data/vector_db/legal_graph_rag",
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        force_reindex: bool = False,
        use_reranker: bool = True,
    ):
        self.project_root = Path(__file__).resolve().parents[2]
        self.config = RAGStoreConfig()
        
        embedding_model = os.getenv("RAG_EMBEDDING_MODEL", embedding_model)
        
        self.graph_store = self._build_graph_store(graph_path)
        self.vector_store = self._build_vector_store(
            processed_path=processed_path,
            index_dir=index_dir,
            embedding_model=embedding_model,
            force_reindex=force_reindex,
        )
        
        self.retriever = CustomLegalRetriever(
            self.vector_store,
            self.graph_store,
            use_reranker=use_reranker,
        )
        
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GENAI_API_KEY")
        self.client = genai.Client(api_key=api_key) if (api_key and genai is not None) else None
        self.retriever.client = self.client

    def _build_graph_store(self, graph_path: Union[str, Path]):
        if self.config.graph_backend == "neo4j":
            try:
                from src.rag.neo4j_graph_store import Neo4jLegalGraphStore
                return Neo4jLegalGraphStore(self.config)
            except Exception as exc:
                strict = os.getenv("RAG_STRICT_GRAPH_BACKEND", "false").lower() in {"1", "true", "yes", "on"}
                if strict:
                    raise
                logger.warning("Neo4j backend unavailable; falling back to local graph JSON: %s", exc)
        return DeterministicLegalGraphStore(graph_path)

    def _build_vector_store(
        self,
        *,
        processed_path: Union[str, Path],
        index_dir: Union[str, Path],
        embedding_model: str,
        force_reindex: bool,
    ):
        if self.config.vector_backend == "qdrant":
            try:
                from src.rag.qdrant_vector_store import QdrantLegalVectorStore
                return QdrantLegalVectorStore(
                    processed_path=processed_path,
                    embedding_model=embedding_model,
                    force_reindex=force_reindex,
                    config=self.config,
                )
            except Exception as exc:
                strict = os.getenv("RAG_STRICT_VECTOR_BACKEND", "true").lower() in {"1", "true", "yes", "on"}
                if strict:
                    raise
                logger.warning("Qdrant backend unavailable; falling back to local vector store: %s", exc)
        return HybridLegalVectorStore(
            processed_path=processed_path,
            index_dir=index_dir,
            embedding_model=embedding_model,
            force_reindex=force_reindex,
        )

    def retrieve(self, query: str, top_k: int = 8, expand_depth: int = 2) -> List[Dict[str, Any]]:
        return self.retriever.retrieve(query, top_k=top_k, expand_depth=expand_depth)

    def retrieve_sign(self, query: str, top_k: int = 8, expand_depth: int = 1) -> List[Dict[str, Any]]:
        return self.retriever.retrieve_sign(query, top_k=top_k, expand_depth=expand_depth)

    def retrieve_table(self, query: str, top_k: int = 8, expand_depth: int = 1) -> List[Dict[str, Any]]:
        return self.retriever.retrieve_table(query, top_k=top_k, expand_depth=expand_depth)

    def analyze_query(self, query: str) -> Dict[str, Any]:
        plan, profile = self._build_query_profile(query)
        return self._analysis_payload(plan, profile)

    def query_adaptive(self, query: str) -> Dict[str, Any]:
        """Runs the complete adaptive QA pipeline for text questions."""
        plan, profile = self._build_query_profile(query)
        if "out_of_scope" in set(profile.facets or []) or profile.intent == "out_of_scope":
            return self._out_of_scope_result(query, plan, profile)
        if looks_like_vague_penalty_query(query) and not plan.sign_codes:
            return self.query_direct(query, plan=plan, profile=profile)
        if not self._should_use_sequential(profile):
            return self.query_direct(query, plan=plan, profile=profile)
        return self.query_sequential(query, plan=plan, profile=profile)

    def _build_query_profile(self, query: str):
        plan = self.retriever.query_planner.plan(query, client=self.client)
        profile = self.retriever.adaptive_analyzer.analyze(query, plan)
        self._annotate_plan_with_profile(plan, profile)
        return plan, profile

    def _annotate_plan_with_profile(self, plan: Any, profile: Any) -> None:
        try:
            filters = getattr(plan, "filters", None)
            if not isinstance(filters, dict):
                return
            filters["_adaptive_difficulty"] = str(getattr(profile, "difficulty", "") or "")
            filters["_adaptive_difficulty_score"] = int(getattr(profile, "difficulty_score", 0) or 0)
            filters["_adaptive_facets"] = list(getattr(profile, "facets", None) or [])
        except (AttributeError, TypeError, ValueError):
            return

    def _analysis_payload(self, plan: Any, profile: Any) -> Dict[str, Any]:
        summary = profile.public_summary()
        summary["plan"] = plan.public_summary()
        return summary

    def _out_of_scope_result(self, query: str, plan: Any, profile: Any) -> Dict[str, Any]:
        answer = (
            "Câu hỏi này nằm ngoài phạm vi dữ liệu pháp luật giao thông đường bộ mà hệ thống đang tra cứu.\n\n"
            "Tôi có thể hỗ trợ các nhóm câu hỏi như: quy tắc giao thông, mức xử phạt theo Nghị định 168/2024/NĐ-CP, "
            "biển báo theo QCVN 41:2024, thủ tục GPLX/đăng ký/đào tạo, dữ liệu bảng biểu, ảnh biển báo, "
            "và tình huống thực tế liên quan đến giao thông đường bộ."
        )
        return {
            "answer": answer,
            "contexts": [],
            "references": [],
            "images": [],
            "sequential_results": [],
            "slots": [],
            "query_analysis": self._analysis_payload(plan, profile),
            "metadata": {
                "sequential": False,
                "route": "out_of_scope",
                "reason": "outside_vietnam_road_traffic_law_scope",
                "query": query,
            },
        }

    def _should_use_sequential(self, profile: Any) -> bool:
        if self._env_bool("RAG_FORCE_SEQUENTIAL", False):
            return True
        slots = getattr(profile, "evidence_slots", None) or []
        difficulty = str(getattr(profile, "difficulty", "") or "").lower()
        facets = {str(facet) for facet in (getattr(profile, "facets", None) or [])}

        if len(slots) <= 1 and facets.issubset({"aggregation", "document_overview", "legal_detail", "definition", "general"}):
            return False

        if self._env_bool("RAG_DEPLOY_FAST_MODE", False):
            return (
                difficulty == "hard"
                and len(slots) >= 4
                and bool(facets & {"scenario", "aggregation", "legal_detail", "document_overview"})
            )
        if self._runtime_profile() not in {"deep", "accurate", "accuracy"}:
            if difficulty == "hard":
                return True
            if len(slots) >= 3:
                return True
            return bool(facets & {"scenario", "aggregation", "legal_detail", "document_overview", "table", "source_image"})
        return difficulty in {"medium", "hard"} or len(slots) >= 2

    def query_direct(
        self,
        query: str,
        *,
        plan: Any = None,
        profile: Any = None,
    ) -> Dict[str, Any]:
        """Runs a bounded direct retrieval flow for interactive chat."""
        if plan is None or profile is None:
            plan, profile = self._build_query_profile(query)
        contexts = self._retrieve_direct(query, plan, profile)
        max_contexts = int((profile.retrieval_budget or {}).get("max_contexts") or 18)
        if self._env_bool("RAG_DEPLOY_FAST_MODE", False):
            max_contexts = min(max_contexts, self._env_int("RAG_FAST_MAX_CONTEXTS", 10, minimum=4, maximum=48))
        contexts = contexts[:max_contexts]
        images = self._context_images(
            contexts,
            limit=self._env_int("RAG_FAST_MAX_IMAGES", 6, minimum=0, maximum=40),
        )
        return {
            "answer": self.generate_answer(query, contexts),
            "contexts": contexts,
            "references": self.format_references(contexts),
            "images": images,
            "sequential_results": [],
            "slots": getattr(profile, "evidence_slots", None) or [],
            "query_analysis": self._analysis_payload(plan, profile),
            "metadata": {
                "sequential": False,
                "route": "direct",
                "plan_source": getattr(plan, "plan_source", ""),
                "retrieval_budget": profile.retrieval_budget or {},
                "images": images,
            },
        }

    def query_sequential(
        self,
        query: str,
        top_k_per_slot: int = 6,
        *,
        plan: Any = None,
        profile: Any = None,
    ) -> Dict[str, Any]:
        """Executes a sequential retrieval flow for complex queries."""
        from src.rag.sequential_retrieval import SequentialRetrievalOrchestrator

        if plan is None or profile is None:
            plan, profile = self._build_query_profile(query)
        self.retriever.client = self.client
        budget = profile.retrieval_budget or {}
        effective_top_k = int(budget.get("evidence_slot_top_k") or top_k_per_slot)
        
        orchestrator = SequentialRetrievalOrchestrator(
            retriever=self.retriever,
            generator_fn=lambda q, c, sequential_results=None: self.generate_answer(q, c, sequential_results=sequential_results),
            asset_path_fn=public_asset_path
        )
        
        result = orchestrator.orchestrate(
            query=query,
            profile=profile,
            plan=plan,
            top_k_per_slot=effective_top_k
        )
        
        contexts = result["accumulated_records"]
        images = self._context_images(contexts, limit=int((profile.retrieval_budget or {}).get("max_images") or 30))
        return {
            "answer": result["answer"],
            "contexts": contexts,
            "references": self.format_references(contexts),
            "images": images,
            "sequential_results": result["public_results"],
            "slots": result["slots"],
            "query_analysis": self._analysis_payload(plan, profile),
            "metadata": {
                "sequential": True,
                "route": "sequential",
                "plan_source": plan.plan_source,
                "retrieval_budget": budget,
                "slots": result["slots"],
                "slot_results": result["public_results"],
                "images": images,
            },
        }

    def _retrieve_direct(self, query: str, plan: Any, profile: Any) -> List[Dict[str, Any]]:
        budget = profile.retrieval_budget or {}
        top_k = int(budget.get("top_k") or 10)
        expand_depth = int(budget.get("expand_depth") or 1)
        if self._env_bool("RAG_DEPLOY_FAST_MODE", False):
            top_k = min(top_k, self._env_int("RAG_FAST_TOP_K", 10, minimum=4, maximum=64))
            expand_depth = min(expand_depth, self._env_int("RAG_FAST_EXPAND_DEPTH", 1, minimum=0, maximum=3))
        facets = set(profile.facets or [])
        if "document_overview" in facets:
            return self.retriever.retrieve_document_overview(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if "legal_detail" in facets:
            return self.retriever.retrieve_legal_detail(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if "aggregation" in facets:
            return self.retriever.retrieve_aggregation(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if "sign" in facets:
            return self.retriever.retrieve_sign(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if "table" in facets:
            return self.retriever.retrieve_table(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if "penalty" in facets:
            return self.retriever.retrieve_penalty(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if "procedure" in facets:
            return self.retriever.retrieve_procedure(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if "definition" in facets:
            return self.retriever.retrieve_definition(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if "priority" in facets:
            return self.retriever.retrieve_priority(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if "scenario" in facets:
            return self.retriever.retrieve_scenario(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if "source_image" in facets:
            return self.retriever.retrieve_source_image(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        return self.retriever.retrieve_general(query, top_k=top_k, expand_depth=expand_depth, plan=plan)

    def generate_answer(
        self, 
        query: str, 
        contexts: List[Dict[str, Any]], 
        *, 
        sequential_results: Optional[List[Any]] = None
    ) -> str:
        """Synthesizes final answer from retrieved contexts."""
        if not contexts:
            return "Tôi chưa tìm thấy căn cứ phù hợp trong dữ liệu luật giao thông đã trích xuất."
        deterministic = self._deterministic_structured_answer(query, contexts)
        if deterministic:
            return deterministic
        if self._env_bool("RAG_EXTRACTIVE_ANSWER_ONLY", False):
            return self._extractive_answer(query, contexts, sequential_results=sequential_results)
        if self.client is None:
            return self._extractive_answer(query, contexts, sequential_results=sequential_results)

        contents: List[Any] = [self._system_prompt()]
        
        if sequential_results:
            branch_info = "\n[CẤU TRÚC PHÂN NHÁNH CÂU HỎI]\n"
            for res in sequential_results:
                slot = getattr(res, "slot", None)
                if slot is None and isinstance(res, dict):
                    slot = res.get("slot") or {}
                    branch_info += (
                        f"- Nhánh {slot.get('id')}: {slot.get('reason')} "
                        f"(Câu hỏi: {slot.get('query')})\n"
                    )
                    continue
                branch_info += f"- Nhánh {slot.id}: {slot.reason} (Câu hỏi: {slot.query})\n"
            contents.append(branch_info)
            coverage = self._sequential_coverage_prompt(sequential_results)
            if coverage:
                contents.append(coverage)

        profile = self._runtime_profile()
        default_prompt_images = 8 if profile in {"deep", "accurate", "accuracy"} else 2
        max_prompt_images = self._env_int("RAG_MAX_PROMPT_IMAGES", default_prompt_images, minimum=0, maximum=16)
        if self._env_bool("RAG_DEPLOY_FAST_MODE", False):
            max_prompt_images = min(max_prompt_images, self._env_int("RAG_FAST_MAX_PROMPT_IMAGES", 0, minimum=0, maximum=4))
        loaded_prompt_images = 0
        if self._env_bool("RAG_DEPLOY_FAST_MODE", False):
            prompt_context_limit = self._env_int("RAG_PROMPT_CONTEXT_TEXT_LIMIT", 8000, minimum=1200, maximum=40000)
            structured_context_limit = self._env_int("RAG_PROMPT_STRUCTURED_TEXT_LIMIT", 16000, minimum=2000, maximum=60000)
        elif profile in {"deep", "accurate", "accuracy"}:
            prompt_context_limit = self._env_int("RAG_PROMPT_CONTEXT_TEXT_LIMIT", 50000, minimum=4000, maximum=200000)
            structured_context_limit = self._env_int("RAG_PROMPT_STRUCTURED_TEXT_LIMIT", 120000, minimum=10000, maximum=300000)
        else:
            prompt_context_limit = self._env_int("RAG_PROMPT_CONTEXT_TEXT_LIMIT", 16000, minimum=4000, maximum=80000)
            structured_context_limit = self._env_int("RAG_PROMPT_STRUCTURED_TEXT_LIMIT", 45000, minimum=10000, maximum=160000)
        for idx, ctx in enumerate(contexts, start=1):
            ref = format_reference(ctx)
            text_limit = structured_context_limit if ctx.get("rag_modality") in {"legal_article_detail", "document_overview"} else prompt_context_limit
            text = (ctx.get("source_body_exact") or ctx.get("rag_text") or ctx.get("content") or "")[:text_limit]
            image_paths = record_image_paths(ctx)
            public_images = [public_asset_path(path) for path in image_paths]
            matched_rows = ctx.get("matched_table_rows") or []
            row_text = ""
            if matched_rows:
                row_text = "\nDòng bảng khớp:\n" + "\n".join(
                    " | ".join(str(cell or "") for cell in row)
                    for row in matched_rows[:12]
                    if isinstance(row, list)
                )
            
            contents.append(
                f"\n[NGUỒN {idx}]\n"
                f"Căn cứ: {ref}\n"
                f"Nhánh truy vấn: {ctx.get('retrieval_slot_facet') or 'general'} | {ctx.get('retrieval_slot_query') or ''}\n"
                f"Ảnh/căn cứ trực quan: {', '.join(public_images) if public_images else 'Không có'}\n"
                f"Nội dung văn bản gốc:\n{text}\n"
                f"{row_text}\n"
            )
            for image_path in image_paths[:2]:
                if loaded_prompt_images >= max_prompt_images:
                    break
                image = self._load_image(image_path)
                if image is not None:
                    contents.append(image)
                    loaded_prompt_images += 1

        contents.append(f"\n[CÂU HỎI TỔNG HỢP]\n{query}\n")
        contents.append(self._answer_requirements())
        
        max_output_tokens = self._answer_max_output_tokens()
        try:
            res, model = generate_content_with_fallback(
                self.client,
                contents=contents,
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=max_output_tokens),
                env_names=("RAG_ANSWER_MODEL",),
                task="answer",
                logger=logger,
                label="Answer generation",
            )
            answer = res.text or self._extractive_answer(query, contexts)
            answer = self._continue_if_truncated(
                model=model,
                base_contents=contents,
                answer=answer,
                first_response=res,
                max_output_tokens=max_output_tokens,
            )
            answer = self._strip_completion_marker(answer)
            return self._replace_weak_answer_if_needed(query, contexts, answer)
        except Exception as exc:
            logger.warning("Answer generation failed with max_output_tokens=%s: %s", max_output_tokens, exc)
            if max_output_tokens > 8192:
                try:
                    res, model = generate_content_with_fallback(
                        self.client,
                        contents=contents,
                        config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=8192),
                        env_names=("RAG_ANSWER_MODEL",),
                        task="answer",
                        logger=logger,
                        label="Answer generation fallback",
                    )
                    answer = res.text or self._extractive_answer(query, contexts)
                    answer = self._continue_if_truncated(
                        model=model,
                        base_contents=contents,
                        answer=answer,
                        first_response=res,
                        max_output_tokens=8192,
                    )
                    return self._replace_weak_answer_if_needed(query, contexts, self._strip_completion_marker(answer))
                except Exception as retry_exc:
                    logger.warning("Answer generation 8192-token retry failed; using extractive fallback: %s", retry_exc)

        return self._extractive_answer(query, contexts)

    def format_references(self, contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        references = []
        for ctx in contexts:
            images = [public_asset_path(path) for path in record_image_paths(ctx)]
            references.append({
                "source_chunk_id": ctx.get("source_chunk_id"),
                "reference_text": format_reference(ctx),
                "image_path": images[0] if images else "",
                "image_paths": images,
                "retrieval_slot_id": ctx.get("retrieval_slot_id"),
                "retrieval_slot_facet": ctx.get("retrieval_slot_facet"),
            })
        return references

    def _context_images(self, contexts: List[Dict[str, Any]], *, limit: int = 30) -> List[str]:
        images: List[str] = []
        seen = set()
        for ctx in contexts:
            for path in record_image_paths(ctx):
                public = public_asset_path(path)
                if public and public not in seen:
                    seen.add(public)
                    images.append(public)
                if len(images) >= limit:
                    return images
        return images

    def _system_prompt(self) -> str:
        return (
            "Bạn là chuyên gia pháp lý về Luật Giao Thông Việt Nam. "
            "Hãy tổng hợp câu trả lời đầy đủ, chính xác, mạch lạc và tự nhiên cho người đọc phổ thông. "
            "Áp dụng zero-shot legal reasoning và few-shot pattern matching nội bộ, "
            "nhưng KHÔNG trình bày chain-of-thought. Chỉ nêu kết luận, căn cứ, điều kiện áp dụng, "
            "và các bước kiểm chứng ngắn gọn khi cần. Tự chia câu hỏi thành các vấn đề nhỏ, diễn giải từng chi tiết rõ ràng, "
            "trả lời từng vấn đề bằng căn cứ tương ứng, rồi tổng hợp kết luận cuối. Không viết cụt câu, không cắt xén chữ, "
            "không bỏ dở bảng hoặc danh sách giữa chừng. "
            "Chỉ kết luận khi có căn cứ trong nguồn được cung cấp."
        )

    def _answer_requirements(self) -> str:
        return (
            "\n[YÊU CẦU]\n"
            "1. Trích dẫn đúng Điều/Khoản/Điểm và tên văn bản khi nguồn có metadata.\n"
            "2. Không trả lời chung chung. Với mỗi hành vi/nhánh bắt buộc, phải nêu rõ: hành vi, căn cứ, mức phạt tiền, ngưỡng định lượng, trừ điểm, tước GPLX/tịch thu/tạm giữ nếu nguồn có.\n"
            "3. Nếu là tình huống thực tế, tách theo: dữ kiện -> quy tắc áp dụng -> kết luận -> rủi ro/mức phạt.\n"
            "4. Nếu nguồn tách điểm hành vi và khoản chứa mức tiền, phải ghép chúng lại; không được chỉ nêu điểm/khoản mà bỏ con số tiền.\n"
            "5. Nếu câu hỏi có nhiều lỗi cùng lúc, lập bảng hoặc danh sách từng lỗi riêng; không gộp thành một câu mơ hồ.\n"
            "6. Với nồng độ cồn, nếu người dùng không nêu ngưỡng chính xác nhưng nói 'cao', trình bày đủ các ngưỡng tìm thấy và nhấn mạnh ngưỡng cao nhất.\n"
            "7. Với gây tai nạn, ngoài phạt hành chính phải nêu nghĩa vụ tại hiện trường, bồi thường/trách nhiệm khác nếu nguồn có; nếu thiếu căn cứ hình sự thì nói chưa có căn cứ hình sự trong nguồn.\n"
            "8. Nếu là xe/trường hợp ưu tiên, nêu rõ điều kiện được ưu tiên và nghĩa vụ nhường đường.\n"
            "9. Nếu có bảng, dùng đúng dòng/cột khớp; không suy diễn ngoài bảng.\n"
            "10. Nếu có biển báo/hình ảnh, mô tả mã biển, hình dạng, ý nghĩa và nhắc ảnh/căn cứ trực quan nếu có.\n"
            "11. Nếu thiếu căn cứ cho một nhánh, nói rõ nhánh đó chưa đủ căn cứ thay vì đoán.\n"
            "12. Nếu hỏi xử phạt nhưng thiếu loại phương tiện, không giả định; trình bày theo từng nhóm phương tiện có căn cứ và yêu cầu người dùng xác nhận loại xe để chốt mức áp dụng.\n"
            "13. Với câu hỏi số điều/danh sách điều hoặc chi tiết Điều/Khoản/Điểm cụ thể, ưu tiên dùng đầy đủ dữ liệu cấu trúc đã gom, không rút gọn thành nhận xét chung.\n"
            "14. Cuối câu trả lời nêu 'TỔNG HẬU QUẢ' cho trường hợp người dùng hỏi tình huống vi phạm.\n"
            "15. Tuyệt đối không viết placeholder như 'phạt tiền theo quy định', 'mức phạt tham chiếu', 'cần đối chiếu bảng tiền phạt' nếu nguồn đã có số tiền; phải ghi số tiền cụ thể hoặc nói rõ nhánh chưa tìm thấy số tiền trong nguồn.\n"
            "16. Nếu câu hỏi mơ hồ kiểu 'chạy xe vi phạm', 'vi phạm tốc độ', 'đi trái biển' mà thiếu loại xe/ngưỡng, phải liệt kê toàn bộ khả năng đã retrieve theo nhóm: ô tô; mô tô/xe gắn máy; xe máy chuyên dùng; xe đạp/xe thô sơ nếu có căn cứ. Không được chỉ hỏi lại người dùng rồi dừng.\n"
            "17. Với biển P.127/tốc độ tối đa, cấu trúc tối thiểu gồm: ý nghĩa biển; phạm vi/ngoại lệ; bảng xử phạt theo nhóm phương tiện và mốc vượt tốc độ; trừ điểm/tước GPLX nếu có; căn cứ từng dòng.\n"
            "18. Trước khi kết luận, tự đối chiếu [BẢNG KIỂM BAO PHỦ CĂN CỨ THEO NHÁNH]; nhánh nào có record thì phải xuất hiện trong câu trả lời, nhánh nào miss thì ghi 'chưa tìm thấy căn cứ trong nguồn được cung cấp'.\n"
            "19. Với câu hỏi thống kê cao nhất/thấp nhất/top, chỉ kết luận theo dữ liệu đã trích xuất; nếu hỏi tần suất vi phạm ngoài thực tế mà không có dataset vụ việc thì phải nói rõ không có dữ liệu thực tế.\n"
            "19a. Với câu hỏi danh sách/toàn bộ hành vi cùng chịu một chế tài như tước GPLX, phải dùng danh mục tổng hợp từ toàn bộ bản ghi phù hợp; không trả lời bằng vài kết quả top-k rời rạc.\n"
            "20. Với câu hỏi ngoài phạm vi luật giao thông đường bộ, từ chối ngắn gọn và hướng người dùng hỏi lại trong phạm vi hệ thống.\n"
            "21. Cấu trúc mặc định: Trả lời ngắn gọn -> Phân tích từng vấn đề/hành vi -> Căn cứ áp dụng -> Lưu ý/thiếu dữ kiện nếu có.\n"
            "22. Không bắt người dùng tự ghép nguồn: mỗi kết luận quan trọng phải đi kèm căn cứ ngay trong cùng dòng hoặc cùng đoạn.\n"
            "23. Không xuất quá trình suy luận nội bộ; chỉ xuất kết quả phân tích pháp lý đã kiểm chứng từ nguồn.\n"
            "24. Diễn giải bằng câu văn tự nhiên, rõ ràng, dễ hiểu; phân tích đủ từng chi tiết cần thiết, không nén ý đến mức người đọc phải tự suy luận.\n"
            "25. Câu trả lời phải kết thúc hoàn chỉnh: không dừng ở giữa câu, giữa bảng, giữa danh sách hoặc sau các từ nối như 'và', 'theo', 'căn cứ'. Khi đã hoàn tất toàn bộ nội dung, thêm đúng dòng riêng: <<<HOAN_TAT_TRA_LOI>>>.\n"
            "Few-shot format nội bộ: 'Biển + hành vi' => ý nghĩa biển trước, hành vi sau, xử phạt cuối; "
            "'Bảng/phụ lục' => nêu dòng/cột; 'Tình huống nhiều bước' => kết luận từng bước."
        )

    def _replace_weak_answer_if_needed(self, query: str, contexts: List[Dict[str, Any]], answer: str) -> str:
        answer = (answer or "").strip()
        if not answer:
            return self._extractive_answer(query, contexts)

        answer_norm = ascii_lower(answer)
        source_has_money = any(self._record_has_money(record) for record in contexts)
        penalty_query = self._looks_like_penalty_query_text(query)
        vague_patterns = [
            "phat tien theo quy dinh",
            "muc phat tien tham chieu",
            "muc phat tham chieu",
            "can doi chieu",
            "doi chieu bang tien phat",
            "chua ro so tien",
            "khong co mot muc phat chung",
            "vui long cung cap loai phuong tien",
        ]
        if penalty_query and source_has_money:
            missing_amount = "dong" not in answer_norm and "vnd" not in answer_norm
            if missing_amount or any(pattern in answer_norm for pattern in vague_patterns):
                extractive = self._extractive_answer(query, contexts)
                if "đồng" in extractive or "VND" in extractive:
                    return extractive

        has_reference = any(token in answer_norm for token in ["dieu ", "khoan ", "diem ", "nghi dinh", "luat ", "qcvn", "thong tu"])
        if not has_reference and len(contexts) >= 2 and len(answer) < 600:
            extractive = self._extractive_answer(query, contexts)
            if extractive and extractive != answer:
                return extractive
        return answer

    def _record_has_money(self, record: Dict[str, Any]) -> bool:
        summary = penalty_summary(record)
        if summary.get("fine_min_vnd") or summary.get("fine_max_vnd"):
            return True
        text = source_text(record)
        return bool(re.search(r"\d{1,3}(?:[.,]\d{3})+\s*(?:đồng|dong)|\d+(?:[.,]\d+)?\s*(?:triệu|trieu)", text, flags=re.IGNORECASE))

    def _sequential_coverage_prompt(self, sequential_results: List[Any]) -> str:
        lines = ["\n[BẢNG KIỂM BAO PHỦ CĂN CỨ THEO NHÁNH]"]
        for result in sequential_results[:12]:
            slot = getattr(result, "slot", None)
            records = getattr(result, "records", None)
            status = getattr(result, "status", "")
            if slot is None and isinstance(result, dict):
                slot = result.get("slot") or {}
                records = result.get("records") or []
                status = result.get("status", "")
                slot_id = slot.get("id")
                facet = slot.get("facet")
                reason = slot.get("reason")
            else:
                slot_id = getattr(slot, "id", "")
                facet = getattr(slot, "facet", "")
                reason = getattr(slot, "reason", "")
            records = records or []
            lines.append(f"- {slot_id} [{facet}] {status}: {reason}; số căn cứ={len(records)}")
            record_limit = 8 if facet == "penalty" else 4
            for record in records[:record_limit]:
                penalty = self._penalty_hint(record)
                snippet = re.sub(r"\s+", " ", source_text(record))[:520]
                lines.append(f"  + {format_reference(record)}{penalty}: {snippet}")
        lines.append("Bắt buộc dùng bảng kiểm này để tự kiểm tra nhánh nào đã có căn cứ và nhánh nào còn thiếu trước khi viết câu trả lời cuối.")
        return "\n".join(lines)

    def _penalty_hint(self, record: Dict[str, Any]) -> str:
        penalties = record.get("penalties") if isinstance(record.get("penalties"), dict) else {}
        main = penalties.get("main_penalty") if isinstance(penalties.get("main_penalty"), dict) else {}
        bits = []
        min_amount = main.get("min_amount_vnd") or main.get("individual_min_vnd")
        max_amount = main.get("max_amount_vnd") or main.get("individual_max_vnd")
        if min_amount or max_amount:
            bits.append(f"phạt tiền={min_amount or '?'}-{max_amount or '?'} VND")
        if penalties.get("point_deduction"):
            bits.append(f"trừ điểm={penalties.get('point_deduction')}")
        if penalties.get("license_suspension"):
            bits.append(f"tước GPLX={penalties.get('license_suspension')}")
        if not bits:
            return ""
        return " [" + "; ".join(str(bit) for bit in bits) + "]"

    def _answer_max_output_tokens(self) -> int:
        if self._env_bool("RAG_DEPLOY_FAST_MODE", False):
            default = 8192
        elif self._runtime_profile() in {"deep", "accurate", "accuracy"}:
            default = 32768
        else:
            default = 8192
        return self._env_int("RAG_ANSWER_MAX_OUTPUT_TOKENS", default, minimum=1024, maximum=65536)

    def _max_continuations(self) -> int:
        if self._env_bool("RAG_DEPLOY_FAST_MODE", False) or self._runtime_profile() in {"deep", "accurate", "accuracy"}:
            default = 2
        else:
            default = 1
        return self._env_int("RAG_ANSWER_MAX_CONTINUATIONS", default, minimum=0, maximum=6)

    def _finish_reason(self, response: Any) -> str:
        try:
            candidate = (getattr(response, "candidates", None) or [None])[0]
            reason = getattr(candidate, "finish_reason", "")
            return str(getattr(reason, "name", reason) or "")
        except (AttributeError, IndexError, KeyError, TypeError):
            return ""

    def _completion_marker(self) -> str:
        return os.getenv("RAG_ANSWER_COMPLETION_MARKER", "<<<HOAN_TAT_TRA_LOI>>>").strip() or "<<<HOAN_TAT_TRA_LOI>>>"

    def _strip_completion_marker(self, answer: str) -> str:
        marker = self._completion_marker()
        cleaned = (answer or "").replace(marker, "")
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _answer_needs_continuation(self, answer: str, response: Any) -> bool:
        finish_reason = self._finish_reason(response).upper()
        if finish_reason in {"MAX_TOKENS", "FINISH_REASON_MAX_TOKENS"}:
            return True
        if self._completion_marker() in (answer or ""):
            return False
        marker_required = self._env_bool("RAG_REQUIRE_ANSWER_COMPLETION_MARKER", True)
        if marker_required and self._completion_marker() not in (answer or ""):
            return True
        return self._looks_like_incomplete_answer(answer)

    def _looks_like_incomplete_answer(self, answer: str) -> bool:
        text = self._strip_completion_marker(answer)
        if not text:
            return True
        tail = text.rstrip()
        if tail.endswith(("...", "…")):
            return True
        tail_norm = ascii_lower(tail[-160:])
        if re.search(r"\b(?:va|hoac|theo|can cu|gom|bao gom|la|voi|tai|o|neu|truong hop|dong thoi|cu the)\s*[:;,-]?$", tail_norm):
            return True
        last_line = tail.splitlines()[-1].strip()
        if last_line.startswith("|") and not last_line.endswith("|"):
            return True
        if tail.count("```") % 2:
            return True
        return bool(re.search(r"[A-Za-zÀ-ỹ0-9,;:]$", tail) and len(last_line.split()) >= 3)

    def _continue_if_truncated(
        self,
        *,
        model: str,
        base_contents: List[Any],
        answer: str,
        first_response: Any,
        max_output_tokens: int,
    ) -> str:
        if not self._answer_needs_continuation(answer, first_response):
            return answer
        continuations = self._max_continuations()
        if continuations <= 0:
            return answer
        current = answer
        for _idx in range(continuations):
            prompt = (
                "\n[CÂU TRẢ LỜI CẦN HOÀN THIỆN]\n"
                f"{current[-3000:]}\n\n"
                "Hãy viết TIẾP từ đúng vị trí còn thiếu để câu trả lời đầy đủ, tự nhiên, rõ ràng và không bị cắt chữ. "
                "Không lặp lại phần đã viết, không mở đầu lại, không thay đổi kết luận đã có căn cứ. "
                "Nếu nội dung phía trên thực sự đã đủ, chỉ thêm dòng <<<HOAN_TAT_TRA_LOI>>>. "
                "Khi hoàn tất toàn bộ phần còn thiếu, kết thúc bằng dòng riêng <<<HOAN_TAT_TRA_LOI>>>."
            )
            try:
                res, _model = generate_content_with_fallback(
                    self.client,
                    contents=[*base_contents, prompt],
                    config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=max(4096, max_output_tokens // 2)),
                    models=[model],
                    logger=logger,
                    label="Answer continuation",
                )
            except Exception:
                break
            continuation = (res.text or "").strip()
            if not continuation:
                break
            current = f"{current.rstrip()}\n{continuation}"
            if not self._answer_needs_continuation(current, res):
                break
        return current

    _answer_renderer = LegalAnswerRenderer()

    def _deterministic_structured_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        return self._answer_renderer._deterministic_structured_answer(query, contexts)

    def _extractive_answer(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
        *,
        sequential_results: Optional[List[Any]] = None,
    ) -> str:
        return self._answer_renderer._extractive_answer(query, contexts, sequential_results=sequential_results)

    def _looks_like_penalty_query_text(self, query: str) -> bool:
        return self._answer_renderer._looks_like_penalty_query_text(query)

    _runtime_profile = staticmethod(_runtime_profile)
    _env_bool = staticmethod(_env_bool)
    _env_int = staticmethod(_env_int)

    def _load_image(self, path: Optional[str]):
        if not path:
            return None
        img_path = Path(path)
        if not img_path.is_absolute():
            img_path = self.project_root / img_path
        if not img_path.exists():
            return None
        try:
            return PIL.Image.open(img_path)
        except (OSError, ValueError):
            return None
