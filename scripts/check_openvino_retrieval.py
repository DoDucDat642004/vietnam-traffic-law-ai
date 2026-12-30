"""Check the bundled Vietnamese encoder and reranker on CPU without downloads."""

import os


def main() -> None:
    os.environ.update(
        HF_HUB_OFFLINE="1",
        RAG_ALLOW_MODEL_DOWNLOAD="false",
        RAG_ALLOW_RERANKER_DOWNLOAD="false",
        RAG_OPENVINO_EXPORT="false",
        RAG_OPENVINO_RERANKER_EXPORT="false",
        RAG_OPENVINO_DEVICE="CPU",
        RAG_RERANKER_DEVICE="CPU",
    )
    import numpy as np

    from src.rag.embedding_backends import OpenVINOEmbedder
    from src.rag.reranker_backends import OpenVINOReranker

    query = "Biển báo cấm đi ngược chiều"
    passages = ["Biển báo P.102 cấm đi ngược chiều", "Thủ tục đăng ký xe máy"]
    encoder = OpenVINOEmbedder("bkai-foundation-models/vietnamese-bi-encoder")
    vectors = encoder.encode([query, *passages])
    if vectors.shape != (3, 768) or not np.isfinite(vectors).all():
        raise RuntimeError("Unexpected encoder output")
    similarities = vectors[1:] @ vectors[0]
    if similarities[0] <= similarities[1]:
        raise RuntimeError(f"Unexpected encoder ranking {similarities}")

    scores = OpenVINOReranker().predict([(query, passage) for passage in passages])
    if scores.size != 2 or not np.isfinite(scores).all() or scores[0] <= scores[1]:
        raise RuntimeError(f"Unexpected reranker output {scores}")
    print(f"Embedding similarities {similarities}, reranker scores {scores}")


if __name__ == "__main__":
    main()
