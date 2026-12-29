"""Regression tests for Legal-QA-Traffic-Laws decimal VND parsing, pickle-free caches, CORS safety, and upload bounds."""

from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]


class LegalQAPhase23RegressionTests(unittest.TestCase):
    def test_parse_vnd_amount_handles_decimal_millions_and_grouped_thousands(self):
        from src.rag.extractive_fine_calculator import parse_vnd_amount

        self.assertEqual(parse_vnd_amount("1.5", "triệu đồng"), 1_500_000)
        self.assertEqual(parse_vnd_amount("1,5", "triệu đồng"), 1_500_000)
        self.assertEqual(parse_vnd_amount("0.8", "triệu đồng"), 800_000)
        self.assertEqual(parse_vnd_amount("18", "triệu đồng"), 18_000_000)
        self.assertEqual(parse_vnd_amount("800.000", "đồng"), 800_000)
        self.assertEqual(parse_vnd_amount("1.500.000", "đồng"), 1_500_000)

    def test_no_pickle_used_in_hybrid_vector_store_or_record_expander(self):
        for rel in ("src/rag/hybrid_vector_store.py", "src/rag/record_expander.py"):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("import pickle", src, f"Unsafe pickle still imported in {rel}")
            self.assertNotIn("pickle.load", src, f"Unsafe pickle.load still present in {rel}")

    def test_cors_does_not_combine_wildcard_origin_with_credentials(self):
        from api.main import app

        for mw in app.user_middleware:
            if mw.cls.__name__ == "CORSMiddleware":
                origins = mw.kwargs.get("allow_origins", [])
                creds = mw.kwargs.get("allow_credentials", False)
                self.assertFalse("*" in origins and creds, "CORS must not pair allow_origins=['*'] with allow_credentials=True")

    def test_docker_compose_does_not_hardcode_plaintext_passwords(self):
        yml = (REPO_ROOT / "docker-compose.rag.yml").read_text(encoding="utf-8")
        self.assertNotIn("POSTGRES_PASSWORD: legalrag\n", yml)
        self.assertNotIn("MINIO_ROOT_PASSWORD: minioadmin\n", yml)
