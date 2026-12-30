#!/usr/bin/env python3
"""Deterministic AST, static, and Git-path anti-slop gate for portfolio repositories.

Single Source of Truth (SSOT): ~/GitHub-Workspace/scripts/audit_anti_slop.py
Synced standalone CI entrypoint per repo: scripts/anti_slop_gate.py
Use `--sync` from the workspace root to propagate rule updates and `--check-sync` to verify parity.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

GATE_RULE_VERSION = "1.1.1"

VENDOR_PREFIXES = (
    "public/admin/",
    "public/clients/",
    "wwwroot/lib/",
    "vendor/",
    "node_modules/",
    "Pods/",
    ".gradle/",
    "build/",
    ".build/",
    "dist/",
    ".next/",
)

SKIP_WALK_DIRS = {
    ".git",
    "node_modules",
    ".next",
    "vendor",
    ".venv",
    "venv",
    "bin",
    "obj",
    "build",
    ".build",
    "dist",
    "Pods",
    ".gradle",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

SKIP_GENERATED_FILES = {
    "_ide_helper.php",
    "_ide_helper_models.php",
    ".phpstorm.meta.php",
}

CODE_EXTS = {".py", ".ts", ".tsx", ".js", ".jsx", ".kt", ".swift", ".php", ".cs"}

EMOJI_COMMENT_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U00002B50\U0001F440-\U0001F4FF\U0001F525\U00002705\U0000274C\U000026A0]"
)
STEP_TUTORIAL_RE = re.compile(
    r"^\s*(?:#|//)\s*(?:\d+\.\s+|(?:Step|Bước|BƯỚC)\s*\d+\s*[:.])"
)
LLM_CHAT_MARKER_RE = re.compile(
    r"(?:AI[-_ ]generated|Generated\s+by\s+(?:AI|ChatGPT|Claude|Copilot|LLM)|"
    r"NGUYÊN NHÂN GÂY LỖI|HÀM MỚI:|SỬA HÀM NÀY)",
    re.IGNORECASE,
)
PROD_MOCK_RE = re.compile(
    r"(?:\bMOCK_[A-Z0-9_]+\b|Giả lập|Trả về mẫu dữ liệu giả|via\.placeholder\.com)",
)
TS_TYPE_ESCAPE_RE = re.compile(
    r"(?::\s*any\b|\bas\s+any\b|<any>|,\s*any\s*>|\bany\[\]|@ts-ignore|@ts-expect-error)"
)
COMMENTED_API_RE = re.compile(
    r"^\s*//\s*(?:const|let|var)\s+\w+\s*=\s*await\s+api\."
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_test_or_seed(rel_path: str) -> bool:
    lowered = rel_path.lower()
    return any(
        token in lowered
        for token in (
            "test",
            ".spec.",
            "seed",
            "migration",
            "dbinitializer",
            "audit_anti_slop.py",
            "anti_slop_gate.py",
        )
    )


def is_vendor_or_lock(rel_path: str) -> bool:
    if rel_path.startswith(VENDOR_PREFIXES):
        return True
    return rel_path.endswith(
        (".min.js", ".min.css", ".map", "package-lock.json", "yarn.lock", "composer.lock")
    )


def list_repo_files(repo_path: Path) -> list[str]:
    if (repo_path / ".git").exists() and shutil.which("git"):
        raw = subprocess.check_output(
            ["git", "-C", str(repo_path), "ls-files", "-z"], text=False
        ).split(b"\0")
        return [item.decode("utf-8", errors="replace") for item in raw if item]

    files: list[str] = []
    for root, dirs, filenames in os.walk(repo_path):
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in SKIP_WALK_DIRS and not d.startswith((".venv", "venv"))
        )
        root_p = Path(root)
        for fname in sorted(filenames):
            if fname in SKIP_GENERATED_FILES:
                continue
            rel = (root_p / fname).relative_to(repo_path).as_posix()
            files.append(rel)
    return files


def audit_repo(repo_path: Path, expected_gate_sha256: str | None = None) -> dict[str, list[str]]:
    issues: dict[str, list[str]] = defaultdict(list)
    tracked = list_repo_files(repo_path)

    gate_file = repo_path / "scripts" / "anti_slop_gate.py"
    if expected_gate_sha256 and gate_file.is_file():
        actual_sha = sha256_bytes(gate_file.read_bytes())
        if actual_sha != expected_gate_sha256:
            issues["gate_version_drift"].append(
                f"scripts/anti_slop_gate.py sha256={actual_sha[:12]} != ssot={expected_gate_sha256[:12]} (v{GATE_RULE_VERSION})"
            )

    for rel in tracked:
        if "AI_generated" in rel or "ai_generated" in rel.lower():
            issues["ai_named_path"].append(rel)
        if os.path.basename(rel) == "README.MD":
            issues["uppercase_readme"].append(rel)
        if rel.startswith("legacy/") or "/legacy/" in rel:
            issues["legacy_directory"].append(rel)
        if rel.startswith(("backend/uploads/", "wwwroot/uploads/", "uploads/")) and os.path.basename(rel) != ".gitkeep":
            issues["tracked_runtime_upload"].append(rel)
        if rel.startswith("chatbot/cache/") and os.path.basename(rel) != ".gitkeep":
            issues["tracked_chatbot_cache"].append(rel)
        if rel.endswith(" .ipynb") or " . " in rel:
            issues["malformed_notebook_filename"].append(rel)
        if rel.endswith(".pyc") or "/__pycache__/" in rel:
            issues["tracked_pycache"].append(rel)

        if is_vendor_or_lock(rel):
            continue

        ext = os.path.splitext(rel)[1].lower()
        full = repo_path / rel
        if not full.exists():
            continue

        if ext == ".ipynb":
            try:
                nb = json.loads(full.read_text(encoding="utf-8", errors="replace"))
                dirty = sum(
                    1
                    for cell in nb.get("cells", [])
                    if cell.get("outputs") or cell.get("execution_count") is not None
                )
                if dirty > 0:
                    issues["unstripped_notebook_outputs"].append(f"{rel} ({dirty} cells)")
            except (OSError, UnicodeDecodeError, ValueError, SyntaxError) as exc:
                issues["invalid_notebook"].append(f"{rel}: {exc}")
            continue

        if ext == ".md":
            text = full.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(text.splitlines(), 1):
                if "AI_generated" in line:
                    issues["ai_meta_in_docs"].append(f"{rel}:{idx}")
            continue

        if ext not in CODE_EXTS:
            continue

        text = full.read_text(encoding="utf-8", errors="replace")
        if len(text.strip()) == 0 and os.path.basename(rel) != "__init__.py":
            issues["empty_source_file"].append(rel)
            continue

        lines = text.splitlines()
        test_or_seed = is_test_or_seed(rel)

        if not test_or_seed and len(lines) > 800:
            issues["prod_monolith_gt_800_loc"].append(f"{rel} ({len(lines)} LOC)")

        for idx, line in enumerate(lines, 1):
            if not test_or_seed and LLM_CHAT_MARKER_RE.search(line):
                issues["llm_chat_marker"].append(f"{rel}:{idx}: {line.strip()[:80]}")
            if STEP_TUTORIAL_RE.search(line):
                issues["step_tutorial_comment"].append(f"{rel}:{idx}: {line.strip()[:80]}")
            if COMMENTED_API_RE.search(line):
                issues["commented_out_api_call"].append(f"{rel}:{idx}: {line.strip()[:80]}")

            comment_match = re.search(r"(#|//|/\*).*$", line)
            if (
                comment_match
                and "http://" not in line
                and "https://" not in line
                and EMOJI_COMMENT_RE.search(comment_match.group(0))
            ):
                issues["emoji_in_comment"].append(
                    f"{rel}:{idx}: {comment_match.group(0).strip()[:80]}"
                )

            if not test_or_seed and PROD_MOCK_RE.search(line):
                issues["prod_mock_or_fake_stub"].append(f"{rel}:{idx}: {line.strip()[:80]}")

            if ext in {".ts", ".tsx"} and not test_or_seed and TS_TYPE_ESCAPE_RE.search(line):
                issues["ts_prod_type_escape"].append(f"{rel}:{idx}: {line.strip()[:80]}")

        if ext == ".py":
            try:
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    if isinstance(node, ast.ExceptHandler):
                        if node.type is None:
                            issues["py_bare_except"].append(f"{rel}:{node.lineno}")
                        elif len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                            issues["py_silent_except_pass"].append(f"{rel}:{node.lineno}")
                        elif (
                            isinstance(node.type, ast.Name)
                            and node.type.id in {"Exception", "BaseException"}
                            and len(node.body) == 1
                            and isinstance(node.body[0], (ast.Continue, ast.Return))
                        ):
                            issues["py_broad_silent_swallow"].append(f"{rel}:{node.lineno}")
            except SyntaxError as exc:
                issues["py_syntax_error"].append(f"{rel}:{exc.lineno}: {exc.msg}")

    return dict(issues)


def sync_workspace_gates(ssot_path: Path, repo_paths: list[Path], write: bool) -> tuple[int, list[str]]:
    payload = ssot_path.read_bytes()
    ssot_sha = sha256_bytes(payload)
    drifted: list[str] = []
    synced = 0
    for repo in repo_paths:
        gate_file = repo / "scripts" / "anti_slop_gate.py"
        if not gate_file.is_file():
            continue
        current_sha = sha256_bytes(gate_file.read_bytes())
        if current_sha != ssot_sha:
            if write:
                gate_file.write_bytes(payload)
                gate_file.chmod(0o755)
                synced += 1
            else:
                drifted.append(f"{repo.name}: {current_sha[:12]} != {ssot_sha[:12]}")
        else:
            synced += 1
    return synced, drifted


def resolve_default_repos(script_path: Path) -> tuple[list[Path], bool]:
    ws_root = script_path.parent.parent
    repos_dir = ws_root / "repositories"
    if repos_dir.is_dir():
        repo_paths = sorted(
            p for p in repos_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )
        profile = ws_root / "profile-readme"
        if profile.is_dir():
            repo_paths.append(profile)
        return repo_paths, True
    return [ws_root], False


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit repository or workspace for AI slop.")
    parser.add_argument("targets", nargs="*", help="Repository paths (defaults to current repo or workspace)")
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    parser.add_argument("--version", action="store_true", help="Print centralized gate rule version and SHA-256")
    parser.add_argument("--sync", action="store_true", help="Synchronize SSOT rule gate across repository copies")
    parser.add_argument("--check-sync", action="store_true", help="Verify all repository gate copies match SSOT SHA-256")
    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    ssot_sha = sha256_bytes(script_path.read_bytes())

    if args.version:
        print(f"anti-slop-gate v{GATE_RULE_VERSION} (sha256={ssot_sha[:16]})")
        return 0

    if args.targets:
        repo_paths = [Path(t).resolve() for t in args.targets]
        is_workspace_ssot = False
    else:
        repo_paths, is_workspace_ssot = resolve_default_repos(script_path)

    if args.sync:
        synced, _ = sync_workspace_gates(script_path, repo_paths, write=True)
        print(f"Synchronized anti-slop gate v{GATE_RULE_VERSION} (sha256={ssot_sha[:12]}) across {synced} repositories.")
        if not args.check_sync and not args.json:
            return 0

    if args.check_sync:
        checked, drifted = sync_workspace_gates(script_path, repo_paths, write=False)
        if drifted:
            print(f"FAIL: {len(drifted)} repository gate copies drifted from SSOT v{GATE_RULE_VERSION} ({ssot_sha[:12]}):")
            for item in drifted:
                print(f"  - {item}")
            return 1
        print(f"PASS: {checked} repository gate copies match SSOT v{GATE_RULE_VERSION} (sha256={ssot_sha[:12]}).")
        if not args.targets and not args.json:
            return 0

    enforce_sha = ssot_sha if is_workspace_ssot else None
    all_reports: dict[str, dict[str, list[str]]] = {}
    total_violations = 0
    for repo in repo_paths:
        report = audit_repo(repo, expected_gate_sha256=enforce_sha)
        count = sum(len(v) for v in report.values())
        total_violations += count
        all_reports[repo.name] = report

    if args.json:
        print(
            json.dumps(
                {
                    "gate_rule_version": GATE_RULE_VERSION,
                    "gate_sha256": ssot_sha,
                    "total_violations": total_violations,
                    "repos": all_reports,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        for repo_name, report in all_reports.items():
            count = sum(len(v) for v in report.values())
            status = "PASS" if count == 0 else f"FAIL ({count} violations)"
            print(f"[{repo_name}] {status}")
            for category, entries in sorted(report.items()):
                print(f"  - {category}: {len(entries)}")
                for sample in entries[:5]:
                    print(f"      * {sample}")
        print(
            f"\nTotal violations across {len(repo_paths)} repositories "
            f"(rule v{GATE_RULE_VERSION}, sha256={ssot_sha[:12]}): {total_violations}"
        )

    return 0 if total_violations == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
