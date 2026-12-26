"""Check current navigation and optional GitHub candidates without staging files.

This is a bounded local hygiene scan, not a guarantee of legal/privacy clearance.
Detected values are never printed; reports contain only rule, path and line.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
SECRET_RULES = {
    "openai_key": re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{30,}"),
    "github_token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "student_identifier": re.compile(r"\b1NH\d{2}AI\d{3}\b", re.I),
    "personal_machine_path": re.compile(r"/(?:Users|home)/[^/\s]+/"),
    "private_document_reference": re.compile(r"\.(?:codex|agents|claude)/|(?:private|local)[_-]notes/", re.I),
}


def candidates():
    result = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT, check=True, capture_output=True)
    return sorted(set(path for path in result.stdout.decode().split("\0") if path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    issues = []
    ledger = json.loads((ROOT / "experiments/studies.json").read_text(encoding="utf-8"))
    for study in ledger["studies"]:
        for path in study["code"] + study["readouts"]:
            if not (ROOT / path).exists():
                issues.append({"rule": "missing_catalogue_path", "path": path})
    docs = [ROOT / path for path in (
        "README.md", "NOTICE.md", "docs/README.md", "docs/MODEL_CARD.md",
        "docs/ARCHITECTURE.md", "docs/EVALUATION.md", "docs/PROJECT_STATUS.md",
        "docs/PROJECT_CHARTER.md", "docs/DECISION_LOG.md",
        "experiments/README.md", "experiments/HISTORY.md", "experiments/ASSETS.md",
        "experiments/TEMPLATE.md", "experiments/RETENTION.md", "tools/README.md",
        "code/README.md", "code/frontend/README.md", "code/research/README.md",
        "references/README.md",
    )]
    visible = set(candidates())
    docs += [p for p in (ROOT / "docs/guides").glob("*.md") if p.relative_to(ROOT).as_posix() in visible]
    docs += sorted((ROOT / "docs/experiments").glob("*.md"))
    for document in docs:
        if not document.exists():
            issues.append({"rule": "missing_current_document", "path": str(document.relative_to(ROOT))})
            continue
        for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
            target = match.group(1).strip("<>").split("#")[0]
            if not target or target.startswith(("http:", "https:", "mailto:")):
                continue
            if not (document.parent / unquote(target)).exists():
                issues.append({"rule": "broken_current_link", "path": str(document.relative_to(ROOT)), "target": target})
    public_files = []
    total_bytes = 0
    if args.public:
        public_files = candidates()
        public_set = set(public_files)
        ignored = subprocess.run(
            ["git", "check-ignore", "--no-index", "--stdin", "-z"],
            cwd=ROOT, input=("\0".join(public_files) + "\0").encode(),
            capture_output=True,
        )
        if ignored.returncode not in (0, 1):
            raise RuntimeError("Could not validate the public exclusion rules")
        for relative in filter(None, ignored.stdout.decode().split("\0")):
            issues.append({"rule": "ignored_file_selected_for_git", "path": relative})
        def published(relative):
            return relative in public_set or any(p.startswith(relative.rstrip("/") + "/") for p in public_set)
        for study in ledger["studies"]:
            for relative in study["code"] + study["readouts"]:
                if not published(relative):
                    issues.append({"rule": "unpublished_catalogue_path", "path": relative})
        for document in docs:
            if not document.exists() or not published(document.relative_to(ROOT).as_posix()):
                continue
            for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
                target = match.group(1).strip("<>").split("#")[0]
                if not target or target.startswith(("http:", "https:", "mailto:")):
                    continue
                resolved = (document.parent / unquote(target)).resolve()
                if resolved.is_relative_to(ROOT) and not published(resolved.relative_to(ROOT).as_posix()):
                    issues.append({"rule": "unpublished_current_link", "path": document.relative_to(ROOT).as_posix(), "target": target})
        for relative in public_files:
            path = ROOT / relative
            if not path.is_file():
                continue
            private_directories = {".codex", ".agents", ".claude", ".aws", "skills", "private_notes", "chat_history"}
            if path.name in {"AGENTS.md", "SKILL.md"} or private_directories.intersection(Path(relative).parts):
                issues.append({"rule": "non_public_project_file", "path": relative})
            size = path.stat().st_size
            total_bytes += size
            if size > 10_000_000:
                issues.append({"rule": "large_git_candidate_over_10MB", "path": relative, "bytes": size})
            if path.name.startswith(".env") and path.name != ".env.example":
                issues.append({"rule": "private_environment_file", "path": relative})
            if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf", ".ico", ".woff", ".woff2"):
                continue
            content = path.read_bytes()
            if b"\0" in content[:1024]:
                continue
            text = content.decode("utf-8", errors="replace")
            for rule, pattern in SECRET_RULES.items():
                for match in pattern.finditer(text):
                    issues.append({"rule": rule, "path": relative, "line": text.count("\n", 0, match.start()) + 1})
    result = {"status": "passed" if not issues else "needs_attention", "study_records": len(ledger["studies"]), "current_documents_checked": len(docs), "public_candidates": len(public_files), "candidate_bytes": total_bytes, "issues": issues, "note": "Read-only source and navigation checks; original project code uses MIT and external material retains its own terms."}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if not issues else 1)


if __name__ == "__main__":
    main()
