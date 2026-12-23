"""Deploy the app to a Hugging Face Space (Docker SDK).

    hf auth login                                  # once, with a write token
    python scripts/deploy_hf.py                    # creates/updates <you>/recall-rag
    python scripts/deploy_hf.py --name my-space --dry-run

Only an explicit allowlist of files is uploaded (source code, the frontend,
the sample PDFs, the Space Dockerfile and card), never .env, the chat
database, indexes or uploads. The staged files are scanned for API-key
patterns and the upload is refused if one is found.

After the first deploy, add the Groq key as a Space secret named
GROQ_API_KEY (Space -> Settings -> Variables and secrets). Without it the
app still works, in extractive (no-LLM) mode.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import re
import shutil
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# (source, destination in the Space). Directories are copied recursively.
INCLUDE = [
    ("backend", "backend"),
    ("ingestion", "ingestion"),
    ("indexing", "indexing"),
    ("retrieval", "retrieval"),
    ("generation", "generation"),
    ("frontend", "frontend"),
    ("requirements.txt", "requirements.txt"),
    ("deploy/huggingface/Dockerfile", "Dockerfile"),
    ("deploy/huggingface/README.md", "README.md"),
]
SAMPLES = ("eval/fixtures/benchmark", "samples")

EXCLUDE = [
    "__pycache__", "*.pyc", ".env", ".env.*", "*.db", "*.db-*", "*.sqlite*",
    "_indices", "_figures", "data",                      # runtime data in backend/
    "node_modules", ".next", "out", "*.tsbuildinfo", "next-env.d.ts",
    "images",                                           # frontend/public/images (unused, not ours)
    "requirements-web.txt",
]
SECRET = re.compile(r"gsk_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}")


def excluded(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in EXCLUDE)


def stage(dest: str) -> list[str]:
    files = []
    for src, dst in INCLUDE:
        src_path = os.path.join(ROOT, src)
        if os.path.isfile(src_path):
            os.makedirs(os.path.dirname(os.path.join(dest, dst)) or dest, exist_ok=True)
            shutil.copy2(src_path, os.path.join(dest, dst))
            files.append(dst)
            continue
        for dirpath, dirnames, filenames in os.walk(src_path):
            dirnames[:] = [d for d in dirnames if not excluded(d)]
            for f in filenames:
                if excluded(f):
                    continue
                rel = os.path.relpath(os.path.join(dirpath, f), src_path)
                out = os.path.join(dest, dst, rel)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                shutil.copy2(os.path.join(dirpath, f), out)
                files.append(os.path.join(dst, rel).replace(os.sep, "/"))
    src_dir, dst_dir = SAMPLES
    os.makedirs(os.path.join(dest, dst_dir), exist_ok=True)
    for f in sorted(os.listdir(os.path.join(ROOT, src_dir))):
        if f.lower().endswith(".pdf"):
            shutil.copy2(os.path.join(ROOT, src_dir, f), os.path.join(dest, dst_dir, f))
            files.append(f"{dst_dir}/{f}")
    return files


def scan_for_secrets(dest: str, files: list[str]) -> list[str]:
    hits = []
    for rel in files:
        if rel.endswith((".pdf", ".png", ".jpg", ".ico", ".woff", ".woff2")):
            continue
        with open(os.path.join(dest, rel), encoding="utf-8", errors="ignore") as f:
            if SECRET.search(f.read()):
                hits.append(rel)
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="recall-rag", help="Space name (default: recall-rag)")
    ap.add_argument("--private", action="store_true", help="create the Space as private")
    ap.add_argument("--dry-run", action="store_true", help="stage and list files, upload nothing")
    args = ap.parse_args()

    dest = tempfile.mkdtemp(prefix="hf_space_")
    try:
        files = stage(dest)
        hits = scan_for_secrets(dest, files)
        if hits:
            sys.exit(f"Refusing to upload: possible API keys in {hits}")
        size = sum(os.path.getsize(os.path.join(dest, f)) for f in files)
        print(f"Staged {len(files)} files ({size / 1e6:.1f} MB), no secrets found.")
        if args.dry_run:
            for f in sorted(files):
                print("  ", f)
            return

        from huggingface_hub import HfApi

        api = HfApi()
        user = api.whoami()["name"]
        repo_id = f"{user}/{args.name}"
        api.create_repo(repo_id, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
        api.upload_folder(
            folder_path=dest, repo_id=repo_id, repo_type="space",
            commit_message="Deploy Recall", delete_patterns=["*"],  # mirror: drop files removed locally
        )
        print(f"\nDeployed: https://huggingface.co/spaces/{repo_id}")
        print("The first build takes about 10 minutes. Add GROQ_API_KEY under Settings -> Variables and secrets.")
    finally:
        shutil.rmtree(dest, ignore_errors=True)


if __name__ == "__main__":
    main()
