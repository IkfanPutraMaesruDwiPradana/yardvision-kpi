"""Sync this repository to a Hugging Face Docker Space (used by the deploy workflow)."""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("deploy_space")

ROOT = Path(__file__).resolve().parents[2]
FRONT_MATTER = """---
title: YardVision KPI
emoji: 🚢
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
short_description: Container damage detection, logistics KPI and port forecast
---

"""
IGNORE = [".git/*", ".github/*", ".venv/*", "data/*", "runs/*", "mlruns/*", "reports/*",
          "outputs/sample_check/*", "notebooks/*", "*.zip", "*.pt", "*.patch", "*.joblib",
          "models/sample_check_synthetic.onnx", "**/__pycache__/*", ".pytest_cache/*", ".ruff_cache/*"]


def main() -> None:
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{os.environ.get('HF_SPACE_NAME', 'yardvision-kpi')}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    log.info("Space: %s", repo_id)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "space"
        shutil.copytree(ROOT, stage, ignore=shutil.ignore_patterns(".git"))
        readme = stage / "README.md"
        readme.write_text(FRONT_MATTER + readme.read_text(encoding="utf-8"), encoding="utf-8")
        api.upload_folder(folder_path=str(stage), repo_id=repo_id, repo_type="space",
                          ignore_patterns=IGNORE,
                          commit_message=f"Sync from GitHub {os.environ.get('GITHUB_SHA', '')[:7]}")
    log.info("Selesai: https://huggingface.co/spaces/%s", repo_id)


if __name__ == "__main__":
    main()
