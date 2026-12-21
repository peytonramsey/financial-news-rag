"""Download a pinned snapshot of the production index for offline evaluation.

The live index is rebuilt every week, so the evaluation pins one Hugging Face
Space revision. The retrieval labels in retrieval_questions.yaml refer to the
articles in that revision. Files go to eval/.cache/ (git-ignored): the
articles are third-party news text and are not redistributed in this repo.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import list_repo_files, snapshot_download

SPACE_ID = "peytonramsey/financial-news-analyst-rag"
#: Weekly article refresh of 2026-12-21 (100 articles, 2026-11-30 to 2026-12-21).
REVISION = "aada7762033e0efbb592e0ac41a21c3598315fa4"
CACHE_DIR = Path(__file__).resolve().parent / ".cache" / REVISION[:12]


def ensure_snapshot() -> Path:
    """Download data/ from the pinned Space revision if needed; return the local data dir."""
    data_dir = CACHE_DIR / "data"
    if not (data_dir / "vectorstore" / "chroma.sqlite3").exists():
        files = [f for f in list_repo_files(SPACE_ID, repo_type="space", revision=REVISION)
                 if f.startswith("data/")]
        snapshot_download(SPACE_ID, repo_type="space", revision=REVISION,
                          allow_patterns=files, local_dir=CACHE_DIR)
    return data_dir


if __name__ == "__main__":
    print(ensure_snapshot())
