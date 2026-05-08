from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from utils.faiss_utils import (
    build_faiss_index_from_embeddings,
    load_faiss_index,
    load_gallery_metadata,
    resolve_gallery_path,
    search_faiss_index,
    validate_index_against_gallery,
)
from utils.model import get_device, load_arcface_model, resolve_model_checkpoint
from utils.transforms import build_inference_transform


@dataclass
class SearchResult:
    rank: int
    score: float
    path: Path
    image: Image.Image


def _load_gallery_image(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def load_retrieval_assets(
    project_root: str | Path,
    model_path: str | Path,
    index_path: str | Path,
    gallery_embs_path: str | Path,
    gallery_paths_path: str | Path,
    gallery_dir: str | Path,
) -> dict[str, Any]:
    device = get_device()
    resolved_model_path, model_source = resolve_model_checkpoint(model_path)
    model = load_arcface_model(model_path=resolved_model_path, embedding_dim=256)
    metadata = load_gallery_metadata(
        gallery_paths_path=gallery_paths_path,
        gallery_embs_path=gallery_embs_path,
        gallery_dir=gallery_dir,
        project_root=project_root,
    )

    index = None
    index_source = ""
    recovery_note = None

    if Path(index_path).exists():
        try:
            index = load_faiss_index(index_path=index_path)
            if metadata["embedding_dim"] is None:
                raise ValueError("Gallery embedding dimension could not be inferred from the uploaded artifacts.")
            validate_index_against_gallery(
                index=index,
                gallery_size=metadata["gallery_size"],
                embedding_dim=metadata["embedding_dim"],
            )
            index_source = "precomputed faiss.index"
        except Exception as exc:
            recovery_note = f"Uploaded FAISS index could not be used: {exc}"

    if index is None and metadata["embeddings_aligned"] and metadata["precomputed_embeddings"] is not None:
        index = build_faiss_index_from_embeddings(metadata["precomputed_embeddings"])
        index_source = "gallery_embs.npy"
        if recovery_note is None:
            recovery_note = "FAISS index file was missing, so an in-memory index was built from uploaded embeddings."

    if index is None:
        raise ValueError(
            "No valid FAISS index is available and `gallery_embs.npy` is missing or misaligned with "
            "`gallery_paths.pkl`. Upload the finalized aligned retrieval artifacts."
        )

    return {
        "device": device,
        "model": model,
        "model_source": model_source,
        "resolved_model_path": resolved_model_path,
        "index": index,
        "gallery_root": metadata["gallery_root"],
        "gallery_paths": metadata["gallery_paths"],
        "project_root": metadata["project_root"],
        "embedding_dim": metadata["embedding_dim"] or 256,
        "transform": build_inference_transform(),
        "metadata_root": metadata["metadata_root"],
        "index_source": index_source,
        "recovery_note": recovery_note,
    }


def generate_embedding(
    image: Image.Image,
    model: torch.nn.Module,
    transform,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    tensor = transform(image).unsqueeze(0).to(device)

    start = perf_counter()
    with torch.inference_mode():
        embedding = model(tensor)
        embedding = F.normalize(embedding, p=2, dim=1)
    inference_ms = (perf_counter() - start) * 1000.0

    vector = embedding.detach().cpu().numpy().astype("float32")
    return vector, inference_ms


def run_retrieval(
    query_image: Image.Image,
    top_k: int,
    model: torch.nn.Module,
    index,
    gallery_paths: list[str],
    gallery_root: Path,
    project_root: Path,
    transform,
    device: torch.device,
    metadata_root: Path | None = None,
) -> tuple[list[SearchResult], dict[str, float]]:
    # Explicitly convert top_k to int (handle string values from deployment)
    top_k = int(top_k)
    
    if top_k <= 0:
        raise ValueError(f"Top-K must be greater than zero, got {top_k}")

    metadata_root = metadata_root or gallery_root
    query_embedding, inference_ms = generate_embedding(
        image=query_image,
        model=model,
        transform=transform,
        device=device,
    )
    scores, indices, search_ms = search_faiss_index(index=index, query_embedding=query_embedding, top_k=top_k)

    results: list[SearchResult] = []
    for rank, (score, gallery_idx) in enumerate(zip(scores, indices), start=1):
        if gallery_idx < 0 or gallery_idx >= len(gallery_paths):
            continue

        resolved_path = resolve_gallery_path(
            raw_path=gallery_paths[gallery_idx],
            project_root=project_root,
            gallery_root=gallery_root,
            metadata_root=metadata_root,
        )
        results.append(
            SearchResult(
                rank=rank,
                score=float(score),
                path=resolved_path,
                image=_load_gallery_image(resolved_path),
            )
        )

    return results, {"inference_ms": inference_ms, "search_ms": search_ms}
