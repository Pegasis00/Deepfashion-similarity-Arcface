from __future__ import annotations

import pickle
from pathlib import Path
from time import perf_counter
from typing import Any

import faiss
import numpy as np
import streamlit as st


def ensure_exists(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def coerce_gallery_paths(payload: Any) -> list[str]:
    if isinstance(payload, dict):
        for key in ("gallery_paths", "paths", "items"):
            if key in payload:
                payload = payload[key]
                break

    if isinstance(payload, np.ndarray):
        payload = payload.tolist()

    if not isinstance(payload, (list, tuple)):
        raise TypeError("`gallery_paths.pkl` must contain a list-like collection of image paths.")

    return [str(item) for item in payload]


@st.cache_resource(show_spinner=False)
def load_faiss_index(index_path: str | Path):
    index_path = ensure_exists(Path(index_path), "FAISS index")
    index = faiss.read_index(str(index_path))

    if getattr(index, "metric_type", faiss.METRIC_INNER_PRODUCT) != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("The FAISS index must use inner-product search (`IndexFlatIP`) for cosine similarity.")

    return index


@st.cache_resource(show_spinner=False)
def load_gallery_metadata(
    gallery_paths_path: str | Path,
    gallery_embs_path: str | Path | None,
    gallery_dir: str | Path,
    project_root: str | Path,
) -> dict[str, Any]:
    gallery_paths_path = ensure_exists(Path(gallery_paths_path), "Gallery paths file")
    gallery_dir = Path(gallery_dir)
    project_root = Path(project_root).resolve()

    with open(gallery_paths_path, "rb") as handle:
        gallery_paths = coerce_gallery_paths(pickle.load(handle))

    gallery_embeddings = None
    embedding_dim = None
    embeddings_aligned = False
    if gallery_embs_path is not None and Path(gallery_embs_path).exists():
        gallery_embs_path = ensure_exists(Path(gallery_embs_path), "Gallery embeddings file")
        gallery_embeddings = np.load(gallery_embs_path)
        if gallery_embeddings.ndim != 2:
            raise ValueError("`gallery_embs.npy` must be a 2D array of shape [num_images, embedding_dim].")
        embedding_dim = int(gallery_embeddings.shape[1])
        embeddings_aligned = len(gallery_paths) == gallery_embeddings.shape[0]

    return {
        "gallery_paths": gallery_paths,
        "gallery_root": gallery_dir.resolve(),
        "metadata_root": gallery_paths_path.parent.resolve(),
        "project_root": project_root,
        "embedding_dim": embedding_dim,
        "gallery_size": len(gallery_paths),
        "precomputed_embeddings": gallery_embeddings,
        "embeddings_aligned": embeddings_aligned,
    }


def validate_index_against_gallery(index, gallery_size: int, embedding_dim: int) -> None:
    if index.ntotal != gallery_size:
        raise ValueError(f"FAISS index size ({index.ntotal}) does not match gallery size ({gallery_size}).")

    if index.d != embedding_dim:
        raise ValueError(f"FAISS index dimension ({index.d}) does not match embeddings dimension ({embedding_dim}).")


def resolve_gallery_path(
    raw_path: str,
    project_root: Path,
    gallery_root: Path,
    metadata_root: Path,
) -> Path:
    candidate = Path(raw_path)
    options: list[Path] = []

    if candidate.is_absolute():
        options.append(candidate)
    else:
        options.extend(
            [
                project_root / candidate,
                metadata_root / candidate,
            ]
        )

        if candidate.parts and candidate.parts[0] == gallery_root.name:
            stripped = Path(*candidate.parts[1:]) if len(candidate.parts) > 1 else Path()
            options.append(gallery_root / stripped)

        options.extend(
            [
                gallery_root / candidate,
                gallery_root / candidate.name,
                project_root / candidate.name,
            ]
        )

    for option in options:
        if option.exists():
            return option.resolve()

    raise FileNotFoundError(f"Gallery image could not be resolved for path entry: {raw_path}")


def search_faiss_index(index, query_embedding: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray, float]:
    # Ensure top_k is an integer (handle string values from deployment environments)
    top_k = int(top_k)
    
    # Validate top_k is positive and doesn't exceed gallery size
    if top_k <= 0:
        raise ValueError(f"top_k must be greater than zero, got {top_k}")
    
    if top_k > index.ntotal:
        raise ValueError(f"top_k ({top_k}) cannot exceed index size ({index.ntotal})")
    
    start = perf_counter()
    scores, indices = index.search(query_embedding, top_k)
    search_ms = (perf_counter() - start) * 1000.0
    return scores[0], indices[0], search_ms


def similarity_to_percentage(score: float) -> float:
    return max(0.0, min(1.0, float(score))) * 100.0


@st.cache_resource(show_spinner=False)
def build_faiss_index_from_embeddings(embeddings: np.ndarray):
    embeddings = np.asarray(embeddings, dtype="float32")
    embeddings = np.ascontiguousarray(embeddings.copy())
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index
