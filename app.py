from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

import streamlit as st
from PIL import Image

from utils.faiss_utils import similarity_to_percentage
from utils.inference import SearchResult, load_retrieval_assets, run_retrieval


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "best_arcface_model.pt"
DEFAULT_INDEX_PATH = PROJECT_ROOT / "faiss.index"
DEFAULT_GALLERY_EMBS_PATH = PROJECT_ROOT / "gallery_embs.npy"
DEFAULT_GALLERY_PATHS_PATH = PROJECT_ROOT / "gallery_paths.pkl"
DEFAULT_GALLERY_DIR = PROJECT_ROOT / "deploy_gallery"


def resolve_artifact(default_path: Path, pattern: str) -> Path:
    """
    Prefer the canonical filename, but fall back to the newest matching artifact.
    This keeps the app robust when browsers save uploads as `file (1).ext`.
    """
    if default_path.exists():
        return default_path

    matches = sorted(PROJECT_ROOT.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
    if matches:
        return matches[0]
    return default_path


def build_asset_config() -> dict[str, Path]:
    """Allow deployment environments to override artifact locations."""
    return {
        "project_root": PROJECT_ROOT,
        "model": Path(os.getenv("MODEL_PATH", resolve_artifact(DEFAULT_MODEL_PATH, "best_arcface_model*.pt"))),
        "index": Path(os.getenv("FAISS_INDEX_PATH", resolve_artifact(DEFAULT_INDEX_PATH, "faiss*.index"))),
        "gallery_embs": Path(os.getenv("GALLERY_EMBS_PATH", resolve_artifact(DEFAULT_GALLERY_EMBS_PATH, "gallery_embs*.npy"))),
        "gallery_paths": Path(os.getenv("GALLERY_PATHS_PATH", resolve_artifact(DEFAULT_GALLERY_PATHS_PATH, "gallery_paths*.pkl"))),
        "gallery_dir": Path(os.getenv("GALLERY_DIR", DEFAULT_GALLERY_DIR)),
    }


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background:
                    radial-gradient(circle at top, rgba(30, 41, 59, 0.65), transparent 40%),
                    linear-gradient(180deg, #09090b 0%, #111827 45%, #020617 100%);
                color: #e5e7eb;
            }
            [data-testid="stHeader"] {
                background: rgba(0, 0, 0, 0);
            }
            [data-testid="stSidebar"] {
                background: rgba(3, 7, 18, 0.88);
                border-right: 1px solid rgba(148, 163, 184, 0.16);
            }
            .block-container {
                max-width: 1180px;
                padding-top: 2rem;
                padding-bottom: 3rem;
            }
            .hero-card,
            .panel-card,
            .metric-card {
                background: rgba(15, 23, 42, 0.78);
                border: 1px solid rgba(148, 163, 184, 0.14);
                border-radius: 20px;
                box-shadow: 0 18px 45px rgba(2, 6, 23, 0.28);
                backdrop-filter: blur(14px);
            }
            .hero-card {
                padding: 2rem 2.2rem;
                text-align: center;
                margin-bottom: 1.5rem;
            }
            .hero-title {
                font-size: 2.4rem;
                font-weight: 800;
                letter-spacing: -0.03em;
                margin-bottom: 0.5rem;
                color: #f8fafc;
            }
            .hero-subtitle {
                color: #cbd5e1;
                font-size: 1.02rem;
                line-height: 1.65;
                max-width: 760px;
                margin: 0 auto;
            }
            .metric-card {
                padding: 1rem 1.1rem;
                margin-bottom: 1rem;
            }
            .metric-label {
                color: #94a3b8;
                font-size: 0.86rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                margin-bottom: 0.35rem;
            }
            .metric-value {
                color: #f8fafc;
                font-size: 1.5rem;
                font-weight: 700;
            }
            .result-caption {
                text-align: center;
                margin-top: 0.55rem;
                color: #dbeafe;
                font-size: 0.94rem;
                font-weight: 600;
            }
            .result-meta {
                text-align: center;
                color: #94a3b8;
                font-size: 0.82rem;
                margin-top: 0.25rem;
                margin-bottom: 1rem;
            }
            .section-title {
                color: #f8fafc;
                font-size: 1.2rem;
                font-weight: 700;
                margin: 0.8rem 0 0.9rem 0;
            }
            .uploadedFile {
                border: 1px dashed rgba(148, 163, 184, 0.3);
                border-radius: 14px;
                padding: 0.6rem;
                background: rgba(15, 23, 42, 0.4);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_responsive_image(image: Image.Image, max_width: int) -> None:
    """Render images with a numeric width to avoid Streamlit width-mode regressions."""
    display_width = max(1, min(max_width, image.width))
    st.image(image, width=display_width)


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">DeepFashion Image Retrieval Studio</div>
            <div class="hero-subtitle">
                Production-style visual search powered by a ResNet50 ArcFace encoder and FAISS cosine similarity.
                Upload a fashion image to retrieve the most visually similar gallery items in milliseconds.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[int, bool]:
    st.sidebar.title("Settings")
    top_k = st.sidebar.slider("Top-K Results", min_value=1, max_value=20, value=8, step=1)
    show_scores = st.sidebar.toggle("Show similarity scores", value=True)

    st.sidebar.markdown("---")
    st.sidebar.subheader("About")
    st.sidebar.markdown(
        """
        **ArcFace**
        learns discriminative embeddings by enforcing angular margin separation, which makes visually similar items land closer in feature space.

        **FAISS**
        is a high-performance similarity search library that lets us query large embedding galleries efficiently using inner-product search for cosine similarity.

        **Cosine Similarity**
        works because both gallery and query embeddings are L2-normalized, so FAISS inner product behaves like cosine similarity scoring.

        **Embedding Retrieval**
        compares compact semantic vectors instead of raw pixels, which makes retrieval much more robust to pose, lighting, and background changes.

        **Retrieval Pipeline**
        1. Upload and preprocess the image with ImageNet normalization.
        2. Encode it with a ResNet50 backbone plus 256-dimensional ArcFace embedding head.
        3. L2-normalize the embedding.
        4. Search the FAISS `IndexFlatIP` index for nearest neighbors.
        5. Visualize the top matches with similarity and latency metrics.
        """
    )
    return top_k, show_scores


def render_query_panel(query_image: Image.Image, inference_ms: float, search_ms: float, total_ms: float) -> None:
    left, right = st.columns([1.2, 1.0], gap="large")

    with left:
        st.markdown('<div class="section-title">Query Image</div>', unsafe_allow_html=True)
        render_responsive_image(query_image, max_width=520)

    with right:
        st.markdown('<div class="section-title">Latency</div>', unsafe_allow_html=True)
        render_metric_card("Inference Time", f"{inference_ms:.2f} ms")
        render_metric_card("Search Time", f"{search_ms:.2f} ms")
        render_metric_card("End-to-End", f"{total_ms:.2f} ms")


def render_results(results: list[SearchResult], show_scores: bool) -> None:
    st.markdown('<div class="section-title">Retrieved Neighbors</div>', unsafe_allow_html=True)

    if not results:
        st.warning("No gallery matches were returned by the FAISS index.")
        return

    num_columns = min(4, len(results))
    columns = st.columns(num_columns, gap="medium")

    for idx, result in enumerate(results):
        with columns[idx % num_columns]:
            render_responsive_image(result.image, max_width=260)

            score_pct = similarity_to_percentage(result.score)
            caption = f"{score_pct:.2f}% match" if show_scores else result.path.name
            st.markdown(f'<div class="result-caption">{caption}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="result-meta">Rank #{idx + 1} | {result.path.name}</div>',
                unsafe_allow_html=True,
            )


def render_system_status(index_size: int, embedding_dim: int, gallery_root: Path) -> None:
    st.caption(
        f"Index ready with **{index_size:,}** items, embedding dimension **{embedding_dim}**, "
        f"gallery root: `{gallery_root}`"
    )


def main() -> None:
    st.set_page_config(
        page_title="DeepFashion Image Retrieval",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    render_header()
    top_k, show_scores = render_sidebar()
    asset_config = build_asset_config()

    try:
        with st.spinner("Loading ArcFace encoder and FAISS index..."):
            assets = load_retrieval_assets(
                project_root=asset_config["project_root"],
                model_path=asset_config["model"],
                index_path=asset_config["index"],
                gallery_embs_path=asset_config["gallery_embs"],
                gallery_paths_path=asset_config["gallery_paths"],
                gallery_dir=asset_config["gallery_dir"],
            )
    except Exception as exc:
        st.error(f"Failed to initialize retrieval assets: {exc}")
        st.info(
            "Place `faiss.index`, `gallery_embs.npy`, and `gallery_paths.pkl` in the project root. "
            "For the model checkpoint, either keep `best_arcface_model.pt` locally or set "
            "`HF_MODEL_REPO_ID` so the app can download it automatically from Hugging Face Hub."
        )
        return

    render_system_status(
        index_size=assets["index"].ntotal,
        embedding_dim=assets["embedding_dim"],
        gallery_root=assets["gallery_root"],
    )
    st.caption(
        f"Artifacts: model=`{assets['resolved_model_path'].name}` | index=`{asset_config['index'].name}` | "
        f"gallery_embs=`{asset_config['gallery_embs'].name}` | gallery_paths=`{asset_config['gallery_paths'].name}`"
    )
    st.caption(f"Model source: **{assets['model_source']}**")
    st.caption(f"Search source: **{assets['index_source']}**")
    if assets["recovery_note"]:
        st.warning(assets["recovery_note"])

    uploader_col, hint_col = st.columns([1.4, 1.0], gap="large")
    with uploader_col:
        uploaded_file = st.file_uploader(
            "Upload a query image",
            type=["jpg", "jpeg", "png", "webp"],
            help="Supported formats: JPG, JPEG, PNG, WEBP",
        )
    with hint_col:
        st.markdown(
            """
            <div class="panel-card" style="padding: 1rem 1.15rem;">
                <div class="section-title" style="margin-top: 0;">How it works</div>
                <div style="color:#cbd5e1; line-height:1.7;">
                    The uploaded image is resized, normalized with ImageNet statistics, encoded into a
                    256-dimensional embedding, and matched against the FAISS gallery using cosine similarity.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if uploaded_file is None:
        st.info("Upload a fashion image to start retrieving visually similar gallery items.")
        return

    try:
        query_image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:
        st.error(f"Unable to read the uploaded image: {exc}")
        return

    try:
        overall_start = perf_counter()
        with st.spinner("Running ArcFace inference and FAISS search..."):
            results, timings = run_retrieval(
                query_image=query_image,
                top_k=top_k,
                model=assets["model"],
                index=assets["index"],
                gallery_paths=assets["gallery_paths"],
                gallery_root=assets["gallery_root"],
                project_root=assets["project_root"],
                transform=assets["transform"],
                device=assets["device"],
                metadata_root=assets["metadata_root"],
            )
        total_ms = (perf_counter() - overall_start) * 1000.0
    except Exception as exc:
        st.error(f"Retrieval failed: {exc}")
        return

    render_query_panel(
        query_image=query_image,
        inference_ms=timings["inference_ms"],
        search_ms=timings["search_ms"],
        total_ms=total_ms,
    )
    render_results(results=results, show_scores=show_scores)


if __name__ == "__main__":
    main()
