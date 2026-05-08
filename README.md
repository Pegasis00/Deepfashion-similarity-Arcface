---
title: DeepFashion Similarity ArcFace
emoji: shirt
colorFrom: blue
colorTo: pink
sdk: streamlit
sdk_version: 1.45.0
app_file: app.py
pinned: false
---

# DeepFashion Similarity ArcFace

A production-style Streamlit app for DeepFashion image retrieval using a ResNet50 ArcFace encoder, precomputed 256-dimensional embeddings, and FAISS cosine-similarity search.

## Overview

This project is inference-only.

The deployed pipeline is:

1. Upload a fashion image
2. Preprocess it with ImageNet normalization
3. Extract a 256-dimensional ArcFace embedding
4. Search a precomputed FAISS `IndexFlatIP`
5. Display the top similar fashion items from the deployment gallery subset

The app does **not** retrain the model, regenerate gallery embeddings, or rebuild the gallery subset at runtime.

## Final Deployment Artifacts

These files are expected in the project root:

- `faiss.index`
- `gallery_embs.npy`
- `gallery_paths.pkl`
- `deploy_gallery/`

The model checkpoint is handled differently:

- local development: load `best_arcface_model.pt` if present
- deployment: if the local file is missing, download it automatically from Hugging Face Hub

## Project Structure

```text
.
|-- app.py
|-- faiss.index
|-- gallery_embs.npy
|-- gallery_paths.pkl
|-- requirements.txt
|-- README.md
|-- deploy_gallery/
`-- utils/
    |-- faiss_utils.py
    |-- inference.py
    |-- model.py
    `-- transforms.py
```

## Model Architecture

- backbone: `torchvision.models.resnet50(weights=None)`
- classifier removed
- embedding head: `Linear(2048 -> 256)`
- inference output: embeddings only
- query embedding normalization: `F.normalize(..., p=2, dim=1)`

## Retrieval Stack

- similarity metric: cosine similarity
- FAISS index type: `IndexFlatIP`
- gallery embeddings: precomputed and L2-normalized
- deployment gallery subset: `2992` images

Because both query and gallery embeddings are normalized, FAISS inner product acts as cosine similarity.

## Local Run

1. Create a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Add the finalized retrieval artifacts to the project root:

- `faiss.index`
- `gallery_embs.npy`
- `gallery_paths.pkl`
- `deploy_gallery/`

4. For the model checkpoint, choose one:

- keep `best_arcface_model.pt` in the project root, or
- set Hugging Face environment variables so the app downloads it automatically

5. Start the app.

```bash
streamlit run app.py
```

## Hugging Face Checkpoint Download

If `best_arcface_model.pt` is not present locally, the app looks for:

- `HF_MODEL_REPO_ID`
- `HF_MODEL_FILENAME` optional, defaults to `best_arcface_model.pt`
- `HF_MODEL_REVISION` optional

Example:

```bash
HF_MODEL_REPO_ID=your-username/your-model-repo
HF_MODEL_FILENAME=best_arcface_model.pt
```

This lets you keep the large model file out of GitHub while still making deployment automatic.

## Hugging Face Spaces Deployment

Use a **Streamlit** Space.

Space URL:

- `https://huggingface.co/spaces/Pegasus2708/deepfashion_similarity`

### Required repo contents

Push these to GitHub or your Space repo:

- `app.py`
- `requirements.txt`
- `README.md`
- `utils/`
- `deploy_gallery/`
- `faiss.index`
- `gallery_embs.npy`
- `gallery_paths.pkl`

Do **not** commit:

- `best_arcface_model.pt`
- `__pycache__/`
- `.streamlit/`
- temporary duplicate artifacts like `(1)` or `(2)`

### Space settings

Set these environment variables in the Space if the model is hosted on Hugging Face Hub:

- `HF_MODEL_REPO_ID`
- `HF_MODEL_FILENAME` optional
- `HF_MODEL_REVISION` optional

After that, the Space can start without the checkpoint being stored in the code repo.

## GitHub Notes

`best_arcface_model.pt` is intentionally ignored because it exceeds GitHub's 100 MB file limit.

The repo is meant to contain:

- the app code
- the precomputed FAISS index
- the aligned gallery embeddings
- the path metadata
- the deployable gallery subset

## Runtime Behavior

Startup flow:

1. Resolve the model checkpoint locally or from Hugging Face Hub
2. Load `faiss.index`
3. Load `gallery_embs.npy`
4. Verify `gallery_embs.npy` and `gallery_paths.pkl` align
5. Verify the FAISS index matches the same embedding dimension and item count
6. Serve inference-only retrieval

If `faiss.index` is missing but `gallery_embs.npy` is aligned, the app can build an in-memory FAISS index from the uploaded embeddings only. It does not recompute gallery embeddings from images.

## UI Features

- dark modern layout
- upload preview
- Top-K slider
- similarity score toggle
- latency reporting
- responsive image grid
- artifact and source status
- graceful error handling

## Screenshots

Add screenshots after deployment:

- `docs/home.png`
- `docs/results.png`

## License / Usage

Use this project as a portfolio-ready DeepFashion retrieval demo or as a starting point for fashion search systems built on embedding retrieval.
