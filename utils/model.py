from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
import streamlit as st
import torch
from torch import nn
from torchvision.models import resnet50


class ArcFaceModel(nn.Module):
    """
    ResNet50 backbone with a 256-dimensional embedding projection.

    The model returns embeddings only during inference, which matches the
    retrieval use case and the user's saved ArcFace encoder artifacts.
    """

    def __init__(self, embedding_dim: int = 256) -> None:
        super().__init__()
        # The saved checkpoint uses integer-indexed Sequential keys like `backbone.0.weight`,
        # so we recreate the feature extractor in that exact structure.
        backbone = resnet50(weights=None)
        in_features = backbone.fc.in_features

        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.embedding = nn.Linear(in_features, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        features = torch.flatten(features, 1)
        embeddings = self.embedding(features)
        return embeddings


def _extract_state_dict(checkpoint: Any) -> dict[str, Any]:
    if isinstance(checkpoint, nn.Module):
        return checkpoint.state_dict()

    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model", "encoder_state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
            if isinstance(value, nn.Module):
                return value.state_dict()
        return checkpoint

    raise TypeError("Unsupported checkpoint format. Expected a state dict or checkpoint dictionary.")


def _clean_state_dict_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in ("module.", "model.", "encoder."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        cleaned[new_key] = value
    return cleaned


def resolve_model_checkpoint(model_path: str | Path) -> tuple[Path, str]:
    """
    Use the local checkpoint when present. Otherwise download it from
    Hugging Face Hub using environment variables configured in deployment.
    """
    model_path = Path(model_path)
    if model_path.exists():
        return model_path.resolve(), "local file"

    repo_id = os.getenv("HF_MODEL_REPO_ID")
    filename = os.getenv("HF_MODEL_FILENAME", model_path.name)
    revision = os.getenv("HF_MODEL_REVISION")

    if not repo_id:
        raise FileNotFoundError(
            f"Model checkpoint not found locally at `{model_path}` and `HF_MODEL_REPO_ID` is not set."
        )

    downloaded_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
    )
    return Path(downloaded_path).resolve(), f"Hugging Face Hub ({repo_id})"


@st.cache_resource(show_spinner=False)
def load_arcface_model(model_path: str | Path, embedding_dim: int = 256) -> ArcFaceModel:
    resolved_model_path, _ = resolve_model_checkpoint(model_path)

    device = get_device()
    model = ArcFaceModel(embedding_dim=embedding_dim)

    checkpoint = torch.load(resolved_model_path, map_location=device)
    state_dict = _clean_state_dict_keys(_extract_state_dict(checkpoint))

    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        raise RuntimeError(f"Missing checkpoint keys for ArcFace model: {incompatible.missing_keys}")

    unexpected = [
        key
        for key in incompatible.unexpected_keys
        if "classifier" not in key.lower() and "arcface" not in key.lower()
    ]

    # ArcFace training checkpoints may include classification heads that are not needed for retrieval.
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys for ArcFace model: {unexpected}")

    model.to(device)
    model.eval()
    return model


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
