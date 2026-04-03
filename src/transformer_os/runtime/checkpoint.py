from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from typing import Any
import zipfile

import torch
from safetensors.torch import load as load_tensor_bytes
from safetensors.torch import load_file, save as save_tensor_bytes, save_file

from transformer_os.model.config import ModelConfig
from transformer_os.model.decoder import DecoderModel


MANIFEST_VERSION = "1.0"
BUNDLE_MANIFEST_NAME = "manifest.json"
BUNDLE_CHECKPOINT_NAME = "os.safetensors"


def default_manifest_path(checkpoint_path: str | Path) -> Path:
    return Path(checkpoint_path).with_name("manifest.json")


def tensor_manifest_entries(state_dict: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for name, tensor in state_dict.items():
        entries.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).replace("torch.", ""),
            }
        )
    return entries


def build_manifest(
    config: ModelConfig,
    state_dict: dict[str, torch.Tensor],
    action_names: list[str] | tuple[str, ...],
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "format_version": MANIFEST_VERSION,
        "architecture": config.architecture,
        "tokenizer": config.tokenizer_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "action_names": list(action_names),
        "parameter_count": int(sum(tensor.numel() for tensor in state_dict.values())),
        "parameters": tensor_manifest_entries(state_dict),
    }
    if extra_metadata:
        manifest["metadata"] = extra_metadata
    return manifest


def _frozen_state_dict(model: DecoderModel) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in model.state_dict().items()
    }


def _write_bundle_archive(
    bundle_path: str | Path,
    manifest: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
) -> Path:
    bundle_target = Path(bundle_path)
    bundle_target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_target, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(BUNDLE_MANIFEST_NAME, json.dumps(manifest, indent=2))
        archive.writestr(BUNDLE_CHECKPOINT_NAME, save_tensor_bytes(state_dict))
    return bundle_target


def save_checkpoint_bundle(
    model: DecoderModel,
    checkpoint_path: str | Path,
    action_names: list[str] | tuple[str, ...],
    manifest_path: str | Path | None = None,
    bundle_path: str | Path | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    checkpoint_target = Path(checkpoint_path)
    manifest_target = default_manifest_path(checkpoint_target) if manifest_path is None else Path(manifest_path)
    checkpoint_target.parent.mkdir(parents=True, exist_ok=True)
    manifest_target.parent.mkdir(parents=True, exist_ok=True)

    state_dict = _frozen_state_dict(model)
    save_file(state_dict, str(checkpoint_target))
    manifest = build_manifest(model.config, state_dict, action_names, extra_metadata=extra_metadata)
    manifest_target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if bundle_path is not None:
        _write_bundle_archive(bundle_path, manifest, state_dict)
    return checkpoint_target, manifest_target


def bundle_artifact_files(
    checkpoint_path: str | Path,
    bundle_path: str | Path,
    manifest_path: str | Path | None = None,
) -> Path:
    checkpoint_source = Path(checkpoint_path)
    manifest_source = default_manifest_path(checkpoint_source) if manifest_path is None else Path(manifest_path)
    manifest = load_manifest(manifest_source)
    state_dict = load_file(str(checkpoint_source), device="cpu")
    validate_state_dict_against_manifest(state_dict, manifest)
    return _write_bundle_archive(bundle_path, manifest, state_dict)


def _load_bundle_archive_bytes(data: bytes, source_name: str) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    try:
        with zipfile.ZipFile(BytesIO(data), mode="r") as archive:
            manifest_payload = archive.read(BUNDLE_MANIFEST_NAME)
            checkpoint_payload = archive.read(BUNDLE_CHECKPOINT_NAME)
    except KeyError as exc:
        raise ValueError(
            f"Artifact bundle {source_name} must contain {BUNDLE_MANIFEST_NAME} and {BUNDLE_CHECKPOINT_NAME}"
        ) from exc
    manifest = json.loads(manifest_payload.decode("utf-8"))
    state_dict = load_tensor_bytes(checkpoint_payload)
    return manifest, state_dict


def _load_bundle_archive(path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    archive_path = Path(path)
    return _load_bundle_archive_bytes(archive_path.read_bytes(), str(archive_path))


def _load_bundle_manifest_bytes(data: bytes, source_name: str) -> dict[str, Any]:
    try:
        with zipfile.ZipFile(BytesIO(data), mode="r") as archive:
            manifest_payload = archive.read(BUNDLE_MANIFEST_NAME)
    except KeyError as exc:
        raise ValueError(f"Artifact bundle {source_name} must contain {BUNDLE_MANIFEST_NAME}") from exc
    return json.loads(manifest_payload.decode("utf-8"))


def _load_bundle_manifest(path: str | Path) -> dict[str, Any]:
    archive_path = Path(path)
    return _load_bundle_manifest_bytes(archive_path.read_bytes(), str(archive_path))


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    if manifest_path.suffix.lower() == ".iso":
        from transformer_os.runtime.iso import read_bundle_bytes_from_iso

        return _load_bundle_manifest_bytes(
            read_bundle_bytes_from_iso(manifest_path),
            f"ISO {manifest_path}",
        )
    if manifest_path.is_file() and zipfile.is_zipfile(manifest_path):
        return _load_bundle_manifest(manifest_path)
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def validate_state_dict_against_manifest(
    state_dict: dict[str, torch.Tensor],
    manifest: dict[str, Any],
) -> None:
    expected = {entry["name"]: entry for entry in manifest["parameters"]}
    actual_keys = set(state_dict.keys())
    expected_keys = set(expected.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(f"Checkpoint tensors do not match manifest. Missing={missing}, extra={extra}")

    for name, tensor in state_dict.items():
        entry = expected[name]
        if list(tensor.shape) != entry["shape"]:
            raise ValueError(
                f"Tensor {name} shape mismatch: expected {entry['shape']}, got {list(tensor.shape)}"
            )
        actual_dtype = str(tensor.dtype).replace("torch.", "")
        if actual_dtype != entry["dtype"]:
            raise ValueError(f"Tensor {name} dtype mismatch: expected {entry['dtype']}, got {actual_dtype}")


def load_checkpoint_bundle(
    checkpoint_path: str | Path,
    manifest_path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[DecoderModel, dict[str, Any]]:
    checkpoint_source = Path(checkpoint_path)
    if checkpoint_source.suffix.lower() == ".iso":
        if manifest_path is not None:
            raise ValueError("ISO artifacts embed their manifest. Do not pass a separate manifest path.")
        from transformer_os.runtime.iso import read_bundle_bytes_from_iso

        manifest, state_dict = _load_bundle_archive_bytes(
            read_bundle_bytes_from_iso(checkpoint_source),
            f"ISO {checkpoint_source}",
        )
    elif manifest_path is None and checkpoint_source.is_file() and zipfile.is_zipfile(checkpoint_source):
        manifest, state_dict = _load_bundle_archive(checkpoint_source)
    else:
        manifest_source = default_manifest_path(checkpoint_source) if manifest_path is None else Path(manifest_path)
        manifest = load_manifest(manifest_source)
        state_dict = load_file(str(checkpoint_source), device=str(device))
    validate_state_dict_against_manifest(state_dict, manifest)
    config = ModelConfig.from_dict(manifest["config"])

    model = DecoderModel(config)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, manifest
