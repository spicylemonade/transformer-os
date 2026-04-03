from __future__ import annotations

from transformer_os.model.config import ModelConfig
from transformer_os.model.decoder import DecoderModel
from transformer_os.runtime.checkpoint import (
    bundle_artifact_files,
    load_checkpoint_bundle,
    load_manifest,
    save_checkpoint_bundle,
)
from transformer_os.sim.actions import ACTION_NAMES


def test_manifest_roundtrip(tmp_path) -> None:
    model = DecoderModel(ModelConfig())
    checkpoint_path = tmp_path / "os.safetensors"
    manifest_path = tmp_path / "manifest.json"

    save_checkpoint_bundle(
        model,
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        action_names=ACTION_NAMES,
        extra_metadata={"preset": "test"},
    )

    manifest = load_manifest(manifest_path)
    assert manifest["architecture"] == model.config.architecture
    assert manifest["action_names"] == list(ACTION_NAMES)
    assert manifest["parameter_count"] > 0

    loaded_model, loaded_manifest = load_checkpoint_bundle(
        checkpoint_path,
        manifest_path=manifest_path,
    )
    assert loaded_manifest["config"] == model.config.to_dict()
    assert set(loaded_model.state_dict()) == set(model.state_dict())


def test_single_file_bundle_roundtrip(tmp_path) -> None:
    model = DecoderModel(ModelConfig())
    checkpoint_path = tmp_path / "os.safetensors"
    manifest_path = tmp_path / "manifest.json"
    bundle_path = tmp_path / "os.tos"

    save_checkpoint_bundle(
        model,
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        bundle_path=bundle_path,
        action_names=ACTION_NAMES,
        extra_metadata={"preset": "bundle-test"},
    )

    manifest = load_manifest(bundle_path)
    assert manifest["architecture"] == model.config.architecture
    assert manifest["metadata"]["preset"] == "bundle-test"

    loaded_model, loaded_manifest = load_checkpoint_bundle(bundle_path)
    assert loaded_manifest["config"] == model.config.to_dict()
    assert set(loaded_model.state_dict()) == set(model.state_dict())


def test_bundle_artifact_files_packages_existing_pair(tmp_path) -> None:
    model = DecoderModel(ModelConfig())
    checkpoint_path = tmp_path / "os.safetensors"
    manifest_path = tmp_path / "manifest.json"
    bundle_path = tmp_path / "packed-os.tos"

    save_checkpoint_bundle(
        model,
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        action_names=ACTION_NAMES,
    )

    bundle_artifact_files(
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        bundle_path=bundle_path,
    )

    loaded_model, loaded_manifest = load_checkpoint_bundle(bundle_path)
    assert loaded_manifest["action_names"] == list(ACTION_NAMES)
    assert set(loaded_model.state_dict()) == set(model.state_dict())
