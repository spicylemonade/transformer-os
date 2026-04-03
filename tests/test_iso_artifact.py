from __future__ import annotations

import pytest
import torch

pytest.importorskip("pycdlib")

from transformer_os.model.config import ModelConfig
from transformer_os.model.decoder import DecoderModel
from transformer_os.runtime.checkpoint import load_checkpoint_bundle, load_manifest, save_checkpoint_bundle
from transformer_os.runtime.iso import (
    create_iso_artifact,
    extract_bundle_from_iso,
    read_launcher_script_from_iso,
)
from transformer_os.sim.actions import ACTION_NAMES


def test_iso_artifact_roundtrip(tmp_path) -> None:
    model = DecoderModel(ModelConfig())
    checkpoint_path = tmp_path / "os.safetensors"
    manifest_path = tmp_path / "manifest.json"
    bundle_path = tmp_path / "os.tos"
    iso_path = tmp_path / "os.iso"

    save_checkpoint_bundle(
        model,
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        bundle_path=bundle_path,
        action_names=ACTION_NAMES,
        extra_metadata={"preset": "iso-test"},
    )

    create_iso_artifact(bundle_path, iso_path)

    manifest = load_manifest(iso_path)
    assert manifest["action_names"] == list(ACTION_NAMES)
    assert manifest["metadata"]["preset"] == "iso-test"

    loaded_model, loaded_manifest = load_checkpoint_bundle(iso_path)
    assert loaded_manifest["config"] == model.config.to_dict()
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded_model.state_dict()[name], tensor)


def test_iso_contains_launcher_and_extractable_bundle(tmp_path) -> None:
    model = DecoderModel(ModelConfig())
    checkpoint_path = tmp_path / "os.safetensors"
    manifest_path = tmp_path / "manifest.json"
    bundle_path = tmp_path / "os.tos"
    iso_path = tmp_path / "os.iso"
    extracted_bundle = tmp_path / "extracted" / "os.tos"

    save_checkpoint_bundle(
        model,
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        bundle_path=bundle_path,
        action_names=ACTION_NAMES,
    )

    create_iso_artifact(bundle_path, iso_path)

    launcher_script = read_launcher_script_from_iso(iso_path)
    assert "python -m transformer_os boot" in launcher_script
    assert "python -m transformer_os ui" in launcher_script

    extract_bundle_from_iso(iso_path, extracted_bundle)
    loaded_model, loaded_manifest = load_checkpoint_bundle(extracted_bundle)
    assert loaded_manifest["action_names"] == list(ACTION_NAMES)
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded_model.state_dict()[name], tensor)
