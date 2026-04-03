from __future__ import annotations

import torch

from transformer_os.model.config import ModelConfig
from transformer_os.model.decoder import DecoderModel
from transformer_os.runtime.checkpoint import load_checkpoint_bundle, save_checkpoint_bundle
from transformer_os.sim.actions import ACTION_NAMES


def test_runtime_golden_logits(tmp_path) -> None:
    torch.manual_seed(11)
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
    )

    sample = torch.tensor([[257, ord("b"), ord("o"), ord("o"), ord("t")]], dtype=torch.long)
    attention_mask = torch.ones_like(sample, dtype=torch.bool)

    with torch.inference_mode():
        expected = model(sample, attention_mask=attention_mask)

    loaded_model, _ = load_checkpoint_bundle(checkpoint_path, manifest_path=manifest_path)
    with torch.inference_mode():
        actual = loaded_model(sample, attention_mask=attention_mask)

    assert torch.allclose(expected.logits, actual.logits)
    assert torch.allclose(expected.values, actual.values)

    bundled_model, _ = load_checkpoint_bundle(bundle_path)
    with torch.inference_mode():
        bundled = bundled_model(sample, attention_mask=attention_mask)

    assert torch.allclose(expected.logits, bundled.logits)
    assert torch.allclose(expected.values, bundled.values)
