from __future__ import annotations

import json

from transformer_os.sim.state import load_scenario_config
from transformer_os.web.app import create_app


def _make_client():
    scenario = load_scenario_config("configs/scenarios/boot_easy.yaml")
    app = create_app(
        checkpoint_path="artifacts/os.safetensors",
        manifest_path="artifacts/manifest.json",
        scenario=scenario,
        device="cpu",
    )
    app.config["TESTING"] = True
    return app.test_client()


def test_index_returns_html() -> None:
    client = _make_client()
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Transformer OS" in resp.data


def test_boot_banner_returns_json() -> None:
    client = _make_client()
    resp = client.get("/api/boot-banner")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "banner" in data
    assert "Transformer OS runtime" in data["banner"]
    assert "prompt" in data


def test_state_returns_json() -> None:
    client = _make_client()
    resp = client.get("/api/state")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "phase" in data
    assert "tick" in data
    assert "devices" in data


def test_command_returns_output() -> None:
    client = _make_client()
    resp = client.post(
        "/api/command",
        data=json.dumps({"command": "status"}),
        content_type="application/json",
    )
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "output" in data
    assert "phase=" in data["output"]


def test_command_mem_after_boot() -> None:
    client = _make_client()
    client.post(
        "/api/command",
        data=json.dumps({"command": "auto 48 boot"}),
        content_type="application/json",
    )
    state_resp = client.get("/api/state")
    state_data = json.loads(state_resp.data)
    if not state_data.get("shell_online"):
        return
    resp = client.post(
        "/api/command",
        data=json.dumps({"command": "mem"}),
        content_type="application/json",
    )
    data = json.loads(resp.data)
    assert "mem used=" in data["output"]


def test_auto_after_completed_boot_returns_json_message() -> None:
    client = _make_client()
    client.post(
        "/api/command",
        data=json.dumps({"command": "auto 48 boot"}),
        content_type="application/json",
    )
    resp = client.post(
        "/api/command",
        data=json.dumps({"command": "auto 5 stabilize"}),
        content_type="application/json",
    )
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "reset" in data["output"]
