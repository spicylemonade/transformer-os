from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest

from transformer_os.vm.appliance import (
    DEFAULT_GUEST_ARTIFACT_PATH,
    DEFAULT_GUEST_MODEL_PATH,
    DEFAULT_GUEST_SCENARIO_PATH,
    DEFAULT_VM_ROOTFS_IMAGE_NAME,
    VmRunConfig,
    build_qemu_command,
    build_vm_iso,
    render_bootstrap_init_script,
    render_guest_init_script,
    resolve_local_assistant_model,
)


def test_render_guest_init_script_uses_bundled_runtime_paths() -> None:
    script = render_guest_init_script()
    assert DEFAULT_GUEST_ARTIFACT_PATH in script
    assert DEFAULT_GUEST_MODEL_PATH in script
    assert DEFAULT_GUEST_SCENARIO_PATH in script
    assert "TRANSFORMERS_OFFLINE=1" in script
    assert "python3 -m transformer_os launch" in script


def test_render_bootstrap_init_script_mounts_squashfs_root() -> None:
    script = render_bootstrap_init_script(
        ["/lib/modules/6.17.9-test/libahci.ko", "/lib/modules/6.17.9-test/isofs.ko"]
    )

    assert DEFAULT_VM_ROOTFS_IMAGE_NAME in script
    assert "mount -t iso9660 -o ro" in script
    assert "mount -t squashfs -o loop,ro" in script
    assert "switch_root /newroot /init" in script


def test_resolve_local_assistant_model_accepts_local_snapshot(tmp_path) -> None:
    snapshot = tmp_path / "qwen"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"stub")

    resolved = resolve_local_assistant_model(str(snapshot), profile_name=None)

    assert resolved == snapshot


def test_build_qemu_command_uses_serial_console_and_uefi() -> None:
    command = build_qemu_command(
        VmRunConfig(iso_path=Path("/tmp/os-vm.iso"), memory_mb=4096, cpus=3),
        ovmf_code_path=Path("/tmp/OVMF_CODE.fd"),
        ovmf_vars_copy=Path("/tmp/OVMF_VARS.fd"),
        boot_drive_path=Path("/tmp/efiimg.img"),
    )

    assert command[:2] == ["qemu-system-x86_64", "-machine"]
    assert "-serial" in command
    assert "stdio" in command
    assert "-cdrom" in command
    assert "/tmp/os-vm.iso" in command
    assert any("efiimg.img" in arg for arg in command)
    assert any("OVMF_CODE.fd" in arg for arg in command)
    assert any("OVMF_VARS.fd" in arg for arg in command)


@pytest.mark.skipif(
    os.environ.get("TRANSFORMER_OS_RUN_VM_SMOKE") != "1",
    reason="set TRANSFORMER_OS_RUN_VM_SMOKE=1 to run the heavy VM smoke test",
)
def test_vm_smoke_boot_qemu(tmp_path) -> None:
    required_files = (
        Path("artifacts/os.tos"),
        Path("configs/scenarios/boot_easy.yaml"),
    )
    missing = [path for path in required_files if not path.exists()]
    if missing:
        pytest.skip(f"missing required artifact(s): {missing}")
    if shutil.which("qemu-system-x86_64") is None:
        pytest.skip("qemu-system-x86_64 not available")

    try:
        assistant_snapshot = resolve_local_assistant_model(profile_name="qwen-0.5b", local_only=True)
    except Exception as exc:  # pragma: no cover - smoke-only path
        pytest.skip(str(exc))

    iso_path = tmp_path / "os-vm.iso"
    build_vm_iso(
        artifact_path="artifacts/os.tos",
        output_path=iso_path,
        assistant_model=str(assistant_snapshot),
        assistant_profile=None,
        scenario_path="configs/scenarios/boot_easy.yaml",
    )

    completed = subprocess.run(
        [
            "python3",
            "-m",
            "transformer_os",
            "vmrun",
            str(iso_path),
            "--timeout-seconds",
            "90",
        ],
        timeout=120,
        text=True,
        capture_output=True,
        check=False,
    )

    combined_output = completed.stdout + completed.stderr
    assert "Transformer OS runtime" in combined_output or "[guest] Transformer OS VM appliance booted." in combined_output
