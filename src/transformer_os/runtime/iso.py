from __future__ import annotations

from io import BytesIO
from pathlib import Path


ISO_BUNDLE_RR_PATH = "/os.tos"
ISO_BUNDLE_ISO_PATH = "/OS.TOS;1"
ISO_BUNDLE_JOLIET_PATH = "/os.tos"
ISO_README_RR_PATH = "/README.txt"
ISO_README_ISO_PATH = "/README.TXT;1"
ISO_README_JOLIET_PATH = "/README.txt"
ISO_LAUNCHER_RR_PATH = "/launch.sh"
ISO_LAUNCHER_ISO_PATH = "/LAUNCH.SH;1"
ISO_LAUNCHER_JOLIET_PATH = "/launch.sh"
DEFAULT_ISO_VOLUME_ID = "TRANSFORMEROS"


def _require_pycdlib():
    try:
        import pycdlib
    except ImportError as exc:
        raise RuntimeError(
            "ISO support requires optional dependency `pycdlib`. "
            "Install with: python -m pip install -e \".[iso]\""
        ) from exc
    return pycdlib


def _normalize_volume_id(volume_id: str) -> str:
    cleaned = "".join(char if char.isalnum() else "_" for char in volume_id.upper())
    cleaned = cleaned.strip("_")
    return (cleaned or DEFAULT_ISO_VOLUME_ID)[:32]


def _readme_text() -> bytes:
    return (
        "Transformer OS ISO wrapper\n"
        "\n"
        "This ISO contains the single-file OS bundle `os.tos`.\n"
        "\n"
        "Run it with the project runtime:\n"
        "  python -m transformer_os launch <path-to-iso>\n"
        "  python -m transformer_os launch <path-to-iso> --mode ui\n"
        "\n"
        "You can also mount/extract the image and run:\n"
        "  sh launch.sh boot\n"
        "  sh launch.sh ui\n"
        "\n"
        "This is a distribution wrapper for the neural OS artifact.\n"
        "It is not a BIOS/UEFI boot image.\n"
    ).encode("utf-8")


def _launcher_script_text() -> bytes:
    return (
        "#!/usr/bin/env sh\n"
        "set -eu\n"
        "MODE=\"${1:-boot}\"\n"
        "if [ \"$#\" -gt 0 ]; then\n"
        "  shift\n"
        "fi\n"
        "SCRIPT_DIR=$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\n"
        "case \"$MODE\" in\n"
        "  boot)\n"
        "    exec python -m transformer_os boot \"$SCRIPT_DIR/os.tos\" \"$@\"\n"
        "    ;;\n"
        "  ui)\n"
        "    exec python -m transformer_os ui \"$SCRIPT_DIR/os.tos\" \"$@\"\n"
        "    ;;\n"
        "  launch)\n"
        "    exec python -m transformer_os launch \"$SCRIPT_DIR/os.tos\" \"$@\"\n"
        "    ;;\n"
        "  *)\n"
        "    echo \"usage: sh launch.sh [boot|ui|launch] [extra args...]\" >&2\n"
        "    exit 2\n"
        "    ;;\n"
        "esac\n"
    ).encode("utf-8")


def create_iso_artifact(
    bundle_path: str | Path,
    iso_path: str | Path,
    *,
    volume_id: str = DEFAULT_ISO_VOLUME_ID,
) -> Path:
    pycdlib = _require_pycdlib()
    bundle_source = Path(bundle_path)
    iso_target = Path(iso_path)
    iso_target.parent.mkdir(parents=True, exist_ok=True)

    iso = pycdlib.PyCdlib()
    iso.new(
        interchange_level=3,
        joliet=3,
        rock_ridge="1.09",
        vol_ident=_normalize_volume_id(volume_id),
    )
    bundle_bytes = bundle_source.read_bytes()
    iso.add_fp(
        BytesIO(bundle_bytes),
        len(bundle_bytes),
        iso_path=ISO_BUNDLE_ISO_PATH,
        rr_name=ISO_BUNDLE_RR_PATH.lstrip("/"),
        joliet_path=ISO_BUNDLE_JOLIET_PATH,
    )
    readme_bytes = _readme_text()
    iso.add_fp(
        BytesIO(readme_bytes),
        len(readme_bytes),
        iso_path=ISO_README_ISO_PATH,
        rr_name=ISO_README_RR_PATH.lstrip("/"),
        joliet_path=ISO_README_JOLIET_PATH,
    )
    launcher_bytes = _launcher_script_text()
    iso.add_fp(
        BytesIO(launcher_bytes),
        len(launcher_bytes),
        iso_path=ISO_LAUNCHER_ISO_PATH,
        rr_name=ISO_LAUNCHER_RR_PATH.lstrip("/"),
        joliet_path=ISO_LAUNCHER_JOLIET_PATH,
    )
    iso.write(str(iso_target))
    iso.close()
    return iso_target


def _read_iso_file_bytes(path: str | Path, *, rr_path: str) -> bytes:
    pycdlib = _require_pycdlib()
    iso = pycdlib.PyCdlib()
    iso.open(str(Path(path)))
    output = BytesIO()
    try:
        iso.get_file_from_iso_fp(output, rr_path=rr_path)
    finally:
        iso.close()
    return output.getvalue()


def read_bundle_bytes_from_iso(path: str | Path) -> bytes:
    return _read_iso_file_bytes(path, rr_path=ISO_BUNDLE_RR_PATH)


def extract_bundle_from_iso(path: str | Path, output_path: str | Path) -> Path:
    output_target = Path(output_path)
    output_target.parent.mkdir(parents=True, exist_ok=True)
    output_target.write_bytes(read_bundle_bytes_from_iso(path))
    return output_target


def read_launcher_script_from_iso(path: str | Path) -> str:
    return _read_iso_file_bytes(path, rr_path=ISO_LAUNCHER_RR_PATH).decode("utf-8")
