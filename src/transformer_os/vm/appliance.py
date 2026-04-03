from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from importlib import util as importlib_util
from io import BytesIO
from pathlib import Path
import math
import os
import shlex
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
from typing import Iterable, Iterator, Sequence

from transformer_os.runtime.assistant_profiles import DEFAULT_ASSISTANT_PROFILE, get_assistant_profile
from transformer_os.runtime.checkpoint import bundle_artifact_files, default_manifest_path
from transformer_os.runtime.iso import extract_bundle_from_iso


DEFAULT_VM_MEMORY_MB = 16384
DEFAULT_VM_CPUS = 2
DEFAULT_VM_AUTO_STEPS = 48
DEFAULT_VM_ISO_VOLUME_ID = "TRANSFORMEROSVM"
DEFAULT_GUEST_ARTIFACT_PATH = "/opt/transformer-os/os.tos"
DEFAULT_GUEST_MODEL_PATH = "/opt/models/qwen"
DEFAULT_GUEST_SCENARIO_PATH = "/opt/transformer-os/configs/scenarios/boot_easy.yaml"
DEFAULT_VM_ROOTFS_IMAGE_NAME = "rootfs.squashfs"

_DEFAULT_BOOT_MODULE_NAMES: tuple[str, ...] = (
    "libahci",
    "ahci",
    "isofs",
)

_DEFAULT_VM_MODULES: tuple[str, ...] = (
    "accelerate",
    "certifi",
    "charset_normalizer",
    "cusparselt",
    "filelock",
    "fsspec",
    "huggingface_hub",
    "idna",
    "jinja2",
    "markupsafe",
    "mpmath",
    "nvidia",
    "networkx",
    "numpy",
    "packaging",
    "psutil",
    "regex",
    "requests",
    "safetensors",
    "sympy",
    "tokenizers",
    "torch",
    "torchgen",
    "tqdm",
    "transformers",
    "typing_extensions",
    "urllib3",
    "yaml",
)

_DEFAULT_OVMF_CODE_CANDIDATES: tuple[str, ...] = (
    "/usr/share/OVMF/OVMF_CODE.fd",
    "/usr/share/OVMF/OVMF_CODE_4M.fd",
    "/usr/share/qemu/OVMF.fd",
)

_DEFAULT_OVMF_VARS_CANDIDATES: tuple[str, ...] = (
    "/usr/share/OVMF/OVMF_VARS.fd",
    "/usr/share/OVMF/OVMF_VARS_4M.fd",
    "/usr/share/qemu/OVMF_VARS.fd",
)


class VmBuildError(RuntimeError):
    """Raised when the VM appliance cannot be built or launched."""


@dataclass(frozen=True, slots=True)
class VmRunConfig:
    iso_path: Path
    memory_mb: int = DEFAULT_VM_MEMORY_MB
    cpus: int = DEFAULT_VM_CPUS
    timeout_seconds: int | None = None
    ovmf_code_path: Path | None = None
    ovmf_vars_path: Path | None = None
    qemu_binary: str = "qemu-system-x86_64"
    extra_args: tuple[str, ...] = ()


def render_guest_init_script(
    artifact_path: str = DEFAULT_GUEST_ARTIFACT_PATH,
    assistant_model_path: str = DEFAULT_GUEST_MODEL_PATH,
    scenario_path: str = DEFAULT_GUEST_SCENARIO_PATH,
    auto_steps: int = DEFAULT_VM_AUTO_STEPS,
    library_paths: Sequence[str] | None = None,
) -> str:
    ld_library_path = ":".join(library_paths or _default_guest_library_paths())
    return f"""#!/bin/busybox sh
set -eu
export PATH=/bin:/usr/bin:/sbin:/usr/sbin
mkdir -p /proc /sys /dev /run /tmp /root
if ! mount -t devtmpfs devtmpfs /dev; then
  mount -t tmpfs tmpfs /dev || true
fi
mount -t proc proc /proc || true
mount -t sysfs sysfs /sys || true
mount -t tmpfs tmpfs /run || true
mount -t tmpfs tmpfs /tmp || true
echo "[guest] Transformer OS VM appliance booted."
export HOME=/root
export LANG=C
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHOME=/usr
export PYTHONPATH=/opt/python/site-packages:/opt/transformer-os/src
export LD_LIBRARY_PATH={ld_library_path}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
echo "[guest] Launching Transformer OS terminal with bundled Qwen sidecar..."
/usr/bin/python3 -m transformer_os launch "{artifact_path}" --assistant-model "{assistant_model_path}" --assistant-device cpu --scenario "{scenario_path}" --auto {auto_steps}
status=$?
echo "[guest] Transformer OS runtime exited with code $status."
echo "[guest] Dropping to recovery shell."
exec /bin/busybox sh
"""


def resolve_local_assistant_model(
    model_name_or_path: str | None = None,
    profile_name: str | None = DEFAULT_ASSISTANT_PROFILE,
    *,
    local_only: bool = False,
) -> Path:
    resolved_name = model_name_or_path
    if resolved_name is None:
        if profile_name is None:
            raise VmBuildError("VM appliance build requires an assistant model path or assistant profile.")
        resolved_name = get_assistant_profile(profile_name).model_name_or_path

    candidate = Path(resolved_name).expanduser()
    if candidate.exists():
        return _validate_assistant_snapshot(candidate)

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise VmBuildError(
            "Bundling a Hugging Face sidecar model requires `huggingface_hub` via the assistant dependency set."
        ) from exc

    try:
        snapshot_path = snapshot_download(resolved_name, local_files_only=True)
    except Exception:
        if local_only:
            raise VmBuildError(
                f"Assistant model `{resolved_name}` was not found locally. Download it first or pass a local path."
            ) from None
        snapshot_path = snapshot_download(resolved_name)
    return _validate_assistant_snapshot(Path(snapshot_path))


def build_vm_iso(
    artifact_path: str | Path,
    output_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    assistant_model: str | None = None,
    assistant_profile: str | None = DEFAULT_ASSISTANT_PROFILE,
    scenario_path: str | Path = Path("configs/scenarios/boot_easy.yaml"),
    kernel_path: str | Path | None = None,
    volume_id: str = DEFAULT_VM_ISO_VOLUME_ID,
) -> Path:
    _ensure_vm_build_prerequisites()
    output_target = Path(output_path)
    scenario_source = Path(scenario_path)
    if not scenario_source.exists():
        raise VmBuildError(f"Scenario file {scenario_source} does not exist.")

    print("[vmiso] resolving bundled assistant snapshot", flush=True)
    assistant_source = resolve_local_assistant_model(assistant_model, assistant_profile)
    print(f"[vmiso] using assistant payload from {assistant_source}", flush=True)
    kernel_source = _resolve_kernel_image(kernel_path)
    print(f"[vmiso] using kernel {kernel_source}", flush=True)
    kernel_modules_dir = _resolve_kernel_modules_dir(kernel_source)
    print(f"[vmiso] using kernel modules from {kernel_modules_dir}", flush=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        staging_root = Path(tmp_dir)
        print("[vmiso] preparing single-file OS bundle", flush=True)
        bundle_source = _prepare_bundle_source(
            artifact_path=artifact_path,
            manifest_path=manifest_path,
            workspace=staging_root,
        )
        rootfs = staging_root / "rootfs"
        rootfs.mkdir(parents=True, exist_ok=True)
        print("[vmiso] staging guest root filesystem", flush=True)
        _create_guest_rootfs(
            rootfs=rootfs,
            bundle_source=bundle_source,
            assistant_source=assistant_source,
            scenario_source=scenario_source,
        )
        print("[vmiso] validating staged guest runtime imports", flush=True)
        _smoke_check_staged_runtime(rootfs)
        print("[vmiso] building compressed guest rootfs image", flush=True)
        rootfs_image = _build_rootfs_squashfs(rootfs, staging_root / DEFAULT_VM_ROOTFS_IMAGE_NAME)
        print("[vmiso] building boot initramfs", flush=True)
        boot_root = staging_root / "boot-initramfs-root"
        _create_boot_rootfs(boot_root=boot_root, kernel_modules_dir=kernel_modules_dir)
        initramfs_path = _build_initramfs(boot_root, staging_root / "initramfs.cpio.gz")
        print("[vmiso] creating EFI system partition image", flush=True)
        esp_image = _build_esp_image(
            kernel_path=kernel_source,
            initramfs_path=initramfs_path,
            output_path=staging_root / "efi.img",
        )
        print("[vmiso] writing bootable VM ISO", flush=True)
        return _build_vm_iso_image(
            esp_image,
            rootfs_image,
            output_target,
            volume_id=volume_id,
        )


def build_qemu_command(
    config: VmRunConfig,
    *,
    ovmf_code_path: Path,
    ovmf_vars_copy: Path,
    boot_drive_path: Path | None = None,
) -> list[str]:
    command = [
        config.qemu_binary,
        "-machine",
        "q35,accel=tcg",
        "-cpu",
        "max",
        "-m",
        str(config.memory_mb),
        "-smp",
        str(config.cpus),
        "-display",
        "none",
        "-serial",
        "stdio",
        "-monitor",
        "none",
        "-nic",
        "none",
        "-no-reboot",
        "-drive",
        f"if=pflash,format=raw,readonly=on,file={ovmf_code_path}",
        "-drive",
        f"if=pflash,format=raw,file={ovmf_vars_copy}",
    ]
    if boot_drive_path is not None:
        command.extend(
            [
                "-drive",
                f"if=virtio,format=raw,file={boot_drive_path}",
            ]
        )
    command.extend(
        [
            "-cdrom",
            str(config.iso_path),
            *config.extra_args,
        ]
    )
    return command


def run_vm_iso(config: VmRunConfig) -> int:
    _ensure_vm_run_prerequisites()
    ovmf_code, ovmf_vars = _resolve_ovmf_paths(config.ovmf_code_path, config.ovmf_vars_path)
    with tempfile.TemporaryDirectory() as tmp_dir:
        vars_copy = Path(tmp_dir) / ovmf_vars.name
        shutil.copy2(ovmf_vars, vars_copy)
        boot_drive_path = None
        if config.iso_path.suffix.lower() == ".iso":
            boot_drive_path = _extract_vm_boot_image_from_iso(config.iso_path, Path(tmp_dir) / "efiimg.img")
        command = build_qemu_command(
            config,
            ovmf_code_path=ovmf_code,
            ovmf_vars_copy=vars_copy,
            boot_drive_path=boot_drive_path,
        )
        try:
            completed = subprocess.run(command, timeout=config.timeout_seconds, check=False)
        except subprocess.TimeoutExpired:
            print(f"[vmrun] Timed out after {config.timeout_seconds}s; terminating QEMU.")
            return 124
        return completed.returncode


def _ensure_vm_build_prerequisites() -> None:
    for command in ("cpio", "gzip", "busybox", "depmod", "mksquashfs", "mkfs.vfat"):
        _require_command(command)
    _require_python_module("pycdlib", install_hint='python -m pip install -e ".[vm]"')
    _require_python_module("pyfatfs", install_hint='python -m pip install -e ".[vm]"')


def _ensure_vm_run_prerequisites() -> None:
    _require_command("qemu-system-x86_64")
    _resolve_ovmf_paths(None, None)


def _require_command(name: str) -> str:
    resolved = shutil.which(name)
    if resolved is None:
        raise VmBuildError(f"Required host tool `{name}` is not available in PATH.")
    return resolved


def _require_python_module(name: str, *, install_hint: str) -> None:
    if importlib_util.find_spec(name) is None:
        raise VmBuildError(f"Python module `{name}` is required. Install with: {install_hint}")


def _validate_assistant_snapshot(path: Path) -> Path:
    config_file = path / "config.json"
    tokenizer_files = ("tokenizer.json", "tokenizer_config.json")
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("*.bin"))
    if not config_file.exists() or not has_weights or not any((path / name).exists() for name in tokenizer_files):
        raise VmBuildError(
            f"Assistant model directory {path} is missing required Hugging Face snapshot files."
        )
    return path


def _resolve_kernel_image(kernel_path: str | Path | None) -> Path:
    if kernel_path is not None:
        candidate = Path(kernel_path)
        if not candidate.exists() or not _is_readable_file(candidate):
            raise VmBuildError(f"Kernel image {candidate} does not exist or is not readable.")
        return candidate
    default_kernel = Path("/boot/vmlinuz")
    if default_kernel.exists() and _is_readable_file(default_kernel):
        return default_kernel
    candidates = [
        candidate
        for candidate in sorted(Path("/boot").glob("vmlinuz-*"))
        if _is_readable_file(candidate)
    ]
    if not candidates:
        extracted = _extract_kernel_from_cached_package()
        if extracted is None:
            raise VmBuildError("No readable kernel image was found under /boot or the local apt cache.")
        return extracted
    return candidates[-1]


def _is_readable_file(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            handle.read(1)
        return True
    except OSError:
        return False


def _extract_kernel_from_cached_package() -> Path | None:
    archive_dir = Path("/var/cache/apt/archives")
    if not archive_dir.exists():
        return None
    package_candidates = sorted(archive_dir.glob("linux-image-[0-9]*_amd64.deb"))
    if not package_candidates:
        return None
    package_path = package_candidates[-1]
    cache_root = Path.home() / ".cache/transformer_os/vm-kernels" / package_path.stem
    extracted_kernel = next(cache_root.glob("boot/vmlinuz-*"), None) if cache_root.exists() else None
    if extracted_kernel is not None and _is_readable_file(extracted_kernel):
        return extracted_kernel
    _require_command("dpkg-deb")
    cache_root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["dpkg-deb", "-x", str(package_path), str(cache_root)], check=True)
    extracted_kernel = next(cache_root.glob("boot/vmlinuz-*"), None)
    if extracted_kernel is None or not _is_readable_file(extracted_kernel):
        raise VmBuildError(f"Failed to extract a readable kernel image from cached package {package_path}.")
    return extracted_kernel


def _kernel_version_from_image(kernel_path: Path) -> str:
    name = kernel_path.name
    if not name.startswith("vmlinuz-"):
        raise VmBuildError(f"Could not infer kernel version from image path {kernel_path}.")
    return name.removeprefix("vmlinuz-")


def _resolve_kernel_modules_dir(kernel_path: Path) -> Path:
    version = _kernel_version_from_image(kernel_path)
    host_modules_dir = Path("/lib/modules") / version
    if host_modules_dir.exists():
        return host_modules_dir
    extracted_root = _extract_kernel_modules_from_cached_package(version)
    modules_dir = extracted_root / "lib/modules" / version
    if not modules_dir.exists():
        raise VmBuildError(f"Could not locate kernel modules for version {version}.")
    return modules_dir


def _extract_kernel_modules_from_cached_package(version: str) -> Path:
    archive_dir = Path("/var/cache/apt/archives")
    package_candidates = sorted(archive_dir.glob(f"linux-modules-{version}*_amd64.deb"))
    if not package_candidates:
        raise VmBuildError(f"No cached linux-modules package was found for kernel version {version}.")
    package_path = package_candidates[-1]
    cache_root = Path.home() / ".cache/transformer_os/vm-kernels" / package_path.stem
    modules_dir = cache_root / "lib/modules" / version
    if modules_dir.exists():
        return cache_root
    _require_command("dpkg-deb")
    cache_root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["dpkg-deb", "-x", str(package_path), str(cache_root)], check=True)
    if not modules_dir.exists():
        raise VmBuildError(f"Failed to extract linux-modules package {package_path}.")
    return cache_root


def _resolve_ovmf_paths(
    code_path: str | Path | None,
    vars_path: str | Path | None,
) -> tuple[Path, Path]:
    resolved_code = _first_existing_path((str(code_path),) if code_path is not None else _DEFAULT_OVMF_CODE_CANDIDATES)
    resolved_vars = _first_existing_path((str(vars_path),) if vars_path is not None else _DEFAULT_OVMF_VARS_CANDIDATES)
    if resolved_code is None or resolved_vars is None:
        raise VmBuildError("Could not locate OVMF firmware files required for UEFI QEMU boot.")
    return resolved_code, resolved_vars


def _first_existing_path(candidates: Sequence[str]) -> Path | None:
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    return None


def _prepare_bundle_source(
    *,
    artifact_path: str | Path,
    manifest_path: str | Path | None,
    workspace: Path,
) -> Path:
    source = Path(artifact_path)
    if source.suffix.lower() == ".iso":
        extracted = workspace / "os.tos"
        return extract_bundle_from_iso(source, extracted)
    if source.suffix.lower() == ".tos":
        target = workspace / "os.tos"
        shutil.copy2(source, target)
        return target
    bundle_target = workspace / "os.tos"
    bundle_manifest = default_manifest_path(source) if manifest_path is None else Path(manifest_path)
    return bundle_artifact_files(source, bundle_target, manifest_path=bundle_manifest)


def _create_guest_rootfs(
    *,
    rootfs: Path,
    bundle_source: Path,
    assistant_source: Path,
    scenario_source: Path,
) -> None:
    for relative_dir in (
        "bin",
        "dev",
        "etc",
        "opt/models",
        "opt/python/site-packages",
        "opt/transformer-os/configs/scenarios",
        "opt/transformer-os/src",
        "proc",
        "root",
        "run",
        "sys",
        "tmp",
        "usr/bin",
        "usr/lib",
    ):
        (rootfs / relative_dir).mkdir(parents=True, exist_ok=True)

    _stage_busybox(rootfs)
    _stage_python(rootfs)
    _stage_python_packages(rootfs / "opt/python/site-packages")
    _stage_project_files(rootfs, bundle_source=bundle_source, scenario_source=scenario_source)
    _copy_tree(assistant_source, rootfs / DEFAULT_GUEST_MODEL_PATH.lstrip("/"))
    _write_text(rootfs / "etc/os-release", _guest_os_release_text())
    guest_library_paths = [
        "/" + str(path.relative_to(rootfs))
        for path in _guest_runtime_library_dirs(rootfs / "opt/python/site-packages")
    ]
    init_path = rootfs / "init"
    _write_text(init_path, render_guest_init_script(library_paths=guest_library_paths))
    init_path.chmod(init_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    _copy_shared_library_closure(rootfs)


def _create_boot_rootfs(*, boot_root: Path, kernel_modules_dir: Path) -> None:
    module_files = _resolve_module_closure(kernel_modules_dir, _DEFAULT_BOOT_MODULE_NAMES)
    for relative_dir in ("bin", "dev", "proc", "sys", "iso", "newroot", "lib/modules"):
        (boot_root / relative_dir).mkdir(parents=True, exist_ok=True)
    _stage_busybox(
        boot_root,
        applets=("sh", "mount", "mkdir", "sleep", "insmod", "switch_root"),
    )
    module_paths: list[str] = []
    for source in module_files:
        relative_path = source.relative_to(kernel_modules_dir)
        destination = boot_root / "lib/modules" / kernel_modules_dir.name / relative_path
        _copy_file(source, destination)
        module_paths.append("/lib/modules/" + kernel_modules_dir.name + "/" + str(relative_path))
    init_path = boot_root / "init"
    _write_text(init_path, render_bootstrap_init_script(module_paths))
    init_path.chmod(init_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def render_bootstrap_init_script(
    module_paths: Sequence[str],
    rootfs_image_name: str = DEFAULT_VM_ROOTFS_IMAGE_NAME,
) -> str:
    insmod_lines = "\n".join(f"insmod {module_path} || true" for module_path in module_paths)
    return f"""#!/bin/busybox sh
set -eu
export PATH=/bin:/usr/bin:/sbin:/usr/sbin
mkdir -p /proc /sys /dev /iso /newroot
if ! mount -t devtmpfs devtmpfs /dev; then
  mount -t tmpfs tmpfs /dev || true
fi
mount -t proc proc /proc || true
mount -t sysfs sysfs /sys || true
{insmod_lines}
for _ in 1 2 3 4 5 6 7 8 9 10; do
  if [ -b /dev/sr0 ] || [ -b /dev/sr1 ]; then
    break
  fi
  sleep 1
done
mounted=0
for dev in /dev/sr0 /dev/sr1 /dev/sda /dev/vda /dev/hdc; do
  [ -b "$dev" ] || continue
  if mount -t iso9660 -o ro "$dev" /iso; then
    mounted=1
    break
  fi
done
if [ "$mounted" -ne 1 ]; then
  echo "[boot] failed to mount ISO root."
  exec sh
fi
if [ ! -f /iso/{rootfs_image_name} ]; then
  echo "[boot] missing {rootfs_image_name} on ISO root."
  exec sh
fi
if ! mount -t squashfs -o loop,ro /iso/{rootfs_image_name} /newroot; then
  echo "[boot] failed to mount guest squashfs root."
  exec sh
fi
exec switch_root /newroot /init
"""


def _module_name_from_filename(path: Path) -> str:
    for suffix in (".ko.zst", ".ko.xz", ".ko.gz", ".ko"):
        if path.name.endswith(suffix):
            return path.name[: -len(suffix)]
    return path.stem


def _ensure_modules_dep(modules_dir: Path) -> Path:
    dep_file = modules_dir / "modules.dep"
    if dep_file.exists():
        return dep_file
    version = modules_dir.name
    package_root = modules_dir.parents[2]
    subprocess.run(
        ["depmod", "-b", str(package_root), version],
        check=True,
        capture_output=True,
        text=True,
    )
    if not dep_file.exists():
        raise VmBuildError(f"depmod did not produce {dep_file}.")
    return dep_file


def _resolve_module_closure(modules_dir: Path, module_names: Sequence[str]) -> list[Path]:
    dep_file = _ensure_modules_dep(modules_dir)
    dependency_map: dict[str, list[str]] = {}
    name_lookup: dict[str, str] = {}
    for line in dep_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in line:
            continue
        module_path, dependency_blob = line.split(":", 1)
        relative_path = module_path.strip()
        dependencies = [value for value in dependency_blob.strip().split() if value]
        dependency_map[relative_path] = dependencies
        name_lookup.setdefault(_module_name_from_filename(Path(relative_path)), relative_path)
    for module_file in modules_dir.rglob("*.ko*"):
        name_lookup.setdefault(_module_name_from_filename(module_file), str(module_file.relative_to(modules_dir)))

    ordered_paths: list[str] = []
    seen: set[str] = set()

    def visit(relative_path: str) -> None:
        if relative_path in seen:
            return
        for dependency in dependency_map.get(relative_path, []):
            visit(dependency)
        seen.add(relative_path)
        ordered_paths.append(relative_path)

    for module_name in module_names:
        relative_path = name_lookup.get(module_name)
        if relative_path is None:
            continue
        visit(relative_path)
    return [modules_dir / relative_path for relative_path in ordered_paths]


def _stage_busybox(rootfs: Path, applets: Sequence[str] | None = None) -> None:
    busybox_source = Path(_require_command("busybox"))
    busybox_target = rootfs / "bin/busybox"
    busybox_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(busybox_source, busybox_target)
    for name in (applets or ("sh", "mount", "mkdir")):
        link_path = rootfs / f"bin/{name}"
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to("busybox")


def _stage_python(rootfs: Path) -> None:
    python_executable = Path(sys.executable)
    resolved_python = python_executable.resolve()
    _copy_absolute_path(resolved_python, rootfs)
    python_link = rootfs / python_executable.relative_to("/")
    if python_link != rootfs / resolved_python.relative_to("/"):
        python_link.parent.mkdir(parents=True, exist_ok=True)
        if python_link.exists() or python_link.is_symlink():
            python_link.unlink()
        python_link.symlink_to(os.path.relpath(rootfs / resolved_python.relative_to("/"), python_link.parent))
    stdlib_path = Path(sysconfig.get_path("stdlib"))
    _copy_tree(stdlib_path, rootfs / stdlib_path.relative_to("/"))


def _stage_python_packages(site_packages_root: Path) -> None:
    copied_paths: set[Path] = set()
    package_map = importlib_metadata.packages_distributions()
    for module_name in _DEFAULT_VM_MODULES:
        spec = importlib_util.find_spec(module_name)
        if spec is None:
            continue
        source_entries = _spec_paths(spec)
        for source in source_entries:
            _copy_site_entry(source, site_packages_root, copied_paths)
            if source.is_dir():
                sibling_libs = source.parent / f"{source.name}.libs"
                if sibling_libs.exists():
                    _copy_site_entry(sibling_libs, site_packages_root, copied_paths)
            _copy_adjacent_metadata(source, site_packages_root, copied_paths)
        for distribution_name in package_map.get(module_name, []):
            try:
                distribution = importlib_metadata.distribution(distribution_name)
            except importlib_metadata.PackageNotFoundError:
                continue
            distribution_path = getattr(distribution, "_path", None)
            if distribution_path is None:
                continue
            _copy_site_entry(Path(distribution_path), site_packages_root, copied_paths)


def _spec_paths(spec: object) -> list[Path]:
    paths: list[Path] = []
    submodule_locations = getattr(spec, "submodule_search_locations", None)
    if submodule_locations:
        for location in submodule_locations:
            candidate = Path(str(location))
            if candidate.exists():
                paths.append(candidate)
        return paths
    origin = getattr(spec, "origin", None)
    if origin and origin not in {"built-in", "frozen"}:
        candidate = Path(str(origin))
        if candidate.exists():
            paths.append(candidate)
    return paths


def _copy_site_entry(source: Path, site_packages_root: Path, copied_paths: set[Path]) -> None:
    if source in copied_paths:
        return
    copied_paths.add(source)
    destination = site_packages_root / source.name
    if source.is_dir():
        _copy_tree(source, destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        _copy_file(source, destination)


def _copy_adjacent_metadata(source: Path, site_packages_root: Path, copied_paths: set[Path]) -> None:
    parent = source.parent
    names = {
        source.stem if source.is_file() else source.name,
        source.name.replace("_", "-"),
        source.name.replace("-", "_"),
    }
    for pattern_name in names:
        if not pattern_name:
            continue
        for pattern in (f"{pattern_name}-*.dist-info", f"{pattern_name}-*.egg-info"):
            for metadata_path in parent.glob(pattern):
                _copy_site_entry(metadata_path, site_packages_root, copied_paths)


def _stage_project_files(rootfs: Path, *, bundle_source: Path, scenario_source: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    _copy_tree(repo_root / "src", rootfs / "opt/transformer-os/src")
    scenario_target = rootfs / DEFAULT_GUEST_SCENARIO_PATH.lstrip("/")
    scenario_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(scenario_source, scenario_target)
    artifact_target = rootfs / DEFAULT_GUEST_ARTIFACT_PATH.lstrip("/")
    artifact_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle_source, artifact_target)


def _copy_shared_library_closure(rootfs: Path) -> None:
    pending = [path for path in _iter_elf_files(rootfs)]
    seen: set[Path] = set()
    while pending:
        candidate = pending.pop()
        if candidate in seen:
            continue
        seen.add(candidate)
        for library in _ldd_dependencies(candidate):
            if library.is_relative_to(rootfs):
                if library not in seen and _is_elf_file(library):
                    pending.append(library)
                continue
            target = rootfs / library.relative_to("/")
            if not target.exists():
                _copy_absolute_path(library, rootfs)
                if _is_elf_file(target):
                    pending.append(target)


def _iter_elf_files(rootfs: Path) -> Iterator[Path]:
    for file_path in rootfs.rglob("*"):
        if file_path.is_file() and _is_elf_file(file_path):
            yield file_path


def _is_elf_file(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(4) == b"\x7fELF"
    except OSError:
        return False


def _ldd_dependencies(path: Path) -> list[Path]:
    try:
        completed = subprocess.run(
            ["ldd", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError:
        return []
    dependencies: list[Path] = []
    for line in completed.stdout.splitlines():
        line = line.strip()
        if "=>" in line:
            _, rhs = line.split("=>", 1)
            location = rhs.strip().split(" ", 1)[0]
        else:
            location = line.split(" ", 1)[0]
        if location.startswith("/") and Path(location).exists():
            dependencies.append(Path(location))
    return dependencies


def _copy_absolute_path(source: Path, rootfs: Path) -> Path:
    if not source.is_absolute():
        raise ValueError(f"Expected absolute path, got {source}")
    destination = rootfs / source.relative_to("/")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _copy_file(source, destination)
    return destination


def _copy_tree(source: Path, destination: Path) -> None:
    shutil.copytree(source, destination, symlinks=False, copy_function=_copy_file, dirs_exist_ok=True)


def _copy_file(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> str:
    source_path = Path(source)
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_source = source_path.resolve()
    try:
        if destination_path.exists():
            destination_path.unlink()
        os.link(resolved_source, destination_path)
    except OSError:
        shutil.copy2(resolved_source, destination_path)
    return str(destination_path)


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _guest_os_release_text() -> str:
    return (
        "NAME=TransformerOSVM\n"
        "ID=transformer-os-vm\n"
        "PRETTY_NAME=Transformer OS VM Appliance\n"
        "VERSION_ID=0.1\n"
    )


def _default_guest_library_paths() -> tuple[str, ...]:
    return (
        "/opt/python/site-packages/torch/lib",
        "/opt/python/site-packages/cusparselt/lib",
        "/opt/python/site-packages/nvidia/cublas/lib",
        "/opt/python/site-packages/nvidia/cuda_cupti/lib",
        "/opt/python/site-packages/nvidia/cuda_nvrtc/lib",
        "/opt/python/site-packages/nvidia/cuda_runtime/lib",
        "/opt/python/site-packages/nvidia/cudnn/lib",
        "/opt/python/site-packages/nvidia/cufft/lib",
        "/opt/python/site-packages/nvidia/curand/lib",
        "/opt/python/site-packages/nvidia/cusolver/lib",
        "/opt/python/site-packages/nvidia/cusparse/lib",
        "/opt/python/site-packages/nvidia/cusparselt/lib",
        "/opt/python/site-packages/nvidia/nccl/lib",
        "/opt/python/site-packages/nvidia/nvjitlink/lib",
        "/opt/python/site-packages/nvidia/nvtx/lib",
    )


def _guest_runtime_library_dirs(site_packages_root: Path) -> list[Path]:
    library_paths: list[Path] = []
    torch_lib = site_packages_root / "torch/lib"
    if torch_lib.exists():
        library_paths.append(torch_lib)
    for child in sorted(site_packages_root.iterdir()):
        top_level_lib = child / "lib"
        if child.is_dir() and top_level_lib.exists() and top_level_lib not in library_paths:
            library_paths.append(top_level_lib)
    nvidia_root = site_packages_root / "nvidia"
    if nvidia_root.exists():
        for child in sorted(nvidia_root.iterdir()):
            lib_dir = child / "lib"
            if lib_dir.exists():
                library_paths.append(lib_dir)
    triton_root = site_packages_root / "triton"
    if triton_root.exists():
        for lib_dir in triton_root.rglob("lib"):
            if lib_dir.is_dir():
                library_paths.append(lib_dir)
    return library_paths


def _smoke_check_staged_runtime(rootfs: Path) -> None:
    guest_pythonhome = rootfs / "usr"
    guest_site = rootfs / "opt/python/site-packages"
    guest_src = rootfs / "opt/transformer-os/src"
    guest_model = rootfs / DEFAULT_GUEST_MODEL_PATH.lstrip("/")
    command = [
        sys.executable,
        "-S",
        "-c",
        (
            "import transformer_os.runtime.assistant; "
            "from transformers import AutoConfig, AutoTokenizer; "
            f"AutoConfig.from_pretrained(r'{guest_model}', local_files_only=True); "
            f"AutoTokenizer.from_pretrained(r'{guest_model}', local_files_only=True); "
            "print('guest-import-ok')"
        ),
    ]
    env = os.environ.copy()
    env.update(
        {
            "PYTHONHOME": str(guest_pythonhome),
            "PYTHONPATH": f"{guest_site}:{guest_src}",
            "PYTHONNOUSERSITE": "1",
            "LD_LIBRARY_PATH": ":".join(str(path) for path in _guest_runtime_library_dirs(guest_site)),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    completed = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        combined = (completed.stdout + completed.stderr).strip()
        raise VmBuildError(f"Staged guest runtime import check failed:\n{combined}")


def _build_rootfs_squashfs(rootfs: Path, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [
            "mksquashfs",
            str(rootfs),
            str(output_path),
            "-noappend",
            "-comp",
            "xz",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise VmBuildError(f"mksquashfs failed while building guest rootfs image: {completed.stderr}")
    return output_path


def _build_initramfs(rootfs: Path, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = (
        "set -euo pipefail && "
        f"cd {shlex.quote(str(rootfs))} && "
        f"find . -print0 | cpio --null --create --format=newc | gzip -6 -c > {shlex.quote(str(output_path))}"
    )
    completed = subprocess.run(
        ["bash", "-lc", command],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise VmBuildError(f"cpio/gzip failed while building initramfs: {completed.stderr}")
    return output_path


def _build_uki(
    *,
    kernel_path: Path,
    initramfs_path: Path,
    output_path: Path,
) -> Path:
    os_release_path = output_path.with_name("os-release")
    cmdline_path = output_path.with_name("cmdline.txt")
    os_release_path.write_text(_guest_os_release_text(), encoding="utf-8")
    cmdline_path.write_text("console=ttyS0 rdinit=/init loglevel=4 panic=-1", encoding="utf-8")
    stub_candidates = (
        Path("/usr/lib/systemd/boot/efi/linuxx64.efi.stub"),
        Path("/lib/systemd/boot/efi/linuxx64.efi.stub"),
    )
    stub_path = next((candidate for candidate in stub_candidates if candidate.exists()), None)
    if stub_path is None:
        raise VmBuildError("Could not locate the systemd EFI stub required to build a unified kernel image.")
    subprocess.run(
        [
            "objcopy",
            "--add-section",
            f".osrel={os_release_path}",
            "--change-section-vma",
            ".osrel=0x20000",
            "--add-section",
            f".cmdline={cmdline_path}",
            "--change-section-vma",
            ".cmdline=0x30000",
            "--add-section",
            f".linux={kernel_path}",
            "--change-section-vma",
            ".linux=0x2000000",
            "--add-section",
            f".initrd={initramfs_path}",
            "--change-section-vma",
            ".initrd=0x3000000",
            str(stub_path),
            str(output_path),
        ],
        check=True,
    )
    return output_path


def _build_esp_image(*, kernel_path: Path, initramfs_path: Path, output_path: Path) -> Path:
    from pyfatfs.PyFatFS import PyFatFS

    output_path.parent.mkdir(parents=True, exist_ok=True)
    boot_binary = _find_systemd_boot_binary()
    image_size = _esp_image_size_bytes(
        boot_binary.stat().st_size + kernel_path.stat().st_size + initramfs_path.stat().st_size
    )
    with output_path.open("wb") as handle:
        handle.truncate(image_size)
    subprocess.run(
        [_require_command("mkfs.vfat"), "-F", "32", "-n", "TRANSFORMER", str(output_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    filesystem = PyFatFS(str(output_path), read_only=False, preserve_case=True)
    try:
        filesystem.makedirs("/EFI/BOOT", recreate=True)
        filesystem.makedirs("/EFI/Linux", recreate=True)
        filesystem.makedirs("/loader/entries", recreate=True)
        _write_file_to_fat(filesystem, "/EFI/BOOT/BOOTX64.EFI", boot_binary)
        _write_file_to_fat(filesystem, "/EFI/Linux/vmlinuz", kernel_path)
        _write_file_to_fat(filesystem, "/EFI/Linux/initramfs.cpio.gz", initramfs_path)
        filesystem.writetext("/loader/loader.conf", _loader_conf_text())
        filesystem.writetext("/loader/entries/transformer-os.conf", _loader_entry_text())
        filesystem.writetext("/startup.nsh", "FS0:\\EFI\\BOOT\\BOOTX64.EFI\n")
    finally:
        filesystem.close()
    return output_path


def _find_systemd_boot_binary() -> Path:
    candidates = (
        Path("/usr/lib/systemd/boot/efi/systemd-bootx64.efi"),
        Path("/lib/systemd/boot/efi/systemd-bootx64.efi"),
    )
    boot_binary = next((candidate for candidate in candidates if candidate.exists()), None)
    if boot_binary is None:
        raise VmBuildError("Could not locate the systemd-boot EFI binary required to build the ESP image.")
    return boot_binary


def _loader_conf_text() -> str:
    return (
        "default transformer-os.conf\n"
        "timeout 0\n"
        "console-mode keep\n"
        "editor no\n"
    )


def _loader_entry_text() -> str:
    return (
        "title Transformer OS VM\n"
        "linux /EFI/Linux/vmlinuz\n"
        "initrd /EFI/Linux/initramfs.cpio.gz\n"
        "options console=ttyS0 rdinit=/init loglevel=4 panic=-1\n"
    )


def _write_file_to_fat(filesystem: object, target_path: str, source_path: Path) -> None:
    with source_path.open("rb") as source_handle, filesystem.openbin(target_path, "w") as target_handle:
        while True:
            chunk = source_handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            target_handle.write(chunk)


def _esp_image_size_bytes(payload_size_bytes: int) -> int:
    padding_bytes = 64 * 1024 * 1024
    base_size = payload_size_bytes + padding_bytes
    aligned = math.ceil(base_size / (16 * 1024 * 1024)) * (16 * 1024 * 1024)
    return max(aligned, 128 * 1024 * 1024)


def _build_vm_iso_image(
    esp_image: Path,
    rootfs_image: Path,
    output_path: Path,
    *,
    volume_id: str,
) -> Path:
    import pycdlib

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_suffix(f"{output_path.suffix}.tmp")
    if temporary_output.exists():
        temporary_output.unlink()
    if output_path.exists():
        output_path.unlink()
    iso = pycdlib.PyCdlib()
    iso.new(
        interchange_level=3,
        joliet=3,
        rock_ridge="1.09",
        vol_ident=_normalize_volume_id(volume_id),
    )
    iso.add_file(
        str(esp_image),
        iso_path="/EFIIMG.IMG;1",
        rr_name="efiimg.img",
        joliet_path="/efiimg.img",
    )
    iso.add_eltorito(
        "/EFIIMG.IMG;1",
        bootcatfile="/BOOT.CAT;1",
        efi=True,
        media_name="noemul",
        boot_load_size=4,
    )
    iso.add_file(
        str(rootfs_image),
        iso_path="/ROOTFS.SQ;1",
        rr_name=DEFAULT_VM_ROOTFS_IMAGE_NAME,
        joliet_path=f"/{DEFAULT_VM_ROOTFS_IMAGE_NAME}",
    )
    readme_bytes = _vm_iso_readme().encode("utf-8")
    iso.add_fp(
        BytesIO(readme_bytes),
        len(readme_bytes),
        iso_path="/README.TXT;1",
        rr_name="README.txt",
        joliet_path="/README.txt",
    )
    try:
        iso.write(str(temporary_output))
    finally:
        iso.close()
    temporary_output.replace(output_path)
    return output_path


def _extract_vm_boot_image_from_iso(iso_path: Path, output_path: Path) -> Path:
    import pycdlib

    output_path.parent.mkdir(parents=True, exist_ok=True)
    iso = pycdlib.PyCdlib()
    iso.open(str(iso_path))
    try:
        with output_path.open("wb") as handle:
            iso.get_file_from_iso_fp(handle, rr_path="/efiimg.img")
    finally:
        iso.close()
    return output_path


def _vm_iso_readme() -> str:
    return (
        "Transformer OS VM appliance ISO\n"
        "\n"
        "This image is intended for QEMU/OVMF boot.\n"
        "It boots directly into the Transformer OS terminal on a serial console\n"
        "and launches the bundled local Qwen sidecar offline.\n"
    )


def _normalize_volume_id(volume_id: str) -> str:
    cleaned = "".join(char if char.isalnum() else "_" for char in volume_id.upper()).strip("_")
    return (cleaned or DEFAULT_VM_ISO_VOLUME_ID)[:32]
