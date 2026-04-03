from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import zipfile

from transformer_os.eval.baselines import evaluate_policy, greedy_policy, random_policy_factory, scripted_policy
from transformer_os.model.config import load_model_config
from transformer_os.model.decoder import DecoderModel
from transformer_os.runtime.assistant import AssistantSidecar, create_assistant_provider
from transformer_os.runtime.assistant_profiles import get_assistant_profile
from transformer_os.runtime.checkpoint import (
    bundle_artifact_files,
    default_manifest_path,
    load_checkpoint_bundle,
    save_checkpoint_bundle,
)
from transformer_os.runtime.host import run_boot_session
from transformer_os.runtime.io import ByteActionTokenizer
from transformer_os.sim.actions import ACTION_NAMES
from transformer_os.sim.state import load_scenario_config
from transformer_os.train.curriculum import (
    CurriculumScheduler,
    DEFAULT_HOLDOUT_SCENARIOS,
    DEFAULT_TRAIN_SCENARIOS,
    load_scenarios,
)
from transformer_os.train.ppo import (
    PPOConfig,
    build_behavior_cloning_dataset,
    model_policy,
    set_seed,
    train_behavior_cloning,
    train_ppo,
)
from transformer_os.vm.appliance import (
    DEFAULT_VM_MEMORY_MB,
    VmRunConfig,
    build_vm_iso,
    run_vm_iso,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transformer OS prototype CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    boot_parser = subparsers.add_parser("boot", help="Load a checkpoint or single-file bundle and start the runtime host")
    boot_parser.add_argument("checkpoint", type=Path)
    boot_parser.add_argument("--manifest", type=Path, default=None)
    boot_parser.add_argument("--scenario", type=Path, default=Path("configs/scenarios/boot_easy.yaml"))
    boot_parser.add_argument("--device", default="cpu")
    boot_parser.add_argument("--auto", type=int, default=0)
    boot_parser.add_argument("--non-interactive", action="store_true")
    boot_parser.add_argument("--assistant-model", default=None)
    boot_parser.add_argument("--assistant-profile", default=None)
    boot_parser.add_argument("--assistant-provider", choices=("transformers",), default="transformers")
    boot_parser.add_argument("--assistant-device", default=None)
    boot_parser.add_argument("--assistant-max-new-tokens", type=int, default=None)
    boot_parser.add_argument("--no-assistant", action="store_true")

    export_parser = subparsers.add_parser("export", help="Export a bootable checkpoint artifact")
    export_parser.add_argument("checkpoint", type=Path)
    export_parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.json"))
    export_parser.add_argument("--model-config", type=Path, default=Path("configs/model/base.yaml"))
    export_parser.add_argument(
        "--scenario",
        action="append",
        default=[],
        help="Scenario config(s) used for heuristic cloning",
    )
    export_parser.add_argument("--preset", choices=("heuristic", "random"), default="heuristic")
    export_parser.add_argument("--device", default="cpu")
    export_parser.add_argument("--seed", type=int, default=7)
    export_parser.add_argument("--epochs", type=int, default=10)
    export_parser.add_argument("--episodes-per-scenario", type=int, default=12)
    export_parser.add_argument("--bundle", type=Path, default=None, help="Optional single-file bundle output, e.g. artifacts/os.tos")

    bundle_parser = subparsers.add_parser("bundle", help="Package checkpoint + manifest into one single-file OS artifact")
    bundle_parser.add_argument("checkpoint", type=Path)
    bundle_parser.add_argument("output", type=Path)
    bundle_parser.add_argument("--manifest", type=Path, default=None)

    iso_parser = subparsers.add_parser("iso", help="Wrap a bundle or checkpoint pair in an ISO container")
    iso_parser.add_argument("artifact", type=Path)
    iso_parser.add_argument("output", type=Path)
    iso_parser.add_argument("--manifest", type=Path, default=None)
    iso_parser.add_argument("--volume-id", default="TRANSFORMEROS")

    launch_parser = subparsers.add_parser("launch", help="Extract and run a bundle or ISO in terminal or web UI mode")
    launch_parser.add_argument("artifact", type=Path)
    launch_parser.add_argument("--manifest", type=Path, default=None)
    launch_parser.add_argument("--mode", choices=("boot", "ui"), default="boot")
    launch_parser.add_argument("--scenario", type=Path, default=Path("configs/scenarios/boot_easy.yaml"))
    launch_parser.add_argument("--device", default="cpu")
    launch_parser.add_argument("--auto", type=int, default=0)
    launch_parser.add_argument("--non-interactive", action="store_true")
    launch_parser.add_argument("--assistant-model", default=None)
    launch_parser.add_argument("--assistant-profile", default=None)
    launch_parser.add_argument("--assistant-provider", choices=("transformers",), default="transformers")
    launch_parser.add_argument("--assistant-device", default=None)
    launch_parser.add_argument("--assistant-max-new-tokens", type=int, default=None)
    launch_parser.add_argument("--no-assistant", action="store_true")
    launch_parser.add_argument("--host", default="127.0.0.1")
    launch_parser.add_argument("--port", type=int, default=8080)

    vmiso_parser = subparsers.add_parser("vmiso", help="Build a QEMU-bootable VM appliance ISO with a bundled local assistant model")
    vmiso_parser.add_argument("artifact", type=Path)
    vmiso_parser.add_argument("output", type=Path)
    vmiso_parser.add_argument("--manifest", type=Path, default=None)
    vmiso_parser.add_argument("--assistant-model", default=None)
    vmiso_parser.add_argument("--assistant-profile", default="qwen-0.5b")
    vmiso_parser.add_argument("--scenario", type=Path, default=Path("configs/scenarios/boot_easy.yaml"))
    vmiso_parser.add_argument("--kernel", type=Path, default=None)
    vmiso_parser.add_argument("--volume-id", default="TRANSFORMEROSVM")

    vmrun_parser = subparsers.add_parser("vmrun", help="Boot a VM appliance ISO in QEMU and attach to the serial console")
    vmrun_parser.add_argument("iso", type=Path)
    vmrun_parser.add_argument("--memory", type=int, default=DEFAULT_VM_MEMORY_MB)
    vmrun_parser.add_argument("--cpus", type=int, default=2)
    vmrun_parser.add_argument("--timeout-seconds", type=int, default=None)
    vmrun_parser.add_argument("--ovmf-code", type=Path, default=None)
    vmrun_parser.add_argument("--ovmf-vars", type=Path, default=None)
    vmrun_parser.add_argument("--qemu-binary", default="qemu-system-x86_64")
    vmrun_parser.add_argument("--qemu-arg", action="append", default=[])

    train_parser = subparsers.add_parser("train", help="Train the policy with PPO and export a checkpoint")
    train_parser.add_argument("checkpoint", type=Path)
    train_parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.json"))
    train_parser.add_argument("--model-config", type=Path, default=Path("configs/model/base.yaml"))
    train_parser.add_argument("--train-config", type=Path, default=Path("configs/train/ppo.yaml"))
    train_parser.add_argument("--init-checkpoint", type=Path, default=None)
    train_parser.add_argument("--init-manifest", type=Path, default=None)
    train_parser.add_argument("--scenario", action="append", default=[])
    train_parser.add_argument("--device", default=None)
    train_parser.add_argument("--no-curriculum", action="store_true")
    train_parser.add_argument("--bundle", type=Path, default=None, help="Optional single-file bundle output, e.g. artifacts/os.tos")

    eval_parser = subparsers.add_parser("eval", help="Evaluate a baseline or checkpoint policy")
    eval_parser.add_argument("--checkpoint", type=Path, default=None)
    eval_parser.add_argument("--manifest", type=Path, default=None)
    eval_parser.add_argument("--baseline", choices=("scripted", "greedy", "random"), default=None)
    eval_parser.add_argument("--scenario", action="append", default=[])
    eval_parser.add_argument("--include-holdout", action="store_true")
    eval_parser.add_argument("--episodes-per-scenario", type=int, default=1)
    eval_parser.add_argument("--device", default="cpu")

    ui_parser = subparsers.add_parser("ui", help="Launch the web terminal from a checkpoint or single-file bundle")
    ui_parser.add_argument("checkpoint", type=Path)
    ui_parser.add_argument("--manifest", type=Path, default=None)
    ui_parser.add_argument("--scenario", type=Path, default=Path("configs/scenarios/boot_easy.yaml"))
    ui_parser.add_argument("--device", default="cpu")
    ui_parser.add_argument("--assistant-model", default=None)
    ui_parser.add_argument("--assistant-profile", default=None)
    ui_parser.add_argument("--assistant-provider", choices=("transformers",), default="transformers")
    ui_parser.add_argument("--assistant-device", default=None)
    ui_parser.add_argument("--assistant-max-new-tokens", type=int, default=None)
    ui_parser.add_argument("--no-assistant", action="store_true")
    ui_parser.add_argument("--host", default="127.0.0.1")
    ui_parser.add_argument("--port", type=int, default=8080)

    return parser


def _scenario_paths(user_paths: list[str], include_holdout: bool = False) -> list[str]:
    if user_paths:
        return user_paths
    scenario_paths = list(DEFAULT_TRAIN_SCENARIOS)
    if include_holdout:
        scenario_paths.extend(DEFAULT_HOLDOUT_SCENARIOS)
    return scenario_paths


def _load_tokenizer_from_config(model_config_path: Path) -> tuple[DecoderModel, ByteActionTokenizer]:
    config = load_model_config(model_config_path)
    model = DecoderModel(config)
    tokenizer = ByteActionTokenizer(config, ACTION_NAMES)
    return model, tokenizer


def command_boot(args: argparse.Namespace) -> int:
    scenario = load_scenario_config(args.scenario)
    assistant = _build_assistant(args)
    return run_boot_session(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        scenario=scenario,
        device=args.device,
        auto_steps=args.auto,
        interactive=not args.non_interactive,
        assistant=assistant,
    )


def command_export(args: argparse.Namespace) -> int:
    model, tokenizer = _load_tokenizer_from_config(args.model_config)
    set_seed(args.seed)
    extra_metadata: dict[str, object] = {"preset": args.preset}
    if args.preset == "heuristic":
        scenario_paths = _scenario_paths(args.scenario)
        scenarios = load_scenarios(tuple(scenario_paths))
        history = train_behavior_cloning(
            model,
            tokenizer,
            build_behavior_cloning_dataset(
                scenarios,
                tokenizer,
                episodes_per_scenario=args.episodes_per_scenario,
            ),
            device=args.device,
            epochs=args.epochs,
        )
        extra_metadata["behavior_cloning_history"] = history
    save_checkpoint_bundle(
        model,
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        bundle_path=args.bundle,
        action_names=ACTION_NAMES,
        extra_metadata=extra_metadata,
    )
    result = {"checkpoint": str(args.checkpoint), "manifest": str(args.manifest), **extra_metadata}
    if args.bundle is not None:
        result["bundle"] = str(args.bundle)
    print(json.dumps(result, indent=2))
    return 0


def command_bundle(args: argparse.Namespace) -> int:
    manifest_path = args.manifest or default_manifest_path(args.checkpoint)
    output_path = bundle_artifact_files(
        checkpoint_path=args.checkpoint,
        manifest_path=manifest_path,
        bundle_path=args.output,
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(manifest_path),
        "bundle": str(output_path),
    }
    print(json.dumps(result, indent=2))
    return 0


def command_iso(args: argparse.Namespace) -> int:
    from transformer_os.runtime.iso import create_iso_artifact

    if args.manifest is None and args.artifact.is_file() and zipfile.is_zipfile(args.artifact):
        output_path = create_iso_artifact(args.artifact, args.output, volume_id=args.volume_id)
        result = {
            "bundle": str(args.artifact),
            "iso": str(output_path),
        }
        print(json.dumps(result, indent=2))
        return 0

    manifest_path = args.manifest or default_manifest_path(args.artifact)
    with tempfile.TemporaryDirectory() as tmp_dir:
        temporary_bundle = Path(tmp_dir) / "os.tos"
        bundle_artifact_files(
            checkpoint_path=args.artifact,
            manifest_path=manifest_path,
            bundle_path=temporary_bundle,
        )
        output_path = create_iso_artifact(temporary_bundle, args.output, volume_id=args.volume_id)
    result = {
        "checkpoint": str(args.artifact),
        "manifest": str(manifest_path),
        "iso": str(output_path),
    }
    print(json.dumps(result, indent=2))
    return 0


def command_vmiso(args: argparse.Namespace) -> int:
    output_path = build_vm_iso(
        artifact_path=args.artifact,
        output_path=args.output,
        manifest_path=args.manifest,
        assistant_model=args.assistant_model,
        assistant_profile=args.assistant_profile,
        scenario_path=args.scenario,
        kernel_path=args.kernel,
        volume_id=args.volume_id,
    )
    result = {
        "artifact": str(args.artifact),
        "manifest": str(args.manifest) if args.manifest is not None else None,
        "vm_iso": str(output_path),
        "assistant_model": args.assistant_model,
        "assistant_profile": args.assistant_profile,
        "scenario": str(args.scenario),
    }
    print(json.dumps(result, indent=2))
    return 0


def command_vmrun(args: argparse.Namespace) -> int:
    return run_vm_iso(
        VmRunConfig(
            iso_path=args.iso,
            memory_mb=args.memory,
            cpus=args.cpus,
            timeout_seconds=args.timeout_seconds,
            ovmf_code_path=args.ovmf_code,
            ovmf_vars_path=args.ovmf_vars,
            qemu_binary=args.qemu_binary,
            extra_args=tuple(args.qemu_arg),
        )
    )


def command_train(args: argparse.Namespace) -> int:
    if args.init_checkpoint is not None:
        model, manifest = load_checkpoint_bundle(
            args.init_checkpoint,
            manifest_path=args.init_manifest,
            device=args.device or "cpu",
        )
        tokenizer = ByteActionTokenizer(model.config, tuple(manifest["action_names"]))
    else:
        model, tokenizer = _load_tokenizer_from_config(args.model_config)
    ppo_config = PPOConfig.from_dict(json.loads(Path(args.train_config).read_text(encoding="utf-8"))) if args.train_config.suffix == ".json" else None
    if ppo_config is None:
        from transformer_os.train.ppo import load_ppo_config

        ppo_config = load_ppo_config(str(args.train_config))
    if args.device is not None:
        ppo_config.device = args.device
    scenario_paths = _scenario_paths(args.scenario)
    scenarios = load_scenarios(tuple(scenario_paths))
    if args.no_curriculum:
        curriculum = None
    elif args.scenario:
        curriculum = CurriculumScheduler.from_paths(tuple(scenario_paths))
    else:
        curriculum = CurriculumScheduler.default()
    validation_scenarios = None if curriculum is None else curriculum.validation_scenarios
    holdout_scenarios = None if curriculum is None else curriculum.holdout_scenarios
    history = train_ppo(
        model,
        tokenizer,
        scenarios=scenarios,
        config=ppo_config,
        device=ppo_config.device,
        curriculum=curriculum,
        validation_scenarios=validation_scenarios,
        holdout_scenarios=holdout_scenarios,
    )
    save_checkpoint_bundle(
        model,
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        bundle_path=args.bundle,
        action_names=ACTION_NAMES,
        extra_metadata={"ppo_history": history},
    )
    result = {"checkpoint": str(args.checkpoint), "manifest": str(args.manifest), "history": history[-3:]}
    if args.bundle is not None:
        result["bundle"] = str(args.bundle)
    print(json.dumps(result, indent=2))
    return 0


def command_eval(args: argparse.Namespace) -> int:
    scenario_paths = _scenario_paths(args.scenario, include_holdout=args.include_holdout)
    scenarios = load_scenarios(tuple(scenario_paths))
    if args.checkpoint is not None:
        model, manifest = load_checkpoint_bundle(args.checkpoint, manifest_path=args.manifest, device=args.device)
        tokenizer = ByteActionTokenizer(model.config, tuple(manifest["action_names"]))
        policy = model_policy(model, tokenizer, device=args.device, greedy=True)
        policy_name = str(args.checkpoint)
    elif args.baseline == "scripted":
        policy = scripted_policy
        policy_name = "scripted"
    elif args.baseline == "greedy":
        policy = greedy_policy
        policy_name = "greedy"
    else:
        policy = random_policy_factory(seed=7)
        policy_name = "random"

    episodes, summary = evaluate_policy(
        policy,
        scenarios=scenarios,
        episodes_per_scenario=args.episodes_per_scenario,
    )
    print(
        json.dumps(
            {
                "policy": policy_name,
                "summary": summary,
                "episodes": [episode.to_dict() for episode in episodes],
            },
            indent=2,
        )
    )
    return 0


def command_ui(args: argparse.Namespace) -> int:
    try:
        from transformer_os.web.app import create_app
    except ImportError as exc:
        print(f"Web UI requires optional dependency 'flask'. Install with: python -m pip install -e \".[ui]\"")
        raise SystemExit(1) from exc

    scenario = load_scenario_config(args.scenario)
    assistant = _build_assistant(args)
    app = create_app(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        scenario=scenario,
        device=args.device,
        assistant=assistant,
    )
    print(f"Transformer OS web terminal: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


def _run_launch_target(args: argparse.Namespace, artifact_path: Path, manifest_path: Path | None) -> int:
    if args.mode == "boot":
        scenario = load_scenario_config(args.scenario)
        assistant = _build_assistant(args)
        return run_boot_session(
            checkpoint_path=artifact_path,
            manifest_path=manifest_path,
            scenario=scenario,
            device=args.device,
            auto_steps=args.auto,
            interactive=not args.non_interactive,
            assistant=assistant,
        )

    try:
        from transformer_os.web.app import create_app
    except ImportError as exc:
        print(f"Web UI requires optional dependency 'flask'. Install with: python -m pip install -e \".[ui]\"")
        raise SystemExit(1) from exc

    scenario = load_scenario_config(args.scenario)
    assistant = _build_assistant(args)
    app = create_app(
        checkpoint_path=artifact_path,
        manifest_path=manifest_path,
        scenario=scenario,
        device=args.device,
        assistant=assistant,
    )
    print(f"Transformer OS web terminal: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


def command_launch(args: argparse.Namespace) -> int:
    artifact_path = args.artifact
    manifest_path = args.manifest
    if artifact_path.suffix.lower() == ".iso":
        from transformer_os.runtime.iso import extract_bundle_from_iso

        with tempfile.TemporaryDirectory() as tmp_dir:
            extracted_bundle = extract_bundle_from_iso(artifact_path, Path(tmp_dir) / "os.tos")
            return _run_launch_target(args, extracted_bundle, None)
    return _run_launch_target(args, artifact_path, manifest_path)


def _build_assistant(args: argparse.Namespace) -> AssistantSidecar | None:
    if args.no_assistant:
        return None
    if args.assistant_model is None and args.assistant_profile is None:
        return None
    profile = None
    if args.assistant_profile is not None:
        profile = get_assistant_profile(args.assistant_profile)
    model_name_or_path = args.assistant_model or (profile.model_name_or_path if profile is not None else None)
    provider_name = args.assistant_provider if args.assistant_model is not None else (
        profile.provider if profile is not None else args.assistant_provider
    )
    max_new_tokens = args.assistant_max_new_tokens if args.assistant_max_new_tokens is not None else (
        profile.max_new_tokens if profile is not None else 128
    )
    provider = create_assistant_provider(
        provider_name=provider_name,
        model_name_or_path=model_name_or_path,
        device=args.assistant_device or args.device,
        max_new_tokens=max_new_tokens,
    )
    return AssistantSidecar(provider)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "boot":
        return command_boot(args)
    if args.command == "export":
        return command_export(args)
    if args.command == "bundle":
        return command_bundle(args)
    if args.command == "iso":
        return command_iso(args)
    if args.command == "launch":
        return command_launch(args)
    if args.command == "vmiso":
        return command_vmiso(args)
    if args.command == "vmrun":
        return command_vmrun(args)
    if args.command == "train":
        return command_train(args)
    if args.command == "eval":
        return command_eval(args)
    if args.command == "ui":
        return command_ui(args)
    raise ValueError(f"Unsupported command: {args.command}")
