#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path
from typing import Any


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?\d+\.\d+", value):
        return float(value)
    return value


def load_manifest(path: Path) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        if ":" not in line:
            raise ValueError(f"invalid manifest line: {raw_line}")
        key, raw_value = line.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        if not stack:
            raise ValueError(f"invalid indentation near: {raw_line}")
        parent = stack[-1][1]
        if raw_value == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(raw_value)
    return root


def _dims_pattern(dims: list[int]) -> str:
    parts = [str(value) for value in dims]
    return r"dims:\s*\[\s*" + r"\s*,\s*".join(parts) + r"\s*\]"


def _relative_target(target_file: str) -> Path:
    target = Path(target_file)
    parts = target.parts
    if parts and parts[0] == "models":
        return Path(*parts[1:])
    return target


def _validate_target_file(*, target_file: str, triton_name: str) -> Path:
    target = Path(target_file)
    parts = target.parts
    expected = "models/<triton_model_name>/<version>/model.onnx"
    if len(parts) != 4 or parts[0] != "models" or parts[1] != triton_name or parts[3] != "model.onnx":
        raise ValueError(f"target_file for {triton_name} must be {expected}, got {target_file}")
    if not parts[2].isdigit():
        raise ValueError(f"target_file version for {triton_name} must be numeric, got {parts[2]}")
    return Path(*parts[1:])


def _model_config_path(repository: Path, triton_name: str) -> Path:
    return repository / triton_name / "config.pbtxt"


def verify_manifest(
    *,
    manifest_path: Path,
    repository: Path,
    expected_kind: str,
    allow_placeholders: bool,
) -> None:
    manifest = load_manifest(manifest_path)
    runtime = manifest["runtime"]
    input_contract = runtime["input"]
    output_contract = runtime["output"]
    models = manifest["models"]

    for stem, spec in models.items():
        triton_name = str(spec["triton_name"])
        config_path = _model_config_path(repository, triton_name)
        target_file = repository / _validate_target_file(target_file=str(spec["target_file"]), triton_name=triton_name)
        version_dir = target_file.parent
        model_dir = version_dir.parent

        if not model_dir.is_dir():
            raise SystemExit(f"missing model dir: {model_dir}")
        if not version_dir.is_dir():
            raise SystemExit(f"missing version dir: {version_dir}")
        if not config_path.is_file():
            raise SystemExit(f"missing config: {config_path}")

        config = config_path.read_text(encoding="utf-8")
        checks = [
            (rf'name:\s*"{re.escape(triton_name)}"', f"invalid name in {config_path}"),
            (r'platform:\s*"onnxruntime_onnx"', f"invalid platform in {config_path}"),
            (r"max_batch_size:\s*0", f"invalid max_batch_size in {config_path}"),
            (rf'name:\s*"{re.escape(str(input_contract["name"]))}"', f"missing input name in {config_path}"),
            (rf'name:\s*"{re.escape(str(output_contract["name"]))}"', f"missing output name in {config_path}"),
            (rf"data_type:\s*{re.escape(str(input_contract['dtype']))}", f"missing input dtype in {config_path}"),
            (rf"data_type:\s*{re.escape(str(output_contract['dtype']))}", f"missing output dtype in {config_path}"),
            (_dims_pattern(input_contract["dims"]), f"missing fixed input dims in {config_path}"),
            (_dims_pattern(output_contract["dims"]), f"missing fixed output dims in {config_path}"),
            (rf"kind:\s*{re.escape(expected_kind)}", f"invalid instance kind in {config_path}; expected {expected_kind}"),
        ]
        for pattern, message in checks:
            if not re.search(pattern, config):
                raise SystemExit(message)
        if "dynamic_batching" in config:
            raise SystemExit(f"dynamic_batching must not be enabled for fixed segment model: {config_path}")

        if not target_file.is_file() or target_file.stat().st_size == 0:
            if allow_placeholders:
                print(f"placeholder ok: {target_file}")
                continue
            raise SystemExit(f"missing model file for {stem}: {target_file}")

        actual = hashlib.sha256(target_file.read_bytes()).hexdigest()
        expected = str(spec["sha256"])
        if actual != expected:
            raise SystemExit(f"sha256 mismatch for {stem}: expected {expected} got {actual}")
        print(f"ok: {triton_name}")


def prepare_models(*, manifest_path: Path, source_dir: Path, root_dir: Path) -> None:
    manifest = load_manifest(manifest_path)
    for stem, spec in manifest["models"].items():
        triton_name = str(spec["triton_name"])
        source_file = source_dir / str(spec["source_file"])
        _validate_target_file(target_file=str(spec["target_file"]), triton_name=triton_name)
        target_file = root_dir / str(spec["target_file"])
        if not source_file.is_file() or source_file.stat().st_size == 0:
            raise SystemExit(f"缺少源模型文件：{source_file}")
        target_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, target_file)
        print(f"copied: {stem} -> {target_file}")


def main() -> int:
    parser = argparse.ArgumentParser(description="audio-stem-separation-triton manifest helper")
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--manifest", required=True)
    verify_parser.add_argument("--repository", required=True)
    verify_parser.add_argument("--expected-kind", choices=["KIND_CPU", "KIND_GPU"], required=True)
    verify_parser.add_argument("--allow-placeholders", action="store_true")

    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--manifest", required=True)
    prepare_parser.add_argument("--source", required=True)
    prepare_parser.add_argument("--root", required=True)

    args = parser.parse_args()
    try:
        if args.command == "verify":
            verify_manifest(
                manifest_path=Path(args.manifest),
                repository=Path(args.repository),
                expected_kind=args.expected_kind,
                allow_placeholders=args.allow_placeholders,
            )
        elif args.command == "prepare":
            prepare_models(
                manifest_path=Path(args.manifest),
                source_dir=Path(args.source),
                root_dir=Path(args.root),
            )
    except (KeyError, TypeError, ValueError) as exc:
        print(f"invalid manifest: {exc}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
