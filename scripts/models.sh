#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"

DEFAULT_MANIFEST="${ROOT_DIR}/manifests/htdemucs-ft.yaml"
DEFAULT_SOURCE_DIR="$(cd "$ROOT_DIR/.." && pwd)/fastapi-best-ai-architecture/.data/models/htdemucs-ft"

usage() {
  cat >&2 <<'EOF'
用法：
  scripts/models.sh prepare [--manifest PATH] [--source HTDEMUCS_MODEL_DIR]
  scripts/models.sh verify [--manifest PATH] [--repository PATH] [--expected-kind KIND_CPU|KIND_GPU] [--allow-placeholders]
  scripts/models.sh render [--manifest PATH] cpu|gpu
  scripts/models.sh -h|--help

职责：
  管理 Triton model repository 的准备、校验和本地运行副本渲染。

示例：
  scripts/models.sh prepare --source ../fastapi-best-ai-architecture/.data/models/htdemucs-ft
  scripts/models.sh verify
  scripts/models.sh verify --repository .run/models-cpu --expected-kind KIND_CPU
  scripts/models.sh render gpu
EOF
}

cmd="${1:-}"
case "$cmd" in
  -h|--help|"")
    usage
    [[ -n "$cmd" ]] && exit 0 || exit 2
    ;;
esac
shift

case "$cmd" in
  prepare)
    source_dir=""
    manifest="$DEFAULT_MANIFEST"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --manifest)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--manifest requires a value" usage
          manifest="$2"
          shift 2
          ;;
        --source)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--source requires a value" usage
          source_dir="$2"
          shift 2
          ;;
        -h|--help)
          usage
          exit 0
          ;;
        *)
          usage_error "unknown prepare option: $1" usage
          ;;
      esac
    done
    source_dir="${source_dir:-$DEFAULT_SOURCE_DIR}"
    exec "${ROOT_DIR}/scripts/lib/manifest.py" prepare \
      --manifest "$manifest" \
      --source "$source_dir" \
      --root "$ROOT_DIR"
    ;;
  verify)
    manifest="$DEFAULT_MANIFEST"
    repository="${ROOT_DIR}/models"
    expected_kind="KIND_GPU"
    allow_placeholders=false
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --manifest)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "$1 requires a value" usage
          manifest="$2"
          shift 2
          ;;
        --repository)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "$1 requires a value" usage
          repository="$2"
          shift 2
          ;;
        --expected-kind)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "$1 requires a value" usage
          expected_kind="$2"
          shift 2
          ;;
        --allow-placeholders)
          allow_placeholders=true
          shift
          ;;
        -h|--help)
          usage
          exit 0
          ;;
        *)
          usage_error "unknown verify option: $1" usage
          ;;
      esac
    done
    case "$expected_kind" in
      KIND_CPU|KIND_GPU) ;;
      *) usage_error "--expected-kind must be KIND_CPU or KIND_GPU" usage ;;
    esac
    args=(
      "${ROOT_DIR}/scripts/lib/manifest.py"
      verify
      --manifest "$manifest"
      --repository "$repository"
      --expected-kind "$expected_kind"
    )
    if [[ "$allow_placeholders" == true ]]; then
      args+=(--allow-placeholders)
    fi
    exec "${args[@]}"
    ;;
  render)
    manifest="$DEFAULT_MANIFEST"
    mode=""
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --manifest)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--manifest requires a value" usage
          manifest="$2"
          shift 2
          ;;
        cpu|gpu)
          [[ -z "$mode" ]] || usage_error "render accepts only one mode" usage
          mode="$1"
          shift
          ;;
        -h|--help)
          usage
          exit 0
          ;;
        *)
          usage_error "unknown render option: $1" usage
          ;;
      esac
    done
    [[ -n "$mode" ]] || usage_error "render requires mode: cpu or gpu" usage
    case "$mode" in
      cpu)
        target_dir="${ROOT_DIR}/.run/models-cpu"
        instance_kind="KIND_CPU"
        ;;
      gpu)
        target_dir="${ROOT_DIR}/.run/models-gpu"
        instance_kind="KIND_GPU"
        ;;
      *) usage_error "render mode must be cpu or gpu" usage ;;
    esac
    source_dir="${ROOT_DIR}/models"
    run_dir="${ROOT_DIR}/.run"
    tmp_dir="${run_dir}/.${mode}-render.$$"

    [[ -d "$source_dir" ]] || die "missing source model repository: $source_dir"
    "${ROOT_DIR}/scripts/models.sh" verify --manifest "$manifest" --repository "$source_dir" --expected-kind KIND_GPU

    rm -rf "$tmp_dir"
    mkdir -p "$run_dir"
    trap 'rm -rf "$tmp_dir"' EXIT
    cp -R "$source_dir" "$tmp_dir"

    find "$tmp_dir" -name config.pbtxt -type f -print0 | while IFS= read -r -d '' config; do
      tmp="${config}.tmp"
      sed -e 's/kind: KIND_GPU/kind: '"${instance_kind}"'/g' \
          -e 's/kind: KIND_CPU/kind: '"${instance_kind}"'/g' \
          "$config" > "$tmp"
      mv "$tmp" "$config"
    done

    "${ROOT_DIR}/scripts/models.sh" verify --manifest "$manifest" --repository "$tmp_dir" --expected-kind "$instance_kind"
    rm -rf "$target_dir"
    mv "$tmp_dir" "$target_dir"
    trap - EXIT
    printf '已渲染 %s model repository：%s\n' "$mode" "$target_dir"
    ;;
  *)
    usage_error "unknown command: $cmd" usage
    ;;
esac
