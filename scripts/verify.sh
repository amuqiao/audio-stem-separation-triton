#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"

usage() {
  cat >&2 <<'EOF'
用法：
  scripts/verify.sh check
  scripts/verify.sh -h|--help

check 会执行当前仓库的最小可重复校验：
  1. 正式 models/ 合同校验
  2. CPU model repository 渲染和校验
  3. GPU model repository 渲染和校验
  4. 新 scripts 入口 help smoke
EOF
}

cmd="${1:-}"
case "$cmd" in
  -h|--help)
    usage
    exit 0
    ;;
  check)
    ;;
  "")
    usage
    exit 2
    ;;
  *)
    usage_error "unknown command: $cmd" usage
    ;;
esac

"${ROOT_DIR}/scripts/models.sh" verify --manifest "${ROOT_DIR}/manifests/htdemucs-ft.yaml"
"${ROOT_DIR}/scripts/models.sh" render --manifest "${ROOT_DIR}/manifests/htdemucs-ft.yaml" cpu >/dev/null
"${ROOT_DIR}/scripts/models.sh" verify --manifest "${ROOT_DIR}/manifests/htdemucs-ft.yaml" --repository "${ROOT_DIR}/.run/models-cpu" --expected-kind KIND_CPU >/dev/null
"${ROOT_DIR}/scripts/models.sh" render --manifest "${ROOT_DIR}/manifests/htdemucs-ft.yaml" gpu >/dev/null
"${ROOT_DIR}/scripts/models.sh" verify --manifest "${ROOT_DIR}/manifests/htdemucs-ft.yaml" --repository "${ROOT_DIR}/.run/models-gpu" --expected-kind KIND_GPU >/dev/null
"${ROOT_DIR}/scripts/triton.sh" start cpu --dry-run >/dev/null
"${ROOT_DIR}/scripts/triton.sh" start gpu --dry-run >/dev/null
"${ROOT_DIR}/scripts/models.sh" --help >/dev/null 2>&1
"${ROOT_DIR}/scripts/triton.sh" --help >/dev/null 2>&1
"${ROOT_DIR}/scripts/remote.sh" --help >/dev/null 2>&1
printf 'check ok\n'
