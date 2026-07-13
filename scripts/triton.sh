#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"

usage() {
  cat >&2 <<'EOF'
用法：
  scripts/triton.sh start cpu|gpu [options]
  scripts/triton.sh ready [--url URL]
  scripts/triton.sh logs [--name CONTAINER] [--tail N]
  scripts/triton.sh stop [--name CONTAINER]
  scripts/triton.sh -h|--help

start 选项：
  --image IMAGE              Triton 镜像，默认 nvcr.io/nvidia/tritonserver:24.12-py3
  --manifest PATH            渲染默认 repository 时使用的 model set/profile manifest
  --repository PATH          直接挂载指定 model repository；默认渲染 .run/models-cpu|gpu
  --bind HOST                端口绑定地址，默认 127.0.0.1；公网暴露需显式 0.0.0.0
  --http-port PORT           HTTP 端口，默认 8000
  --grpc-port PORT           gRPC 端口，默认 8001
  --metrics-port PORT        metrics 端口，默认 8002
  --gpu-device DEVICE        GPU 模式下指定设备，例如 0；默认 all
  --name CONTAINER           容器名，默认 audio-stem-triton
  --detach                   后台启动；此模式不会加 --rm，便于 logs/stop
  --dry-run                  只打印命令，不启动容器

示例：
  scripts/triton.sh start gpu
  scripts/triton.sh start gpu --image m.daocloud.io/nvcr.io/nvidia/tritonserver:24.12-py3
  scripts/triton.sh start gpu --bind 0.0.0.0 --http-port 8000
  scripts/triton.sh ready --url http://127.0.0.1:8000
  scripts/triton.sh logs --name audio-stem-triton --tail 200
  scripts/triton.sh stop --name audio-stem-triton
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
  start)
    [[ $# -ge 1 ]] || usage_error "start requires mode: cpu or gpu" usage
    mode="$1"
    shift
    case "$mode" in
      cpu|gpu) ;;
      *) usage_error "start mode must be cpu or gpu" usage ;;
    esac

    image="${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:24.12-py3}"
    manifest="${TRITON_MANIFEST:-${ROOT_DIR}/manifests/htdemucs-ft.yaml}"
    repository=""
    bind="${TRITON_BIND:-127.0.0.1}"
    http_port="${TRITON_HTTP_PORT:-8000}"
    grpc_port="${TRITON_GRPC_PORT:-8001}"
    metrics_port="${TRITON_METRICS_PORT:-8002}"
    gpu_device="${TRITON_GPU_DEVICE:-all}"
    name="${TRITON_CONTAINER_NAME:-audio-stem-triton}"
    detach=false
    dry_run=false

    while [[ $# -gt 0 ]]; do
      case "$1" in
        --image)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--image requires a value" usage
          image="$2"
          shift 2
          ;;
        --repository)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--repository requires a value" usage
          repository="$2"
          shift 2
          ;;
        --manifest)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--manifest requires a value" usage
          manifest="$2"
          shift 2
          ;;
        --bind)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--bind requires a value" usage
          bind="$2"
          shift 2
          ;;
        --http-port)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--http-port requires a value" usage
          http_port="$2"
          shift 2
          ;;
        --grpc-port)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--grpc-port requires a value" usage
          grpc_port="$2"
          shift 2
          ;;
        --metrics-port)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--metrics-port requires a value" usage
          metrics_port="$2"
          shift 2
          ;;
        --gpu-device)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--gpu-device requires a value" usage
          gpu_device="$2"
          shift 2
          ;;
        --name)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--name requires a value" usage
          name="$2"
          shift 2
          ;;
        --detach)
          detach=true
          shift
          ;;
        --dry-run)
          dry_run=true
          shift
          ;;
        -h|--help)
          usage
          exit 0
          ;;
        *)
          usage_error "unknown start option: $1" usage
          ;;
      esac
    done

    require_cmd docker

    if [[ -z "$repository" ]]; then
      if [[ "$dry_run" == true ]]; then
        repository="${ROOT_DIR}/.run/models-${mode}"
      else
        "${ROOT_DIR}/scripts/models.sh" render --manifest "$manifest" "$mode"
        repository="${ROOT_DIR}/.run/models-${mode}"
      fi
    fi
    repository="$(abs_path "$repository")"
    case "$mode" in
      cpu) expected_kind="KIND_CPU" ;;
      gpu) expected_kind="KIND_GPU" ;;
    esac
    if [[ "$dry_run" != true || -d "$repository" ]]; then
      [[ -d "$repository" ]] || die "model repository not found: $repository"
      "${ROOT_DIR}/scripts/models.sh" verify \
        --manifest "$manifest" \
        --repository "$repository" \
        --expected-kind "$expected_kind" >/dev/null
    fi

    run_args=(docker run)
    if [[ "$detach" == true ]]; then
      run_args+=(-d --name "$name")
    else
      run_args+=(--rm --name "$name")
    fi
    if [[ "$mode" == "gpu" ]]; then
      if [[ "$gpu_device" == "all" ]]; then
        run_args+=(--gpus all)
      else
        run_args+=(--gpus "device=${gpu_device}")
      fi
    fi
    run_args+=(
      -p "${bind}:${http_port}:8000"
      -p "${bind}:${grpc_port}:8001"
      -p "${bind}:${metrics_port}:8002"
      -v "${repository}:/models:ro"
      "$image"
      tritonserver --model-repository=/models
    )

    print_command "${run_args[@]}"
    if [[ "$dry_run" == true ]]; then
      exit 0
    fi
    exec "${run_args[@]}"
    ;;
	  ready)
	    url="http://127.0.0.1:8000"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --url)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--url requires a value" usage
          url="$2"
          shift 2
          ;;
        -h|--help)
          usage
          exit 0
          ;;
        *)
          usage_error "unknown ready option: $1" usage
          ;;
      esac
	    done
	    require_cmd curl
	    endpoint="${url%/}/v2/health/ready"
	    code="$(curl -s -o /dev/null -w "%{http_code}" "$endpoint" || true)"
	    [[ -n "$code" ]] || code="000"
	    printf '%s\n' "$code"
	    [[ "$code" == "200" ]]
	    ;;
  logs)
    name="${TRITON_CONTAINER_NAME:-audio-stem-triton}"
    tail_lines="${TRITON_LOG_TAIL:-200}"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --name)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--name requires a value" usage
          name="$2"
          shift 2
          ;;
        --tail)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--tail requires a value" usage
          tail_lines="$2"
          shift 2
          ;;
        -h|--help)
          usage
          exit 0
          ;;
        *)
          usage_error "unknown logs option: $1" usage
          ;;
      esac
    done
    require_cmd docker
    exec docker logs --tail "$tail_lines" "$name"
    ;;
  stop)
    name="${TRITON_CONTAINER_NAME:-audio-stem-triton}"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --name)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--name requires a value" usage
          name="$2"
          shift 2
          ;;
        -h|--help)
          usage
          exit 0
          ;;
        *)
          usage_error "unknown stop option: $1" usage
          ;;
      esac
    done
    require_cmd docker
    exec docker rm -f "$name"
    ;;
  *)
    usage_error "unknown command: $cmd" usage
    ;;
esac
