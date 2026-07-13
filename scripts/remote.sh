#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"

usage() {
  cat >&2 <<'EOF'
用法：
  scripts/remote.sh sync --host USER@HOST --dir REMOTE_DIR [--local-dir DIR] [--follow-links] [--delete]
  scripts/remote.sh verify --host USER@HOST --dir REMOTE_DIR [--manifest PATH]
  scripts/remote.sh start --host USER@HOST --dir REMOTE_DIR --mode cpu|gpu [options]
  scripts/remote.sh ready --host USER@HOST [--dir REMOTE_DIR] [--url URL]
  scripts/remote.sh logs --host USER@HOST [--dir REMOTE_DIR] [--name CONTAINER] [--tail N]
  scripts/remote.sh stop --host USER@HOST [--dir REMOTE_DIR] [--name CONTAINER]
  scripts/remote.sh tunnel --host USER@HOST [--local-port PORT] [--remote-host HOST] [--remote-port PORT] [--dry-run]
  scripts/remote.sh -h|--help

职责：
  从本地遥控开发服务器上的 audio-stem-separation-triton：
  同步仓库、校验远端 models/、启动/检查/查看/停止远端 Triton，并建立 SSH 隧道。

start 选项：
  --mode cpu|gpu             必填，远端 Triton 启动模式
  --image IMAGE              Triton 镜像
  --manifest PATH            远端 manifest 路径，默认由远端 triton.sh 决定
  --repository PATH          远端 model repository 路径
  --bind HOST                远端绑定地址，默认由远端 triton.sh 使用 127.0.0.1
  --http-port PORT           远端 HTTP 端口
  --grpc-port PORT           远端 gRPC 端口
  --metrics-port PORT        远端 metrics 端口
  --gpu-device DEVICE        远端 GPU 设备，例如 0
  --name CONTAINER           远端容器名，默认 audio-stem-triton
  --dry-run                  只打印 ssh 命令，不执行

示例：
  scripts/remote.sh sync --host wangqiao@47.94.108.140 --dir /data/wangqiao/audio-stem-separation-triton
  scripts/remote.sh sync --host wangqiao@47.94.108.140 --dir /data/wangqiao/audio-stem-separation-triton --delete
  scripts/remote.sh verify --host wangqiao@47.94.108.140 --dir /data/wangqiao/audio-stem-separation-triton
  scripts/remote.sh start --host wangqiao@47.94.108.140 --dir /data/wangqiao/audio-stem-separation-triton --mode gpu --image nvcr.io/nvidia/tritonserver:24.12-py3
  scripts/remote.sh ready --host wangqiao@47.94.108.140 --url http://127.0.0.1:8000
  scripts/remote.sh logs --host wangqiao@47.94.108.140 --name audio-stem-triton --tail 200
  scripts/remote.sh stop --host wangqiao@47.94.108.140 --name audio-stem-triton
  scripts/remote.sh tunnel --host wangqiao@47.94.108.140 --local-port 18000 --remote-port 8000
EOF
}

quote_cmd() {
  local out=""
  local part
  for part in "$@"; do
    if [[ -n "$out" ]]; then
      out+=" "
    fi
    out+="$(printf '%q' "$part")"
  done
  printf '%s\n' "$out"
}

remote_cd_cmd() {
  local dir="$1"
  shift
  printf 'cd %q && %s\n' "$dir" "$(quote_cmd "$@")"
}

remote_ready_cmd() {
  local endpoint="${1%/}/v2/health/ready"
  printf 'code=$(curl -s -o /dev/null -w "%%{http_code}" %q || true); [ -n "$code" ] || code=000; printf "%%s\\n" "$code"; [ "$code" = 200 ]\n' "$endpoint"
}

parse_host_dir_args() {
  host=""
  remote_dir=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --host)
        [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--host requires a value" usage
        host="$2"
        shift 2
        ;;
      --dir)
        [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--dir requires a value" usage
        remote_dir="$2"
        shift 2
        ;;
      *)
        break
        ;;
    esac
  done
  [[ -n "$host" ]] || usage_error "--host is required" usage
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
  sync)
    host=""
    remote_dir=""
    local_dir="$ROOT_DIR"
    follow_links=false
    delete_remote=false
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --host)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--host requires a value" usage
          host="$2"
          shift 2
          ;;
        --dir)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--dir requires a value" usage
          remote_dir="$2"
          shift 2
          ;;
        --local-dir)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--local-dir requires a value" usage
          local_dir="$2"
          shift 2
          ;;
        --follow-links)
          follow_links=true
          shift
          ;;
        --delete)
          delete_remote=true
          shift
          ;;
        -h|--help)
          usage
          exit 0
          ;;
        *)
          usage_error "unknown sync option: $1" usage
          ;;
      esac
    done
    [[ -n "$host" ]] || usage_error "--host is required" usage
    [[ -n "$remote_dir" ]] || usage_error "--dir is required" usage
    require_cmd ssh
    require_cmd rsync
    local_dir="$(abs_path "$local_dir")"
    [[ -d "$local_dir" ]] || die "local dir not found: $local_dir"

    ssh "$host" "mkdir -p $(printf '%q' "$remote_dir")"
    rsync_args=(-avh --progress)
    if [[ "$follow_links" == true ]]; then
      rsync_args+=(-L)
    fi
    if [[ "$delete_remote" == true ]]; then
      rsync_args+=(--delete)
    fi
    rsync_args+=(
      --exclude ".git/"
      --exclude ".run/"
      --exclude ".data/"
      --exclude "__pycache__/"
      --exclude ".DS_Store"
      "${local_dir%/}/"
      "${host}:${remote_dir%/}/"
    )
    print_command rsync "${rsync_args[@]}"
    exec rsync "${rsync_args[@]}"
    ;;
  verify)
    host=""
    remote_dir=""
    manifest=""
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --host)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--host requires a value" usage
          host="$2"
          shift 2
          ;;
        --dir)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--dir requires a value" usage
          remote_dir="$2"
          shift 2
          ;;
        --manifest)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--manifest requires a value" usage
          manifest="$2"
          shift 2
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
    [[ -n "$host" ]] || usage_error "--host is required" usage
    [[ -n "$remote_dir" ]] || usage_error "--dir is required" usage
    require_cmd ssh
    remote_args=(./scripts/models.sh verify)
    if [[ -n "$manifest" ]]; then
      remote_args+=(--manifest "$manifest")
    fi
    exec ssh "$host" "$(remote_cd_cmd "$remote_dir" "${remote_args[@]}")"
    ;;
  start)
    host=""
    remote_dir=""
    mode=""
    dry_run=false
    remote_args=(./scripts/triton.sh start)
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --host)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--host requires a value" usage
          host="$2"
          shift 2
          ;;
        --dir)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--dir requires a value" usage
          remote_dir="$2"
          shift 2
          ;;
        --mode)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--mode requires a value" usage
          mode="$2"
          shift 2
          ;;
        --image|--manifest|--repository|--bind|--http-port|--grpc-port|--metrics-port|--gpu-device|--name)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "$1 requires a value" usage
          remote_args+=("$1" "$2")
          shift 2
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
    [[ -n "$host" ]] || usage_error "--host is required" usage
    [[ -n "$remote_dir" ]] || usage_error "--dir is required" usage
    case "$mode" in
      cpu|gpu) ;;
      "") usage_error "--mode is required" usage ;;
      *) usage_error "--mode must be cpu or gpu" usage ;;
    esac
    require_cmd ssh
    remote_args=("${remote_args[0]}" "${remote_args[1]}" "$mode" --detach "${remote_args[@]:2}")
    ssh_args=(ssh "$host" "$(remote_cd_cmd "$remote_dir" "${remote_args[@]}")")
    print_command "${ssh_args[@]}"
    if [[ "$dry_run" == true ]]; then
      exit 0
    fi
    exec "${ssh_args[@]}"
    ;;
  ready)
    host=""
    remote_dir=""
    url="http://127.0.0.1:8000"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --host)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--host requires a value" usage
          host="$2"
          shift 2
          ;;
        --dir)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--dir requires a value" usage
          remote_dir="$2"
          shift 2
          ;;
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
    [[ -n "$host" ]] || usage_error "--host is required" usage
    require_cmd ssh
	    if [[ -n "$remote_dir" ]]; then
	      exec ssh "$host" "$(remote_cd_cmd "$remote_dir" ./scripts/triton.sh ready --url "$url")"
	    fi
	    exec ssh "$host" "$(remote_ready_cmd "$url")"
	    ;;
  logs)
    host=""
    remote_dir=""
    name="audio-stem-triton"
    tail_lines="200"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --host)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--host requires a value" usage
          host="$2"
          shift 2
          ;;
        --dir)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--dir requires a value" usage
          remote_dir="$2"
          shift 2
          ;;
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
    [[ -n "$host" ]] || usage_error "--host is required" usage
    require_cmd ssh
    if [[ -n "$remote_dir" ]]; then
      exec ssh "$host" "$(remote_cd_cmd "$remote_dir" ./scripts/triton.sh logs --name "$name" --tail "$tail_lines")"
    fi
    exec ssh "$host" "$(quote_cmd docker logs --tail "$tail_lines" "$name")"
    ;;
  stop)
    host=""
    remote_dir=""
    name="audio-stem-triton"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --host)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--host requires a value" usage
          host="$2"
          shift 2
          ;;
        --dir)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--dir requires a value" usage
          remote_dir="$2"
          shift 2
          ;;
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
    [[ -n "$host" ]] || usage_error "--host is required" usage
    require_cmd ssh
    if [[ -n "$remote_dir" ]]; then
      exec ssh "$host" "$(remote_cd_cmd "$remote_dir" ./scripts/triton.sh stop --name "$name")"
    fi
    exec ssh "$host" "$(quote_cmd docker rm -f "$name")"
    ;;
  tunnel)
    host=""
    local_port="18000"
    remote_host="127.0.0.1"
    remote_port="8000"
    dry_run=false
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --host)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--host requires a value" usage
          host="$2"
          shift 2
          ;;
        --local-port)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--local-port requires a value" usage
          local_port="$2"
          shift 2
          ;;
        --remote-host)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--remote-host requires a value" usage
          remote_host="$2"
          shift 2
          ;;
        --remote-port)
          [[ $# -ge 2 && -n "${2:-}" ]] || usage_error "--remote-port requires a value" usage
          remote_port="$2"
          shift 2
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
          usage_error "unknown tunnel option: $1" usage
          ;;
      esac
    done
    [[ -n "$host" ]] || usage_error "--host is required" usage
    require_cmd ssh
    ssh_args=(ssh -o ExitOnForwardFailure=yes -N -L "${local_port}:${remote_host}:${remote_port}" "$host")
    print_command "${ssh_args[@]}"
    if [[ "$dry_run" == true ]]; then
      exit 0
    fi
    exec "${ssh_args[@]}"
    ;;
  *)
    usage_error "unknown command: $cmd" usage
    ;;
esac
