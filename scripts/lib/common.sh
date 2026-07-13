#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf 'scripts/lib/common.sh must be sourced, not executed directly\n' >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

usage_error() {
  printf 'ERROR: %s\n\n' "$1" >&2
  "$2"
  exit 2
}

require_cmd() {
  local cmd="$1"
  command -v "$cmd" >/dev/null 2>&1 || die "missing required command: ${cmd}"
}

print_command() {
  printf '命令：\n'
  printf ' %q' "$@"
  printf '\n'
}

abs_path() {
  local path="$1"
  if [[ -d "$path" ]]; then
    (cd "$path" && pwd)
    return
  fi
  local dir
  dir="$(dirname "$path")"
  local base
  base="$(basename "$path")"
  (cd "$dir" && printf '%s/%s\n' "$(pwd)" "$base")
}
