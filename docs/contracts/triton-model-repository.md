# Triton Model Repository 合同

## Purpose

本文记录调用方、部署方和维护脚本可以依赖的稳定合同。实现细节和操作步骤见
[`../current/repository-and-scripts.md`](../current/repository-and-scripts.md) 和
[`../deployment.md`](../deployment.md)。

## Repository Layout

`models/` 必须是标准 Triton model repository：

```text
models/
  <triton_model_name>/
    config.pbtxt
    <version>/model.onnx
```

当前 htdemucs-ft profile 使用 4 个 Triton 模型：

```text
models/htdemucs_ft_drums/config.pbtxt
models/htdemucs_ft_drums/1/model.onnx
models/htdemucs_ft_bass/config.pbtxt
models/htdemucs_ft_bass/1/model.onnx
models/htdemucs_ft_other/config.pbtxt
models/htdemucs_ft_other/1/model.onnx
models/htdemucs_ft_vocals/config.pbtxt
models/htdemucs_ft_vocals/1/model.onnx
```

## Manifest Contract

`manifests/htdemucs-ft.yaml` 是当前 model set/profile 的事实源。脚本依赖这些字段：

```yaml
runtime:
  input:
    name: mix
    dtype: TYPE_FP32
    dims: [1, 2, 343980]
  output:
    name: stems
    dtype: TYPE_FP32
    dims: [1, 4, 2, 343980]
models:
  drums:
    triton_name: htdemucs_ft_drums
    source_file: htdemucs_ft_drums.onnx
    target_file: models/htdemucs_ft_drums/1/model.onnx
    target_row: 0
    sha256: <sha256>
```

## Tensor Contract

每个 Triton 模型接收：

```text
input  mix   TYPE_FP32 [1, 2, 343980]
```

每个 Triton 模型返回：

```text
output stems TYPE_FP32 [1, 4, 2, 343980]
```

`max_batch_size` 必须保持 `0`。当前 ONNX 是固定 shape segment 模型，不启用 `dynamic_batching`。

## Stem Row Contract

FastAPI 消费方按 manifest 中的 `target_row` 读取输出：

| Stem | Triton model | Row |
| --- | --- | ---: |
| `drums` | `htdemucs_ft_drums` | `0` |
| `bass` | `htdemucs_ft_bass` | `1` |
| `other` | `htdemucs_ft_other` | `2` |
| `vocals` | `htdemucs_ft_vocals` | `3` |

## CLI Contract

稳定入口：

```bash
./scripts/models.sh prepare [--manifest PATH] [--source HTDEMUCS_MODEL_DIR]
./scripts/models.sh verify [--manifest PATH] [--repository PATH] [--expected-kind KIND_CPU|KIND_GPU] [--allow-placeholders]
./scripts/models.sh render [--manifest PATH] cpu|gpu

./scripts/triton.sh start cpu|gpu [--manifest PATH] [--image IMAGE] [--repository PATH] [--bind HOST] [--http-port PORT] [--grpc-port PORT] [--metrics-port PORT] [--gpu-device DEVICE] [--name CONTAINER] [--detach] [--dry-run]
./scripts/triton.sh ready [--url URL]
./scripts/triton.sh logs [--name CONTAINER] [--tail N]
./scripts/triton.sh stop [--name CONTAINER]

./scripts/remote.sh sync --host USER@HOST --dir REMOTE_DIR [--local-dir DIR] [--follow-links] [--delete]
./scripts/remote.sh verify --host USER@HOST --dir REMOTE_DIR [--manifest PATH]
./scripts/remote.sh start --host USER@HOST --dir REMOTE_DIR --mode cpu|gpu [--image IMAGE] [--manifest PATH] [--repository PATH] [--bind HOST] [--http-port PORT] [--grpc-port PORT] [--metrics-port PORT] [--gpu-device DEVICE] [--name CONTAINER] [--dry-run]
./scripts/remote.sh ready --host USER@HOST [--dir REMOTE_DIR] [--url URL]
./scripts/remote.sh logs --host USER@HOST [--dir REMOTE_DIR] [--name CONTAINER] [--tail N]
./scripts/remote.sh stop --host USER@HOST [--dir REMOTE_DIR] [--name CONTAINER]
./scripts/remote.sh tunnel --host USER@HOST [--local-port PORT] [--remote-host HOST] [--remote-port PORT] [--dry-run]

./scripts/verify.sh check
```

`scripts/triton.sh start` 默认绑定 `127.0.0.1`。公网暴露必须显式使用 `--bind 0.0.0.0`，并由外部网络、安全组和鉴权策略保护。

`scripts/triton.sh start` 默认在 host 上绑定 HTTP `8000`、gRPC `8001`、metrics
`8002`。即使调用方只使用 HTTP `8000`，这三个 host 端口也必须可用，或通过
`--http-port`、`--grpc-port`、`--metrics-port` 显式改到其它端口。

`scripts/triton.sh ready` 和 `scripts/remote.sh ready` 打印 HTTP 状态码，只有
`200` 返回成功；非 `200` 或连接失败必须返回失败。

## Deployment Contract

Triton 镜像只依赖 `models/`：

```bash
tritonserver --model-repository=/models
```

`scripts/`、`docs/`、`manifests/` 是开发和运维辅助内容。正式 PAI-EAS 或标准 Triton 部署只需要把 `models/` 作为 model repository 挂载给 Triton。
