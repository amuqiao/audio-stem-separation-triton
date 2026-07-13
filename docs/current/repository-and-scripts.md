# 当前仓库与脚本说明

## Purpose

本文记录 `audio-stem-separation-triton` 当前已经实现的仓库职责、运行路径和脚本入口。

## Current Behavior

本仓库维护一份标准 Triton model repository：

```text
models/
  htdemucs_ft_drums/
    config.pbtxt
    1/model.onnx
  htdemucs_ft_bass/
    config.pbtxt
    1/model.onnx
  htdemucs_ft_other/
    config.pbtxt
    1/model.onnx
  htdemucs_ft_vocals/
    config.pbtxt
    1/model.onnx
```

当前 model set/profile 是 `manifests/htdemucs-ft.yaml`。它是脚本校验和模型导入的事实源，包含：

- Triton 模型名。
- 源 ONNX 文件名。
- 目标 `models/.../1/model.onnx` 路径。
- 输入输出 tensor 名称、dtype 和固定 shape。
- 每个 `model.onnx` 的 sha256。
- FastAPI 消费方使用的 `target_row`。

当前 `scripts/lib/manifest.py` 使用无外部依赖的轻量 parser，只支持本仓库 manifest 使用的简单 YAML 子集：缩进映射、字符串、数字和 inline list。

## Script Boundaries

| 入口 | 当前职责 |
| --- | --- |
| `scripts/models.sh` | 准备、校验、渲染 model repository |
| `scripts/triton.sh` | 用 Docker 启动/检查/查看/停止 Triton |
| `scripts/remote.sh` | 从本地同步仓库到开发服务器，并远程控制 Triton start/ready/logs/stop/tunnel |
| `scripts/verify.sh` | 当前仓库最小可重复校验 |

`scripts/` 是开发者和运维工具箱，不是 Triton 标准 model repository 的组成部分。Triton 镜像运行时只需要挂载 `models/`。

## Runtime Path

```text
scripts/models.sh prepare
  -> scripts/lib/manifest.py prepare
  -> models/<triton_model>/1/model.onnx

scripts/models.sh verify
  -> scripts/lib/manifest.py verify
  -> 校验 models/ 或 .run/models-*

scripts/triton.sh start gpu
  -> scripts/models.sh render --manifest manifests/htdemucs-ft.yaml gpu
  -> .run/models-gpu
  -> docker run ... tritonserver --model-repository=/models

scripts/remote.sh start --mode gpu
  -> ssh <host> 'cd <remote_dir> && ./scripts/triton.sh start gpu --detach ...'
  -> 远端 docker run -d ... tritonserver --model-repository=/models

scripts/remote.sh tunnel
  -> ssh -N -L <local_port>:127.0.0.1:<remote_port> <host>
  -> 本地 FastAPI 可通过 127.0.0.1:<local_port> 访问远端 Triton
```

## Defaults

| 配置 | 默认值 |
| --- | --- |
| Manifest | `manifests/htdemucs-ft.yaml` |
| Triton image | `nvcr.io/nvidia/tritonserver:24.12-py3` |
| Bind host | `127.0.0.1` |
| HTTP port | `8000` |
| gRPC port | `8001` |
| Metrics port | `8002` |
| Container name | `audio-stem-triton` |

公网暴露必须显式传入 `--bind 0.0.0.0`。Triton 本身没有内置业务鉴权，不应默认暴露到公网。

## Verification

当前最小校验命令：

```bash
./scripts/verify.sh check
```

它会校验正式 `models/` 合同，渲染并校验 CPU/GPU `.run/models-*`，再对 CPU/GPU Triton 启动命令做 dry-run。
