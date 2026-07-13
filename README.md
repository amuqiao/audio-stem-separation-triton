# audio-stem-separation-triton

本文说明这个仓库如何维护 `htdemucs-ft` 的 Triton model repository，以及如何在本地或开发服务器验证模型服务启动。

## 先理解这件事

这个仓库不是 FastAPI Job 服务，也不提供“上传一段音频然后返回 4 个 WAV”的业务 API。它只负责把 4 个固定 segment 的 ONNX expert 模型整理成 Triton Inference Server 能加载的目录：

```text
models/
  htdemucs_ft_drums/
  htdemucs_ft_bass/
  htdemucs_ft_other/
  htdemucs_ft_vocals/
```

完整业务链路仍由 FastAPI Job 服务负责：

```text
FastAPI Job 服务
  下载/校验 WAV
  切 7.8s segment
  调 Triton 四个 expert
  取 target row 并 overlap-add
  写回 OSS 和更新 Job 状态
```

本仓库只负责中间的 “Triton 四个 expert”。

## 模型合同

每个 Triton 模型只接收一个固定长度 segment：

```text
input  mix    TYPE_FP32 [1, 2, 343980]
output stems  TYPE_FP32 [1, 4, 2, 343980]
```

输入代表 `44100Hz`、双声道、`343980` samples，约 `7.8s`。

FastAPI 调用方按模型取对应输出行：

| Triton 模型 | 输出行 |
|---|---:|
| `htdemucs_ft_drums` | `stems[0, 0]` |
| `htdemucs_ft_bass` | `stems[0, 1]` |
| `htdemucs_ft_other` | `stems[0, 2]` |
| `htdemucs_ft_vocals` | `stems[0, 3]` |

## 常用入口

推荐使用统一脚本入口：

```bash
./scripts/models.sh verify
./scripts/triton.sh start gpu --dry-run
./scripts/remote.sh --help
./scripts/verify.sh check
```

本地遥控开发服务器常用命令：

```bash
./scripts/remote.sh sync --host wangqiao@47.94.108.140 --dir /data/wangqiao/audio-stem-separation-triton --delete
./scripts/remote.sh verify --host wangqiao@47.94.108.140 --dir /data/wangqiao/audio-stem-separation-triton
./scripts/remote.sh start --host wangqiao@47.94.108.140 --dir /data/wangqiao/audio-stem-separation-triton --mode gpu
./scripts/remote.sh ready --host wangqiao@47.94.108.140 --url http://127.0.0.1:8000
./scripts/remote.sh tunnel --host wangqiao@47.94.108.140 --local-port 18000 --remote-port 8000
```

完整文档见：

```text
docs/README.md
docs/deployment.md
docs/current/repository-and-scripts.md
docs/contracts/triton-model-repository.md
docs/plans/multi-model-template.md
```

## 准备模型文件

真实 ONNX 文件很大，已被 `.gitignore` 忽略。先从 FastAPI 项目的本地 `.data` 复制：

```bash
./scripts/models.sh prepare --source ../fastapi-best-ai-architecture/.data/models/htdemucs-ft
```

如果你的 FastAPI 仓库不在同级目录，把参数换成实际 `htdemucs-ft` 模型目录即可。

复制关系：

```text
htdemucs_ft_drums.onnx  -> models/htdemucs_ft_drums/1/model.onnx
htdemucs_ft_bass.onnx   -> models/htdemucs_ft_bass/1/model.onnx
htdemucs_ft_other.onnx  -> models/htdemucs_ft_other/1/model.onnx
htdemucs_ft_vocals.onnx -> models/htdemucs_ft_vocals/1/model.onnx
```

校验正式 `models/`：

```bash
./scripts/models.sh verify
```

默认会校验：

```text
models/ 是标准 Triton model repository
instance_group.kind 是 KIND_GPU
input/output shape 与模型合同一致
model.onnx sha256 匹配 manifest
```

仅检查目录骨架、不要求真实 ONNX 时：

```bash
./scripts/models.sh verify --allow-placeholders
```

## 本地启动 Triton

本地 CPU 验证：

```bash
./scripts/triton.sh start cpu
```

这个脚本会从正式 `models/` 渲染出 `.run/models-cpu/`，把渲染副本里的 `instance_group.kind` 改成 `KIND_CPU`，再用 Docker 启动 Triton。正式 `models/` 不会被修改。

默认镜像是 NVIDIA 官方 `nvcr.io/nvidia/tritonserver:24.12-py3`。国内网络通常应先把这个镜像同步到你们自己的阿里云 ACR，再显式传入：

```bash
./scripts/triton.sh start cpu --image m.daocloud.io/nvcr.io/nvidia/tritonserver:24.12-py3
```

上面这个代理镜像适合本地验证。团队或生产环境建议使用你们自己同步到阿里云 ACR 的镜像：

```bash
./scripts/triton.sh start cpu --image registry.cn-hangzhou.aliyuncs.com/<namespace>/tritonserver:24.12-py3
```

通用 Docker Hub 镜像源通常不能代理 `nvcr.io`；不要在国内网络下无意触发默认镜像拉取。

GPU Linux 验证：

```bash
./scripts/triton.sh start gpu
```

在开发服务器上管理本机 Triton 服务：

```bash
./scripts/triton.sh start gpu --detach
./scripts/triton.sh ready --url http://127.0.0.1:8000
./scripts/triton.sh logs --name audio-stem-triton --tail 200
./scripts/triton.sh stop --name audio-stem-triton
```

`ready` 会打印 HTTP 状态码，只有 `200` 返回成功。

统一入口支持 dry-run：

```bash
./scripts/triton.sh start cpu --dry-run
./scripts/triton.sh start gpu --dry-run
```

`.run/` 是本地临时产物，已被 Git 忽略，不要提交，也不要上传到 OSS。

默认端口只绑定 `127.0.0.1`：

```text
8000 HTTP
8001 gRPC
8002 metrics
```

端口被占用时可以覆盖：

```bash
./scripts/triton.sh start cpu --http-port 8101 --grpc-port 18001 --metrics-port 18002
```

如果主机已经安装 `tritonserver`，并且该主机具备 GPU 能力，也可以直接运行正式 GPU repository：

```bash
tritonserver --model-repository=/Users/admin/Code/audio-stem-separation-triton/models
```

## 部署到阿里云

上传正式 `models/` 到 OSS，然后让 PAI-EAS Triton 部署加载这个 OSS 路径。不要上传 `.run/`。

详细步骤见 [docs/deployment.md](docs/deployment.md)。
