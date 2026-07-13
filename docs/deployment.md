# 部署与端到端验证

本文是一份可复制执行的操作手册，说明如何把本地
`audio-stem-separation-triton` 上传到开发服务器，启动 Triton 模型服务，
再让本地 `fastapi-best-ai-architecture` 通过 `real-flow.sh` 完成真实闭环验证。

## 先理解这件事

`audio-stem-separation-triton` 不是 FastAPI 服务，也不是业务 API。它维护的是
Triton model repository：

```text
audio-stem-separation-triton/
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

完整调用链是：

```text
本地 fastapi-best-ai-architecture
  ./scripts/real-flow.sh 提交 audio_stem_separation_triton Job
        |
        | HTTP infer
        v
开发服务器 Triton
  Docker 运行 nvcr.io/nvidia/tritonserver:24.12-py3
        |
        | 挂载读取
        v
开发服务器 /data/wangqiao/audio-stem-separation-triton/models
  标准 Triton model repository
```

职责边界：

| 对象 | 负责什么 |
| --- | --- |
| `audio-stem-separation-triton` | 保存 `models/`、校验模型目录、提供本地启动脚本 |
| Triton 镜像 | 加载 `models/`，提供 HTTP/gRPC/metrics 推理服务 |
| FastAPI Job 服务 | 下载输入音频、切片、调用 Triton、合成 stem、上传 OSS、维护 Job 状态 |

Triton 接收的不是 WAV 文件，而是 FastAPI worker 处理后的 float32 tensor：

```text
request input:  mix   TYPE_FP32 [1, 2, 343980]
response output: stems TYPE_FP32 [1, 4, 2, 343980]
```

当前仓库事实、稳定合同和后续计划分别维护在：

```text
docs/current/repository-and-scripts.md
docs/contracts/triton-model-repository.md
docs/plans/multi-model-template.md
```

## 本文示例变量

下面命令以这组路径和账号为例：

```bash
LOCAL_TRITON_REPO=/Users/admin/Code/audio-stem-separation-triton
LOCAL_FASTAPI_REPO=/Users/admin/Code/fastapi-best-ai-architecture
REMOTE_HOST=47.94.108.140
REMOTE_USER=wangqiao
REMOTE_TRITON_REPO=/data/wangqiao/audio-stem-separation-triton
TRITON_IMAGE=nvcr.io/nvidia/tritonserver:24.12-py3
```

如果你的路径、用户或服务器 IP 不同，替换对应值即可。

## 1. 本地准备并检查模型目录

在本地 Mac 执行：

```bash
cd /Users/admin/Code/audio-stem-separation-triton

./scripts/models.sh prepare \
  --source /Users/admin/Code/fastapi-best-ai-architecture/.data/models/htdemucs-ft

find models -maxdepth 3 -type f | sort
```

`model.onnx` 不提交到 Git。`prepare` 会从本地 FastAPI 仓库的 `.data/models/htdemucs-ft`
复制 ONNX 文件到当前仓库的 `models/` 标准 Triton 目录；如果 `models/` 已经准备好，
重复执行也会按 manifest 覆盖到同一位置。

应看到：

```text
models/htdemucs_ft_bass/1/model.onnx
models/htdemucs_ft_bass/config.pbtxt
models/htdemucs_ft_drums/1/model.onnx
models/htdemucs_ft_drums/config.pbtxt
models/htdemucs_ft_other/1/model.onnx
models/htdemucs_ft_other/config.pbtxt
models/htdemucs_ft_vocals/1/model.onnx
models/htdemucs_ft_vocals/config.pbtxt
```

再校验 Triton repository 合同：

```bash
./scripts/models.sh verify
```

成功时会看到：

```text
ok: htdemucs_ft_drums
ok: htdemucs_ft_bass
ok: htdemucs_ft_other
ok: htdemucs_ft_vocals
```

## 2. 本地 FastAPI 前置准备

如果本地 `fastapi-best-ai-architecture` 还没有初始化，先执行 bootstrap。它会从
`.env.example` 创建 `.env`，并安装本地依赖：

```bash
cd /Users/admin/Code/fastapi-best-ai-architecture

./scripts/dev.sh bootstrap
```

如果 `.env` 已存在，bootstrap 不会覆盖你的私有配置。后文会在这个 `.env` 上只更新
`AUDIO_STEM_TRITON_*`。

`real-flow.sh` 会在提交 Job 前校验输入音频。确认本机有 `ffprobe`：

```bash
ffprobe -version
```

如果没有 `ffprobe`，macOS 可安装：

```bash
brew install ffmpeg
```

确认示例音频存在，并符合 HTDemucs 输入规格：

```bash
cd /Users/admin/Code/fastapi-best-ai-architecture

test -f .data/misc/2485_0003_S6_梁萧.wav
./scripts/media.sh audio verify htdemucs-input .data/misc/2485_0003_S6_梁萧.wav
```

如果你使用自己的音频，替换成自己的本地 WAV 文件。当前 Job 输入要求是 WAV、
44100Hz、双声道。

## 3. 上传到开发服务器

先在开发服务器创建目标目录：

```bash
ssh wangqiao@47.94.108.140 'mkdir -p /data/wangqiao/audio-stem-separation-triton'
```

推荐使用脚本上传。它底层使用 `rsync`，适合大模型文件，失败后可以重复执行。
`--delete` 会删除远端中本地已经不存在的文件，用于清理历史文件残留；`.git/`、`.run/`、
`.data/` 等本地/运行目录不会同步：

```bash
./scripts/remote.sh sync \
  --host wangqiao@47.94.108.140 \
  --dir /data/wangqiao/audio-stem-separation-triton \
  --delete
```

如果你的 `model.onnx` 是软链接，而不是实体文件，改用 `-L`：

```bash
./scripts/remote.sh sync \
  --host wangqiao@47.94.108.140 \
  --dir /data/wangqiao/audio-stem-separation-triton \
  --follow-links \
  --delete
```

上传后登录开发服务器检查：

```bash
ssh wangqiao@47.94.108.140

cd /data/wangqiao/audio-stem-separation-triton
find models -maxdepth 3 -type f | sort
```

上传后立即在开发服务器再跑一次 repository 合同校验。可以在本地遥控执行：

```bash
./scripts/remote.sh verify \
  --host wangqiao@47.94.108.140 \
  --dir /data/wangqiao/audio-stem-separation-triton
```

成功时应看到 4 行 `ok:`。这一步能在启动 Triton 前发现上传损坏、软链接没跟随、
模型文件不完整或 `config.pbtxt` 不匹配。

## 4. 开发服务器检查 GPU 和镜像

在开发服务器执行：

```bash
cd /data/wangqiao/audio-stem-separation-triton

docker images | grep tritonserver
```

下面变量是在开发服务器 shell 中使用，用来检查和拉取镜像：

```bash
TRITON_IMAGE=nvcr.io/nvidia/tritonserver:24.12-py3
```

如果没有 Triton 镜像，拉取：

```bash
docker pull "$TRITON_IMAGE"
```

国内网络慢时可以改用代理镜像。后续本地 `remote.sh start --image "$TRITON_IMAGE"`
和远端 `docker pull "$TRITON_IMAGE"` 要使用同一个镜像值：

```bash
TRITON_IMAGE=m.daocloud.io/nvcr.io/nvidia/tritonserver:24.12-py3
docker pull "$TRITON_IMAGE"
```

检查 Docker 是否能访问 GPU：

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

看到类似内容表示 GPU runtime 正常：

```text
NVIDIA-SMI ...
GPU  Name        Memory-Usage
0    NVIDIA A10  ... / 23028MiB
1    NVIDIA A10  ... / 23028MiB
```

如果这一步失败，先修 NVIDIA Driver、NVIDIA Container Toolkit 或 Docker GPU
runtime；这不是 Triton model repository 的问题。

## 5. 启动开发服务器 Triton

先确认 Docker 需要绑定的三个 host 端口没有被占用：

```bash
lsof -iTCP:8000 -iTCP:8001 -iTCP:8002 -sTCP:LISTEN
```

如果服务器没有 `lsof`，用：

```bash
ss -ltnp | grep -E ':(8000|8001|8002)\b'
```

没有输出表示 `8000/8001/8002` 都没被占用。Triton 容器默认会同时发布 HTTP
`8000`、gRPC `8001`、metrics `8002`。`real-flow.sh` 只调用 HTTP `8000`，
但 Docker 启动时这三个 host 端口都必须可用。

如果 `8001/8002` 已被占用，可以把 gRPC 和 metrics 改到其它本机端口，例如
`18001/18002`：

```bash
./scripts/remote.sh start \
  --host wangqiao@47.94.108.140 \
  --dir /data/wangqiao/audio-stem-separation-triton \
  --mode gpu \
  --grpc-port 18001 \
  --metrics-port 18002 \
  --image "$TRITON_IMAGE"
```

下面的 `remote.sh start` 命令在本地 Mac 执行，会读取本地 shell 的
`TRITON_IMAGE`。如果你新开了本地终端，先重新设置：

```bash
TRITON_IMAGE=nvcr.io/nvidia/tritonserver:24.12-py3
```

默认推荐只绑定开发服务器本机 `127.0.0.1:8000`。这样本地通过 SSH 隧道访问，
不会把无鉴权 Triton 直接暴露到公网。推荐在本地遥控远端启动：

```bash
./scripts/remote.sh start \
  --host wangqiao@47.94.108.140 \
  --dir /data/wangqiao/audio-stem-separation-triton \
  --mode gpu \
  --image "$TRITON_IMAGE"
```

远端会通过 `docker run -d` 后台启动容器。查看远端日志：

```bash
./scripts/remote.sh logs \
  --host wangqiao@47.94.108.140 \
  --name audio-stem-triton \
  --tail 200
```

看到下面内容表示模型已加载：

```text
htdemucs_ft_bass   READY
htdemucs_ft_drums  READY
htdemucs_ft_other  READY
htdemucs_ft_vocals READY
Started HTTPService at 0.0.0.0:8000
```

如果想指定只使用某张 GPU，例如 GPU 0：

```bash
./scripts/remote.sh start \
  --host wangqiao@47.94.108.140 \
  --dir /data/wangqiao/audio-stem-separation-triton \
  --mode gpu \
  --gpu-device 0 \
  --image "$TRITON_IMAGE"
```

如果后面要使用公网直连，需要显式绑定公网可访问端口。只建议临时开发验证：

```bash
./scripts/remote.sh start \
  --host wangqiao@47.94.108.140 \
  --dir /data/wangqiao/audio-stem-separation-triton \
  --mode gpu \
  --bind 0.0.0.0 \
  --image "$TRITON_IMAGE"
```

公网或安全组层面只需要让 FastAPI 能访问 Triton HTTP `8000`。除非你要调试 gRPC
或 metrics，否则不需要对外开放 `8001/8002`。

## 6. 验证 Triton ready

可以直接在本地遥控开发服务器执行：

Triton ready endpoint 成功时 body 为空，所以普通 `curl` 没输出是正常的。
更明确的验证方式是打印 HTTP 状态码：

```bash
./scripts/remote.sh ready \
  --host wangqiao@47.94.108.140 \
  --url http://127.0.0.1:8000
```

输出：

```text
200
```

表示 Triton 已 ready。`scripts/triton.sh ready` 和 `scripts/remote.sh ready`
都会在非 `200` 时返回失败，适合放进自动化脚本。

## 7. 本地连接开发服务器 Triton

本地 FastAPI worker 只需要能访问 Triton HTTP endpoint。这里有两种方式。

### 方式 1：SSH 隧道，推荐

推荐先用 SSH 隧道，不需要开放开发服务器公网 `8000`。

本地 Mac 新开一个终端，保持不要关闭：

```bash
./scripts/remote.sh tunnel \
  --host wangqiao@47.94.108.140 \
  --local-port 18000 \
  --remote-port 8000
```

本地再开一个终端验证隧道：

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:18000/v2/health/ready
```

输出 `200` 后，修改本地 FastAPI `.env`：

```bash
cd /Users/admin/Code/fastapi-best-ai-architecture
```

可以直接用下面命令写入需要的 Triton 配置：

```bash
python3 - <<'PY'
from pathlib import Path

env_path = Path(".env")
if not env_path.exists():
    raise SystemExit(".env 不存在，请先执行 ./scripts/dev.sh bootstrap")

updates = {
    "AUDIO_STEM_TRITON_URL": "127.0.0.1:18000",
    "AUDIO_STEM_TRITON_MODEL_VERSION": "1",
    "AUDIO_STEM_TRITON_REQUEST_TIMEOUT_SECONDS": "300",
    "AUDIO_STEM_TRITON_TOKEN": "",
}

lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
seen = set()
next_lines = []
for line in lines:
    key = line.split("=", 1)[0] if "=" in line and not line.startswith("#") else None
    if key in updates:
        next_lines.append(f"{key}={updates[key]}")
        seen.add(key)
    else:
        next_lines.append(line)
for key, value in updates.items():
    if key not in seen:
        next_lines.append(f"{key}={value}")
env_path.write_text("\n".join(next_lines) + "\n", encoding="utf-8")
PY
```

写入后的关键配置应等价于：

```env
AUDIO_STEM_TRITON_URL=127.0.0.1:18000
AUDIO_STEM_TRITON_MODEL_VERSION=1
AUDIO_STEM_TRITON_REQUEST_TIMEOUT_SECONDS=300
AUDIO_STEM_TRITON_TOKEN=
```

注意：`AUDIO_STEM_TRITON_URL` 按 `tritonclient` 约定填写，不要带
`http://` 或 `https://`。

### 方式 2：公网直连

只有在阿里云安全组和服务器防火墙已放行 `8000/tcp` 时使用。

如果 Triton 是按上面的默认安全命令启动的，它只绑定了开发服务器
`127.0.0.1:8000`，公网不能访问。公网直连需要使用上一节的公网绑定启动命令。

本地先验证公网可访问：

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://47.94.108.140:8000/v2/health/ready
```

输出 `200` 后，修改本地 FastAPI `.env`：

```bash
cd /Users/admin/Code/fastapi-best-ai-architecture

python3 - <<'PY'
from pathlib import Path

env_path = Path(".env")
if not env_path.exists():
    raise SystemExit(".env 不存在，请先执行 ./scripts/dev.sh bootstrap")

updates = {
    "AUDIO_STEM_TRITON_URL": "47.94.108.140:8000",
    "AUDIO_STEM_TRITON_MODEL_VERSION": "1",
    "AUDIO_STEM_TRITON_REQUEST_TIMEOUT_SECONDS": "300",
    "AUDIO_STEM_TRITON_TOKEN": "",
}

lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
seen = set()
next_lines = []
for line in lines:
    key = line.split("=", 1)[0] if "=" in line and not line.startswith("#") else None
    if key in updates:
        next_lines.append(f"{key}={updates[key]}")
        seen.add(key)
    else:
        next_lines.append(line)
for key, value in updates.items():
    if key not in seen:
        next_lines.append(f"{key}={value}")
env_path.write_text("\n".join(next_lines) + "\n", encoding="utf-8")
PY
```

写入后的关键配置应等价于：

```env
AUDIO_STEM_TRITON_URL=47.94.108.140:8000
AUDIO_STEM_TRITON_MODEL_VERSION=1
AUDIO_STEM_TRITON_REQUEST_TIMEOUT_SECONDS=300
AUDIO_STEM_TRITON_TOKEN=
```

公网直连只建议临时开发验证。长期不要裸露无鉴权 Triton。

## 8. 启动本地 FastAPI 服务

在本地 Mac 执行：

```bash
cd /Users/admin/Code/fastapi-best-ai-architecture

./scripts/dev.sh restart
```

成功时会看到类似：

```text
STARTED   api        ...
STARTED   worker     ...
READY     api        http://127.0.0.1:<port>/health
```

端口以 `./scripts/dev.sh status` 输出为准。

确认服务状态：

```bash
./scripts/dev.sh status
```

## 9. 用 real-flow 验证完整闭环

在本地 FastAPI 仓库执行：

```bash
cd /Users/admin/Code/fastapi-best-ai-architecture

./scripts/real-flow.sh audio-stem-separation run \
  --confirm-run \
  --confirm-upload \
  --env-file .env \
  --job-type audio_stem_separation_triton \
  --input-file .data/misc/2485_0003_S6_梁萧.wav \
  --download-outputs \
  --json
```

如果你使用自己的输入音频，把 `--input-file` 改成自己的 WAV 路径。

成功时最关键的是：

```text
job=succeeded stems=4 artifacts=4
job_type=audio_stem_separation_triton
```

输出里还应看到 4 个 stem：

```text
drums
bass
other
vocals
```

每个下载产物应通过校验：

```text
sha256_verified: true
format: wav
sample_rate: 44100
channels: 2
```

这表示完整链路已经打通：

```text
real-flow.sh
  -> 本地 FastAPI API
  -> 本地 worker
  -> 开发服务器 Triton GPU
  -> 4 个 htdemucs_ft 模型
  -> FastAPI 合成 4 条 wav
  -> 写入当前 STORAGE_BACKEND 对应的对象存储
  -> real-flow 下载并校验
```

## 10. 本地 CPU 验证，可选

本地没有 GPU 时可以用 CPU 验证 Triton 是否能启动：

```bash
cd /Users/admin/Code/audio-stem-separation-triton

./scripts/triton.sh start cpu
```

只打印启动命令，不启动容器：

```bash
./scripts/triton.sh start cpu --dry-run
```

如果本机默认 gRPC 或 metrics 端口被占用，可以只改这两个端口，HTTP 仍保持
`8000`：

```bash
./scripts/triton.sh start cpu \
  --grpc-port 18001 \
  --metrics-port 18002
```

如果 HTTP `8000` 也被占用：

```bash
./scripts/triton.sh start cpu \
  --http-port 8101 \
  --grpc-port 18001 \
  --metrics-port 18002
```

对应本地 FastAPI `.env` 要改成：

```env
AUDIO_STEM_TRITON_URL=127.0.0.1:8101
```

注意：HTDemucs 4 个 ONNX 模型很大，本地 CPU/Docker Desktop 同时加载 4 个模型
可能因为内存不足退出，典型现象是 Docker 容器 `Exited (137)`。这种情况优先用
开发服务器 GPU 或 PAI-EAS 验证真实推理。

## 11. 本地 GPU 验证，可选

Linux GPU 主机可以直接用脚本启动：

```bash
cd /data/wangqiao/audio-stem-separation-triton

./scripts/triton.sh start gpu
```

只打印启动命令：

```bash
./scripts/triton.sh start gpu --dry-run
```

脚本默认只绑定 `127.0.0.1`：

```text
TRITON_HTTP_PORT=8000
TRITON_GRPC_PORT=8001
TRITON_METRICS_PORT=8002
```

如果需要让其他机器访问，不要直接改脚本；开发验证推荐用 SSH 隧道。确实需要公网
访问时，应明确配置安全组、防火墙和鉴权策略。

## 12. 部署到 PAI-EAS 的对应关系

开发服务器 Docker 启动和 PAI-EAS 部署本质相同：

```text
Triton 镜像
  + 挂载 models/
  + tritonserver --model-repository=/models
```

区别只是 `models/` 的来源：

| 场景 | `models/` 来源 |
| --- | --- |
| 开发服务器 Docker | 本地 rsync 到 `/data/wangqiao/audio-stem-separation-triton/models` |
| PAI-EAS | 上传到 OSS/NAS 后由平台挂载到容器内 `/models` |

PAI-EAS 里不要上传 `.run/`，只上传正式 `models/`：

```text
oss://your-bucket/models/audio-stem-separation-triton/
  htdemucs_ft_drums/
  htdemucs_ft_bass/
  htdemucs_ft_other/
  htdemucs_ft_vocals/
```

容器内最终仍应等价于：

```bash
tritonserver --model-repository=/models
```

FastAPI 侧只需要把 `.env` 或生产环境变量改成平台给出的 HTTP endpoint：

```env
AUDIO_STEM_TRITON_URL=<PAI-EAS Triton HTTP endpoint>
AUDIO_STEM_TRITON_MODEL_VERSION=1
AUDIO_STEM_TRITON_REQUEST_TIMEOUT_SECONDS=300
AUDIO_STEM_TRITON_TOKEN=<如果平台要求鉴权则填写>
```

## 13. 常见问题

### `curl http://127.0.0.1:8000/v2/health/ready` 没输出

正常。Triton ready endpoint 成功时 body 为空。用下面命令看状态码：

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/v2/health/ready
```

输出 `200` 才是 ready。

### Triton 容器 `Exited (137)`

通常是内存或显存不足导致容器被系统 kill。本地 CPU/Docker Desktop 最容易遇到。
建议改用开发服务器 GPU 验证，或减少同时加载的模型实例数后再测试。

### FastAPI 报 `AUDIO_STEM_INFERENCE_FAILED`

按顺序检查：

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:18000/v2/health/ready
```

确认本地能访问 Triton。再检查 `.env`：

```env
AUDIO_STEM_TRITON_URL=127.0.0.1:18000
```

不要写成：

```env
AUDIO_STEM_TRITON_URL=http://127.0.0.1:18000
```

改 `.env` 后必须重启本地服务：

```bash
./scripts/dev.sh restart
```

### SSH 隧道断开

如果本地 `curl http://127.0.0.1:18000/v2/health/ready` 失败，重新打开隧道：

```bash
./scripts/remote.sh tunnel \
  --host wangqiao@47.94.108.140 \
  --local-port 18000 \
  --remote-port 8000
```

### 端口冲突

开发服务器上检查 Triton 容器需要绑定的端口：

```bash
lsof -iTCP:8000 -iTCP:8001 -iTCP:8002 -sTCP:LISTEN
```

或：

```bash
ss -ltnp | grep -E ':(8000|8001|8002)\b'
```

如果只有 `8001/8002` 冲突，可以启动时改成其它 host 端口：

```bash
./scripts/remote.sh start \
  --host wangqiao@47.94.108.140 \
  --dir /data/wangqiao/audio-stem-separation-triton \
  --mode gpu \
  --grpc-port 18001 \
  --metrics-port 18002 \
  --image "$TRITON_IMAGE"
```

本地 Mac 上检查：

```bash
lsof -i:18000
```

如果本地 `18000` 被占用，可以换成 `18080`：

```bash
./scripts/remote.sh tunnel \
  --host wangqiao@47.94.108.140 \
  --local-port 18080 \
  --remote-port 8000
```

对应 `.env`：

```env
AUDIO_STEM_TRITON_URL=127.0.0.1:18080
```

### real-flow 输出里有 signed URL

`real-flow.sh --json` 会打印调试用 URL 和对象存储信息。不要把带签名的 URL、
AccessKeyId、Signature 或完整输出粘贴到公共群、文档或仓库。

## 14. 运维注意

- 保持 `max_batch_size: 0`；当前 ONNX 是固定 shape。
- 不要启用 `dynamic_batching`，除非重新导出并验证带 batch 维度的 ONNX。
- `instance_group.count` 会增加内存或 GPU 显存占用。
- 新模型版本应新增数字目录，例如 `2/`，不要在线覆盖 `1/model.onnx`。
- 如果以后使用 Git LFS，必须确认 `model.onnx` 是真实二进制文件，不是 LFS pointer。
- 正式 `models/` 是部署事实源；`.run/` 是可删除、可重建的本地运行产物。
