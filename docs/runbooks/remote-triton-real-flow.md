# 远程 Triton 到 FastAPI Real Flow 闭环 Runbook

本文是一份按顺序执行的操作手册，用于从本地同步
`audio-stem-separation-triton` 到开发服务器，远程启动 Triton 模型服务，再用本地
`fastapi-best-ai-architecture` 的 `real-flow.sh` 验证
`audio_stem_separation_triton` Job 能产出 4 个 stem。

## 先理解执行边界

这条链路有两个独立项目：

```text
本地 audio-stem-separation-triton
  使用 scripts/remote.sh 管理远端 Triton 服务
        |
        v
开发服务器 audio-stem-separation-triton
  Docker + Triton 加载 models/
        |
        v
本地 fastapi-best-ai-architecture
  使用 scripts/dev.sh 管理 API/worker
  使用 scripts/real-flow.sh 提交 audio_stem_separation_triton Job
```

不要在 `audio-stem-separation-triton` 里找 `dev.sh`；FastAPI 服务只由
`fastapi-best-ai-architecture/scripts/dev.sh` 管理。

## 0. 示例变量

下面命令使用当前验证过的开发服务器信息：

```bash
LOCAL_TRITON_REPO=/Users/admin/Code/audio-stem-separation-triton
LOCAL_FASTAPI_REPO=/Users/admin/Code/fastapi-best-ai-architecture
REMOTE_HOST=wangqiao@47.94.108.140
TRITON_HTTP_HOST=47.94.108.140
REMOTE_TRITON_REPO=/data/wangqiao/audio-stem-separation-triton
TRITON_IMAGE=nvcr.io/nvidia/tritonserver:24.12-py3
```

`REMOTE_HOST` 是 SSH 登录地址，通常包含用户名；`TRITON_HTTP_HOST` 是 FastAPI
访问 Triton HTTP 服务时使用的裸主机名或 IP，不要带用户名。如果你的服务器、路径或镜像不同，
替换这些变量即可。

## 1. 本地准备并校验模型

在本地 Mac 执行：

```bash
cd "$LOCAL_TRITON_REPO"

./scripts/models.sh prepare \
  --source "$LOCAL_FASTAPI_REPO/.data/models/htdemucs-ft"

./scripts/models.sh verify
```

成功时应看到：

```text
ok: htdemucs_ft_drums
ok: htdemucs_ft_bass
ok: htdemucs_ft_other
ok: htdemucs_ft_vocals
```

`model.onnx` 不提交到 Git，必须先从本地 `.data/models/htdemucs-ft` 准备到
`models/`。如果 `model.onnx` 是软链接，远程同步时要加 `--follow-links`。

## 2. 同步到开发服务器

先确保远端目录存在：

```bash
ssh "$REMOTE_HOST" "mkdir -p '$REMOTE_TRITON_REPO'"
```

同步本地项目到远端：

```bash
cd "$LOCAL_TRITON_REPO"

./scripts/remote.sh sync \
  --host "$REMOTE_HOST" \
  --dir "$REMOTE_TRITON_REPO" \
  --delete
```

如果模型文件是软链接，改用：

```bash
./scripts/remote.sh sync \
  --host "$REMOTE_HOST" \
  --dir "$REMOTE_TRITON_REPO" \
  --follow-links \
  --delete
```

同步后立刻校验远端模型仓库：

```bash
./scripts/remote.sh verify \
  --host "$REMOTE_HOST" \
  --dir "$REMOTE_TRITON_REPO"
```

成功时同样应看到 4 行 `ok:`。

## 3. 远程启动 Triton

如果可能已有同名容器，可以先清理：

```bash
./scripts/remote.sh stop \
  --host "$REMOTE_HOST" \
  --dir "$REMOTE_TRITON_REPO" \
  --name audio-stem-triton
```

首次运行时如果看到 `No such container: audio-stem-triton`，表示远端没有旧容器，
可以继续执行后面的 `start`。不要把这一步作为首次复现的必经成功条件。

远程启动 GPU Triton。下面命令使用公网直连方式，HTTP 暴露到开发服务器
`8000`，gRPC 和 metrics 改到 `18001/18002`，避免常见端口冲突：

```bash
./scripts/remote.sh start \
  --host "$REMOTE_HOST" \
  --dir "$REMOTE_TRITON_REPO" \
  --mode gpu \
  --bind 0.0.0.0 \
  --grpc-port 18001 \
  --metrics-port 18002 \
  --image "$TRITON_IMAGE"
```

检查远端 Triton ready：

```bash
./scripts/remote.sh ready \
  --host "$REMOTE_HOST" \
  --dir "$REMOTE_TRITON_REPO" \
  --url http://127.0.0.1:8000
```

输出 `200` 表示远端本机访问已 ready。`ready` 命令只有在 HTTP 状态码为 `200`
时才返回成功。

查看远端日志确认 4 个模型都是 `READY`：

```bash
./scripts/remote.sh logs \
  --host "$REMOTE_HOST" \
  --dir "$REMOTE_TRITON_REPO" \
  --name audio-stem-triton \
  --tail 200
```

日志里应看到：

```text
htdemucs_ft_bass   READY
htdemucs_ft_drums  READY
htdemucs_ft_other  READY
htdemucs_ft_vocals READY
```

本地也可以检查公网 HTTP 是否可达：

```bash
curl -s -o /dev/null -w "%{http_code}\n" \
  "http://${TRITON_HTTP_HOST}:8000/v2/health/ready"
```

输出 `200` 后，再继续 FastAPI 闭环验证。

## 4. 配置并启动本地 FastAPI 服务

在本地 FastAPI 仓库执行：

```bash
cd "$LOCAL_FASTAPI_REPO"
```

首次使用这个 FastAPI 仓库时，先初始化本地环境：

```bash
./scripts/dev.sh bootstrap
```

`real-flow.sh` 会校验输入音频，确认本机有 `ffprobe`：

```bash
ffprobe -version
```

确认示例音频存在并符合 HTDemucs 输入要求：

```bash
test -f .data/misc/2485_0003_S6_梁萧.wav
./scripts/media.sh audio verify htdemucs-input .data/misc/2485_0003_S6_梁萧.wav
```

`.env` 需要包含：

```env
AUDIO_STEM_TRITON_URL=<TRITON_HTTP_HOST>:8000
AUDIO_STEM_TRITON_MODEL_VERSION=1
AUDIO_STEM_TRITON_REQUEST_TIMEOUT_SECONDS=300
AUDIO_STEM_TRITON_TOKEN=
```

当前示例服务器对应：

```env
AUDIO_STEM_TRITON_URL=47.94.108.140:8000
```

`AUDIO_STEM_TRITON_URL` 按 `tritonclient` 约定填写，不要带 `http://` 或
`https://`。

用本服务自己的脚本管理 API/worker：

```bash
./scripts/dev.sh restart
./scripts/dev.sh status
```

`status` 应看到 API、worker 都是 `running`，并且 health 为 `ok`。

## 5. 用 real-flow 验证闭环

在本地 FastAPI 仓库执行：

```bash
cd "$LOCAL_FASTAPI_REPO"

./scripts/real-flow.sh audio-stem-separation run \
  --confirm-run \
  --confirm-upload \
  --env-file .env \
  --job-type audio_stem_separation_triton \
  --input-file .data/misc/2485_0003_S6_梁萧.wav \
  --download-outputs \
  --json
```

成功判据：

```text
conclusion == "job=succeeded stems=4 artifacts=4"
summary.job_status == "succeeded"
summary.job_type == "audio_stem_separation_triton"
summary.stems_count == 4
summary.stems 包含 drums、bass、other、vocals 四个 key
summary.artifacts 长度为 4
```

本次已验证通过的 Job：

```text
job_id: 4dad3ef7-4b8b-4ab4-b151-f0bed03f276b
summary.job_status: succeeded
summary.stems_count: 4
summary.artifacts length: 4
responses.get_job.data.job.job_result.duration_ms.total: 83212
```

下载产物位于本地 FastAPI 仓库：

```text
.data/real-flow/audio-stem-separation/<job_id>/
  drums/drums.wav
  bass/bass.wav
  other/other.wav
  vocals/vocals.wav
```

`real-flow.sh` 会校验下载文件的 sha256，并用 `ffprobe` 确认每个 WAV 都是
`44100Hz`、双声道。

## 6. 可选：SSH 隧道方式

公网直连要求远端 `--bind 0.0.0.0`，并且安全组/防火墙放行 `8000/tcp`。如果不想暴露
Triton HTTP，使用 SSH 隧道。

远端启动时不要传 `--bind 0.0.0.0`，保持默认 `127.0.0.1`：

```bash
cd "$LOCAL_TRITON_REPO"

./scripts/remote.sh start \
  --host "$REMOTE_HOST" \
  --dir "$REMOTE_TRITON_REPO" \
  --mode gpu \
  --grpc-port 18001 \
  --metrics-port 18002 \
  --image "$TRITON_IMAGE"
```

本地新开终端保持隧道：

```bash
cd "$LOCAL_TRITON_REPO"

./scripts/remote.sh tunnel \
  --host "$REMOTE_HOST" \
  --local-port 18000 \
  --remote-port 8000
```

FastAPI `.env` 改为：

```env
AUDIO_STEM_TRITON_URL=127.0.0.1:18000
```

改完 `.env` 后必须重新执行：

```bash
cd "$LOCAL_FASTAPI_REPO"
./scripts/dev.sh restart
```

## 7. 常见阻塞

| 现象 | 处理 |
| --- | --- |
| 远端 `verify` 失败 | 先确认本地执行过 `models.sh prepare`；如果模型是软链接，同步时加 `--follow-links` |
| `start` 报容器名冲突 | 先执行 `remote.sh stop --name audio-stem-triton` |
| `ready` 输出不是 `200` | 查看 `remote.sh logs --tail 200`，确认模型是否还在加载或加载失败 |
| `8000/8001/8002` 端口冲突 | 保持 HTTP `8000`，把 gRPC/metrics 改成 `18001/18002` |
| real-flow 连接 FastAPI 失败 | 用 `fastapi-best-ai-architecture/scripts/dev.sh status` 确认 API/worker running |
| real-flow 连接 Triton 失败 | 检查 `.env` 的 `AUDIO_STEM_TRITON_URL`，不要带 `http://`；改完后重启 FastAPI |

## 8. 清理

停止远端 Triton：

```bash
cd "$LOCAL_TRITON_REPO"

./scripts/remote.sh stop \
  --host "$REMOTE_HOST" \
  --dir "$REMOTE_TRITON_REPO" \
  --name audio-stem-triton
```

如果使用 SSH 隧道，关闭保持 `remote.sh tunnel` 的终端即可。
