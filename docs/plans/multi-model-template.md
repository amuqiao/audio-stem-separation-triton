# 多模型 Triton Repository 模板化计划

## Current Baseline

- `models/` 已符合标准 Triton model repository 结构。
- `manifests/htdemucs-ft.yaml` 是当前 htdemucs-ft model set/profile 的事实源。
- `scripts/models.sh`、`scripts/triton.sh`、`scripts/remote.sh`、`scripts/verify.sh` 已提供统一入口。
- `scripts/models.sh` 已通过 manifest helper 读取合同，避免在脚本中重复硬编码模型名、shape 和 sha256。
- 默认 Triton 启动绑定 `127.0.0.1`，公网暴露需要显式配置。

## Remaining Gaps

- 当前 `scripts/lib/manifest.py` 只支持本仓库当前 manifest 使用的简单 YAML 子集。
- `scripts/models.sh render` 仍只切换 `instance_group.kind`，没有 profile 级的高级渲染策略。
- 还没有多个 manifest/profile 的实际样例。
- 还没有自动生成合同文档或模型清单摘要的命令。

## Planned Work

- 为第二个示例 model set 增加 manifest，用它验证 `--manifest` 参数确实能支撑多模型扩展。
- 为 manifest 增加 schema 校验或更稳定的解析策略。
- 增加 `scripts/models.sh inspect --manifest PATH`，输出当前 profile 的模型名、tensor 合同和目标文件。
- 评估是否需要生成 `model-index.json`，供 CI 或部署平台读取。

## Acceptance

- 至少两个不同 manifest 可以通过同一套 `scripts/models.sh verify --manifest ...` 校验。
- `./scripts/verify.sh check` 覆盖统一入口、manifest 解析和至少两个 profile。
- `docs/current/` 只描述已实现事实，`docs/contracts/` 只描述稳定合同，`docs/plans/` 只保留尚未完成的模板化工作。
