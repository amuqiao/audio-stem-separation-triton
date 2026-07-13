# 文档地图

本目录把当前事实、可依赖合同和未来计划分开维护。

| 文档 | 作用 |
| --- | --- |
| [`deployment.md`](deployment.md) | 从本地上传到开发服务器、启动 Triton、连接 FastAPI real-flow 的可复制 runbook |
| [`runbooks/remote-triton-real-flow.md`](runbooks/remote-triton-real-flow.md) | 使用 `remote.sh` 遥控远端 Triton，并用 FastAPI `real-flow.sh` 验证 `audio_stem_separation_triton` 闭环 |
| [`current/repository-and-scripts.md`](current/repository-and-scripts.md) | 当前仓库职责、目录边界和脚本入口事实 |
| [`contracts/triton-model-repository.md`](contracts/triton-model-repository.md) | Triton model repository、manifest 和脚本 CLI 的稳定合同 |
| [`plans/multi-model-template.md`](plans/multi-model-template.md) | 将本仓库演进为多模型 Triton repository 模板的后续计划 |

维护规则：

- `current/` 只写已经实现的事实。
- `contracts/` 只写调用方或维护者可以依赖的接口、目录和命令合同。
- `runbooks/` 只写可重复执行的操作手册和排障步骤。
- `plans/` 只写尚未完成的改进项和验收标准。
