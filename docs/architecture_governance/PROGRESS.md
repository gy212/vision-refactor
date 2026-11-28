# 架构治理进度记录（Progress Log）

- **工作分支**：`refactor/arch-governance`（隔离 worktree：`outputs/arch-governance`）
- **基线提交**：`a7caf10`（`main`）

## 核心健康度指标追踪

| 指标 | Baseline (`a7caf10`) | 当前值 | 目标 |
|---|---:|---:|---:|
| `.harness-baseline.json` 登记键 / 违规总数 | 57 键 / 82 条 | 57 键 / 82 条 | 0 键 / 0 条 |
| `tests/test_architecture.py` 违规 | 0 | 0 | 0 |
| `module_budget` 预警（> 600 行生产模块） | 8（`core/` 4 + `analysis/scripts` 4） | 8 | 0 |
| `ruff check` 错误（非 `E402` 入口壳） | 32（8 `F821`, 14 `F401`, 9 `E731`, 1 `F841`） | 32 | 0 |
| `ruff check` `E402`（入口 `sys.path`） | 18 | 18 | 纳入 `ruff.toml` 显式管理 |
| CI 门禁测试（golden + contract + arch） | 63 passed | 63 passed | 全绿零漂移 |

## 批次执行流水

### Batch 0 — 架构审计基线与治理文档初始化
- **内容**：完成全仓 274 模块（54,660 行）依赖图、状态所有权地图、技术栈与熵源盘点，建立 `ARCHITECTURE_MAP.md`、`ADRS.md`、`TASK_POOL.md`、`PROGRESS.md`。
- **基线验证**：`pytest tests/test_pose33_v3_golden.py tests/test_valid_mask_migration.py tests/test_tech_eval_contract.py tests/test_rule_availability.py tests/test_architecture.py -q`（63 passed）；`square check .`（PASS，82 基线违规，141 警告）。
