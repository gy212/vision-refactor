# 架构决策记录（Architecture Governance ADRs）

## ADR-001：在隔离 Git Worktree 中按闭环批次推进系统治理
- **状态**：已采纳
- **背景**：全仓架构降熵涉及 L0–L6、测试与静态门禁收紧，若在主工作区混改难以回滚且易污染未提交状态。
- **决策**：基于 `main`（`a7caf10`）在 `outputs/arch-governance` 创建独立 worktree 与分支 `refactor/arch-governance`，每批治理独立闭环（迁移全部调用方 → 删除旧实现 → 定向验证 + CI 门禁 → 独立 commit）。
- **后果**：主工作区保持零污染；每一批次均可单独审查、cherry-pick 或按需拆 PR。

## ADR-002：通过 Deletion Test 严控新抽象，优先下沉共用原语而非包装层
- **状态**：已采纳
- **决策**：
  - 所有跨层共用常量/纯工具按最低需求层归属（如 `bundle_root` 下沉 L0 `core/foundation/paths.py`；`VIEW_LABELS`、`VIDEO_SUFFIXES` 统一归口 L1 `core/media/segment_layout.py`；状态常量归属定义状态机的唯一权威模块并向下游导出）。
  - 拆分超 600 行模块时必须沿**高内聚领域边界**拆分（如 `core/pose/extract.py` 单路提取 vs `core/pose/pair_extract.py` 双摄并行协调），拒绝机械切片或薄转发壳；包公开契约仍由 `__init__.py` 统一导出。

## ADR-003：消除静默吞异常（`except Exception: pass`）的分级治理策略
- **状态**：已采纳（遵循 `specs/engineering_contract.md` `R-FAIL-FAST`）
- **决策**：
  - **主链路与数据边界**：收窄至真实可预期异常或允许快速失败，严禁掩盖程序错误。
  - **非核心旁路 / 资源清理 / Tk 控件销毁 / 硬件探针**：在显式边界捕获明确异常并记录 `logging.getLogger(__name__).debug(...)` 或 `warning(...)` 附带具体上下文（如 `exc_info=True` 或原因说明），保留“非核心旁路不阻断主链路”的产品语义同时做到 100% 可观测。
  - 严禁通过写无意义空语句欺骗静态检查。

## ADR-004：实验性 YOLO 后端与历史兼容契约的保留边界
- **状态**：已采纳（待产品决策项已登记）
- **决策**：
  - 保留 `pose33_v3/golden.json`、`user_prefs.json`、`feedback_config.json`、`schemaVersion=1` 练习历史（含 `evidence_selection.py::_legacy_selection` 读旧记录能力）、CLI 顶层入口壳（`apps/app_ui.py` 等）与动作规则阈值零漂移。
  - 实验性 YOLO 后端（`core/pose/backends/yolo/`、`batch --backend yolo`、`analysis/` 与 `test_s5_*`/`test_s6_*` 决策测试）涉及产品/路线图决策，不在本治理分支擅自删除；仅消除其内部常量与脚本重复并登记为待确认项。

## ADR-005：将治理成果固化为机器可执行架构门禁
- **状态**：已采纳（Batch 8 落地，Batch 13 / Batch 16 / Batch 17 增强）
- **决策**：在全量基线债务清零后，将 `.harness-baseline.json` 收敛至 `entry_ceiling: 0` 并在 `.harness.json` 锁定 `ratchet_ceiling: 0`、`atomic_io_allowed_paths` 与 `subprocess_allowed_paths`（8 个合法子进程边界，含 `scripts/check_format.py`）；补齐与 `AGENTS.md` 一致的 `ruff.toml`（含 `required-version = "==0.14.3"` 与 `line-ending = "auto"`）及增量格式检查脚本 `scripts/check_format.py`（支持 40/64 位全 0 SHA 空树、上游分叉 `merge-base`、`--head` 目标提交快照隔离、排除已删除文件、选项注入/短零拒止、UTF-8 控制台兼容与分批错误码优先级），并在 `.github/workflows/gates.yml` 接入增量格式检查、`ruff check core apps batch analysis scripts packaging` 与 `tests/test_check_format.py` 格式门禁自测；同时在 `tests/test_architecture.py` 增补 `_MEIPASS` 与 `"feedback_config.json"` 单一入口守护、Tk `controllers ↛ views` 单向 MVC 边界守护、`core/` 禁 `print()` 守护、`core/evaluation/` 禁私有关键点可见性比较守护（含二维与链式下标）、全仓源码/打包脚本/测试禁 UTF-8 BOM 守护，以及 `packaging/pyinstaller/app_ui_onefile.spec` `hiddenimports` 真实存在且禁 YOLO 守护。

## ADR-006：Tk 桌面层单向 MVC 依赖与报告/UI 共享视觉令牌
- **状态**：已采纳（Batches 5、10、11、13、14、15 落地）
- **背景**：此前 `apps/tk/controllers/` 逆向导入 `apps/tk/views/` 的文本常量（`NO_SECOND_CAMERA`、`READY_TEXT`、`EMPTY_SCORES`），且 `benchmark.py` 经 `recording.py` 传递引入 `tkinter` 导致无头环境无法单测纯控制器逻辑；同时报告 HTML、图标生成脚本与 Tk 结果页各自重复维护 Style A 四态配色与复核文案。
- **决策**：
  - 将无 `tkinter` 依赖的纯配置、规则与状态格式化沉淀到控制器侧纯模块（`session_config.py`、`exam_rules.py`、`recording_status.py`），消除纯控制器的传递 `tkinter` 依赖（`benchmark.py` 直接消费 `core.pose.is_model_installed`），视图层单向导入控制器常量与函数，并由 `test_tk_controllers_do_not_import_views` 机器强制。
  - 在 L4 `core/reporting/practice_types.py` 建立唯一不可变 `STATUS_STYLE`（含 `STATUS_LABELS` 与四态前景/底色/边线令牌）与 `REVIEW_LABELS`，HTML 报告（图标 + 时间线）、图标生成脚本与 Tk 结果页/历史窗口统一消费。
