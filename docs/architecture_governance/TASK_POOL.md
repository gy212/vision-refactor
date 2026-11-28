# 架构优化任务池（Task Pool）

状态图例：`[x]` 已闭环验证提交 · `[ ]` 待执行 · `[?]` 需产品/重大架构决策（暂挂起）

## 一、可执行高价值治理批次

- [x] **Batch 0 — 系统盘点与架构地图建立**：产出架构地图、依赖图、状态所有权地图、重复实现清单、ADR 与任务池。
- [x] **Batch 1 — SSOT 归一与死导入/类型缺陷清理**：
  - 冻结包 `bundle_root()` 单一入口（`core/foundation/paths.py` → `core/media/ffmpeg.py`，清零 `fail_fast_defensive_getattr`）
  - 视角标签 `VIEW_LABELS`、`IDLE_PHASES`、`TERMINAL_STATUSES`、`VIDEO_SUFFIXES` 统一归口
  - 统一 `landmark_px`（`core/pose/landmarks.py`）与 `angle_deg`（`yolo/adapter.py`），解除 `services/__init__.py` 经 `templates.py` 的中转导入
  - 修复 `core/media/camera/pool.py` 8 处 `F821`、清零全仓 `F401`/`F841`/无效 `noqa` 及 `exam/clip.py` 无调用方历史别名
- [x] **Batch 2 — 消除全部嵌套三元与赋值 Lambda**：
  - 清零 `.harness-baseline.json` 全部 10 键（11 处）`nested_ternary`
  - 清零全仓 9 处 `ruff E731` 赋值 lambda，抽离共用 `apps/tk/views/widgets.py::guarded_post` 收口 4 处弹窗投递守卫，将 `close_extra_budget_s` 归位至 `apps/tk/shutdown.py`
- [x] **Batch 3 — 核心库超体量模块高内聚拆分（`core/` 全部 ≤ 600 行）**：
  - `core/pose/extract.py`（790L→463L）拆出 `core/pose/pair_extract.py`（双摄并行提点与并发守卫）
  - `core/pose/backends/router.py`（610L→454L）拆出 `core/pose/backends/contracts.py`（并消除了 4 个文件的后端/YOLO 常量重复）
  - `core/media/camera/pool.py`（692L→483L）拆出 `core/media/camera/lease.py`（`CameraLease` + `LeaseClaimMixin` 租约协议）
  - `core/recording/recorder.py`（617L→499L）拆出 `core/recording/segment_types.py`（不可变片段值对象）
  - `core/reporting/practice_model.py`（610L→455L）拆出 `core/reporting/practice_types.py`（消除 `evidence_selection.py` 的 `TYPE_CHECKING` 绕行）
- [x] **Batch 4 — 核心库 Fail-Fast 与可观测性治理（`core/` 21 文件 29 处 `silent_except` 清零）**：
  - 全量治理 `core/` L0–L5 全部 21 个文件静默吞异常：窄化可预期异常（`OSError`/`IndexError`/`TypeError` 等）并为非核心清理/硬件探针/回调边界接入标准库 `logging`；抽离 `RecordingController._release_writer_best_effort` 消除 3 处重复释放块；拆出 `core/services/benchmark_workers.py` 保持 `recording_benchmark.py` ≤ 600 行
- [x] **Batch 5 — 桌面端与分析脚本 Fail-Fast 治理（`apps/tk/` + `analysis/` 16 文件 32 处 `silent_except` 清零）**：
  - 全量治理 Tk 控件/控制器与分析探针异常捕获，生产代码基线清零；收口 `widgets.focus_window`、`ExamController._run_cleanup`、`VIDEO_SUFFIXES`；拆出无 `tkinter` 依赖的 `apps/tk/controllers/session_config.py` 与 `analysis/offline_matching_report.py`
- [x] **Batch 6 — 测试契约债务清零（`.harness-baseline.json` 降至 0）**：
  - 消除 2 处 `test_private_import` 与 6 处 `test_vacuous_assertion`，`entry_ceiling` 归零（`square check .` 0 registered violations）
- [x] **Batch 7 — 批处理、离线分析与模拟脚本去重与降体量（全仓生产模块 0 个 > 600 行）**：
  - 导出 `core.pose.as_landmark_objects` 消除重复 `_RowView`/`_Pt`；`bench_annotate_yolo.py` 复用 `BODY_CONNECTIONS`；新建 `analysis/yolo_report.py`、`analysis/calibration_stats.py`、`batch/body_core_compare.py`、`scripts/exam_sim_harness.py`；全仓 `module_budget` 预警归零（0 warnings）
- [x] **Batch 8 — 自动化防回归门禁固化与文档收口**：
  - 补齐 `ruff.toml`（`ruff check core apps batch analysis scripts` 0 错）、锁定 `.harness.json` `ratchet_ceiling: 0` 与 `atomic_io_allowed_paths`
  - 扩充 `tests/test_architecture.py` 原语守护（`_MEIPASS` 单一入口仅允许 `core/foundation/paths.py`）
  - 同步 `AGENTS.md` 代码地图与 `change.md`

## 二、待确认事项（需产品/重大架构决策，本分支不擅自变更）

- [?] **P-1：实验性 YOLO 后端是否下线归档**
  - 现状：`core/pose/backends/yolo/`（~1,100 行）、`core/pose/backends/router.py`、`batch/batch_dual_compare.py --backend yolo` 及 `analysis/*yolo*` 已在 S5/S6 决议中裁定“默认链路保持 MediaPipe、UI/CLI No-Go”，但保留了 reopen 门禁与契约测试。
  - 决策点：继续保留作为离线研发通道，或整体迁出/归档以大幅降低维护面？
- [?] **P-2：历史文档断言型测试（`test_s3_calibration.py`、`test_s5_*`、`test_s6_*`、`test_tracking_issue_sync.py`）的存废**
  - 现状：上述测试直接读取 `docs/*.md` 做字符串断言，触发 `square check` 约 20 条 `[WARNING][test_ungrounded_case]`，与 `specs/engineering_contract.md` 禁直读自然语言文档原则存在历史遗留冲突。
  - 决策点：随 YOLO 决策归档删除，或保留作为项目治理审计记录？
- [?] **P-3：测试套件超 800 行文件拆分与私有方法直调清理（`square check` 约 60 条测试侧 warning）**
  - 现状：7 个测试文件超过 800 行（最大 `test_recording_postprocess.py` 1,897 行），另有 3 个临时命名测试文件（`test_adversarial_m1.py`、`test_m2_adversarial_stress.py`、`test_benchmark_probes.py`）及约 40 处测试直调私有方法 warning。
  - 决策点：可在核心生产债务清零后作为独立测试治理专项分批推进。
- [?] **P-4：`core/foundation/diag.py` 与标准 `logging` 两条观测通道是否统一**
  - 现状：系统存在 `diag.event(...)`（JSONL 结构化录制/摄像头事件）与标准库 `logging`（业务/错误日志）两套观测通道；两者目前分工清晰（机器解析指标 vs 运维排错日志），若要合并需确认离线性能分析脚本对 JSONL 格式的依赖。
- [?] **P-5：`main (a7caf10)` 基线已存在的 3 项非门禁测试失败**
  - `tests/test_evidence_contract.py::test_unpaired_front_punch_does_not_change_combination_evidence_number`（证据编号 `{1, 2} == {1}`）
  - `tests/test_packaging_build_info.py::test_feedback_config_example_matches_current_defaults`（`packaging/pyinstaller/attachments/feedback_config.example.json` 落后于当前 `FeedbackConfig` 默认值）
  - `tests/test_packaging_build_info.py::test_source_tree_has_all_feedback_icons_and_no_build_info`（当前 `assets/feedback/` 含 18 个图标，断言预期 24）
  - 决策点：均涉及业务规则配置或交付产物清单，需单独按业务意图修复，不在架构治理分支顺手篡改断言。
