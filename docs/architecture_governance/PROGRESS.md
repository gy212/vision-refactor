# 架构治理进度记录（Progress Log）

- **工作分支**：`refactor/arch-governance`（隔离 worktree：`outputs/arch-governance`）
- **基线提交**：`a7caf10`（`main`）

## 核心健康度指标追踪

| 指标 | Baseline (`a7caf10`) | 当前值 | 目标 |
|---|---:|---:|---:|
| `.harness-baseline.json` 登记键 / 违规总数 | 57 键 / 82 条 | **0 键 / 0 条（全仓清零）** | 0 键 / 0 条 |
| `tests/test_architecture.py` 违规 | 0 | 0 | 0 |
| `module_budget` 预警（> 600 行生产模块） | 8（`core/` 4 + `analysis/scripts` 4） | **0（全仓生产模块清零）** | 0 |
| `ruff check` 错误（非 `E402` 入口壳） | 32（8 `F821`, 14 `F401`, 9 `E731`, 1 `F841`） | **0** | 0 |
| `ruff check` `E402`（入口 `sys.path`） | 18 | **0（已纳入 `ruff.toml` 显式管理）** | 纳入 `ruff.toml` 显式管理 |
| CI 门禁测试（golden + contract + arch） | 63 passed | **68 passed（新增 5 项架构守护与自检，0 warnings）** | 全绿零漂移 |
| `apps/tk/controllers/ → views/` 逆向依赖 | 3 处 | **0（机器防回归锁定）** | 0 |
| `core/` 内 `print()` / 生产源码 UTF-8 BOM | 2 处 `print()` / 4 处 BOM | **0 / 0（机器防回归锁定）** | 0 / 0 |

## 批次执行流水

### Batch 13 — 自动化防回归门禁增强与全量收口复审
- **内容**：
  1. 在 `tests/test_architecture.py` 新增 `"feedback_config.json"` 单一入口原语守护及 4 项零容忍架构测试：`test_tk_controllers_do_not_import_views`、`test_core_does_not_call_print`、`test_evaluation_uses_derive_valid_mask_not_raw_visibility`、`test_no_utf8_bom_in_production_modules`。
  2. 在 `.harness.json` 锁定 `subprocess_allowed_paths` 至 7 个合法子进程边界（`ffmpeg.py`、`mjpeg_writer.py`、`writer.py`、`announcer.py`、`benchmark_dialog.py`、`bench_annotate_metrics.py`、`build_info.py`）。
  3. 同步 `AGENTS.md`、`change.md`、`ADRS.md`（ADR-005、ADR-006）、`TASK_POOL.md` 与 `PROGRESS.md`。
- **验证**：`square check .`、`ruff check core apps batch analysis scripts`、`ruff format --check`（全部本分支改动/新增 `.py` 文件）、`git -c core.whitespace=cr-at-eol diff --check main HEAD`、`scripts/sim_exam_flow.py`（37/37 `SIMULATION_OK`）、CI 门禁（68 passed）及全量可收集非 Tk pytest 套件零回归通过。

### Batch 12 — 媒体时钟常量、批处理视频扫描与离线样本读取 SSOT
- **内容**：
  1. 在 `core/media/frames.py` 定义并导出唯一 `NS_PER_S = 1_000_000_000`，消除 `core/media/frame_clock.py` 与 `core/media/pacing.py` 重复定义。
  2. 在 `core/media/segment_layout.py` 新增并由 `core/media/__init__.py` 导出 `iter_videos(root, *, recursive=False, skip_keywords=())`，收口 `batch/batch_export_skeleton.py`、`batch/batch_tech_eval.py`、`batch/batch_dual_compare.py`（2 处）与 `batch/body_core_compare.py` 全部 5 处视频目录扫描，移除冗余 `_iter_videos`/`_should_skip` 及 `tests/test_batch_backend_args.py` 中 3 处 `_iter_videos` 桩函数。
  3. `analysis/spike_yolo_baseline.py::load_samples` 改复用 `analysis/bench_annotate_cases.py::load_samples`，消除重复的样本清单 JSON 解析；在 `tests/test_segment_recording.py` 补充 `iter_videos` 单测。
- **验证**：`square check .`、`ruff check`、`ruff format --check`、CI 门禁 + `test_media_pacing.py` + `test_segment_recording.py` + `test_batch_backend_args.py` + `test_yolo_analysis_artifact_metadata.py` 全绿。

### Batch 11 — 报告/界面 Style A 视觉令牌 SSOT 与 Tk MVC 单向解耦
- **内容**：
  1. 在 `core/reporting/practice_types.py` 定义不可变 `STATUS_STYLE`（关联 `STATUS_LABELS` 与 4 态前景/底色/边线令牌）并由 `core/reporting/__init__.py` 导出；`core/reporting/html/icons.py`、`apps/tk/views/practice_result/style.py` 与 `header.py` 统一消费该唯一来源（HTML 黄金快照零字节漂移）。
  2. 彻底清除 `apps/tk/controllers/ → apps/tk/views/` 全部剩余逆向依赖：`NO_SECOND_CAMERA` 归位至 `apps/tk/controllers/cameras.py`、`READY_TEXT` 归位至 `apps/tk/controllers/practice.py`、纯表格行格式化 `row_values` 归位至 `apps/tk/controllers/exam_rules.py`（各视图原名继续导出保持 100% 兼容）。
  3. `tests/test_exam_panel.py` 迁移至 `apps.tk.controllers.exam_rules.row_values`，使该套件全部 11 项纯控制器测试摆脱 `tkinter` 隐式耦合，可在无头环境直接通过。
- **验证**：`square check .`、`ruff check`、`ruff format --check`、CI 门禁 + `test_report_html_golden.py` + `test_feedback_report.py` + `test_feedback_html_export.py` + `test_exam_panel.py`（除 1 项真实 Tk 窗口用例外全部通过）全绿。

### Batch 10 — 模型注册表 SSOT、手臂参考克隆消除与核心库 `print()`/死代码清零
- **内容**：
  1. `core/pose/models.py` 新增并由 `core/pose/__init__.py` 导出 `find_model_spec` 与 `is_model_installed`；消除 `core/pose/engine.py` 硬编码 `HAND_MODEL_URL` 与重复遍历 `MEDIAPIPE_MODELS`，并将 `_ensure_file` 改为 `logging.info` + `atomic_target` 原子落盘；同步迁移 `core/recording/steps.py`、`apps/tk/controllers/recording.py` 与 `apps/tk/controllers/benchmark.py` 消除硬编码模型文件名与重复查找。
  2. 在 `core/evaluation/punch_events.py` 抽离统一 `ArmMotionReference`、`arm_motion_landmarks`、`arm_motion_reference`，消除 `hook_events.py::hook_reference` 与 `straight_reference` 的 10 语句结构克隆（保留原名与文案兼容）。
  3. 删除 `core/evaluation/scoring/kick_quality.py` 中 100 行死调试函数 `_demo()` 及 `print()`（`core/` 全域 0 处 `print()`），将其全部几何评分校验迁移为正式自动化回归测试 `tests/test_kick_quality.py`。
  4. 同步将 `apps/tk/controllers/recording.py` 中无 `tkinter` 依赖的计划构建、预检组装与状态格式化抽离至 `apps/tk/controllers/recording_status.py`（消除 `recording.py → status_panel.py` 逆向依赖并保持格式化后 ≤ 400 行 Tk 控制器预算，同步 `app_ui_onefile.spec`）。
- **验证**：`square check .`、`ruff check`、`ruff format --check`、CI 门禁 + `test_kick_quality.py` + `test_offline_desktop_paths.py` + `test_mediapipe_delegate_config.py` + `test_s5_hands_toggle.py` + `test_hook_and_step_rules.py` + `test_shared_motion_timing.py` + `test_recording_controller.py` + `test_recording_postprocess.py` + `test_tk_benchmark.py` 全绿。

### Batch 9 — Batches 0–8 独立复审补漏、打包 Spec 对齐与 BOM/文档修正
- **内容**：
  1. 对 Batches 0–8 全部改动执行独立复审、Deletion Test 与全量非 Tk 回归（1,552 passed，0 回归；确认 5 项失败均在 `main a7caf10` 基线即存在）。
  2. 补齐 Batch 5 遗漏的 2 处 `focus_window` 迁移（`apps/tk/views/compare_dialog.py`、`apps/tk/views/template_builder_dialog.py`）；消除 Batch 4 引入的重复常量 `SESSION_START_S`（`core/services/recording_benchmark.py` 改复用 `benchmark_workers.SESSION_START_S`）；加固 `core/foundation/host.py::desktop_dir` 对 `ctypes.ArgumentError` 与空指针边界的防护。
  3. 同步 `packaging/pyinstaller/app_ui_onefile.spec` 的 `hiddenimports`，补入 Batches 3–5 新拆出的 7 个 UI 可达子模块（保持 YOLO 链路排除）。
  4. 清除 `core/__init__.py`、`apps/__init__.py`、`batch/__init__.py`、`analysis/__init__.py` 4 处 UTF-8 BOM；修正 `ADRS.md`（ADR-002 与 ADR-005 状态）及 `TASK_POOL.md` P-5 基线清单。
- **验证**：`square check .`、`ruff check core apps batch analysis scripts`、`ruff format --check`、`pytest` CI 门禁 + `test_recording_benchmark.py` + `test_foundation_host` / `test_benchmark_probes.py` + `test_packaging_build_info.py`（除既有 2 项基线失败外全部通过）。

### Batch 8 — 自动化防回归门禁固化与文档收口
- **内容**：
  1. 锁定 `.harness.json`：`ratchet_ceiling: 0` 与 `atomic_io_allowed_paths: ["core/foundation/atomic_io.py"]`，固化零基线门禁。
  2. 补齐 `ruff.toml`（100 列、双引号、4 空格、`E4/E7/E9/F` 及 7 个 `sys.path` 入口脚本显式 `per-file-ignores`），实现 `ruff check core apps batch analysis scripts` 零错误。
  3. 在 `tests/test_architecture.py` 新增 `_MEIPASS` 单一入口原语守护（仅允许 `core/foundation/paths.py`）。
  4. 同步 `AGENTS.md` 代码地图与 `change.md` 变更记录，收口全部治理文档。
- **验证**：`square check .`（0 registered violations，0 `module_budget` warnings）；`ruff check core apps batch analysis scripts`（0 错）；`ruff format --check`（全部本分支改动/新增 `.py` 文件通过）；`git -c core.whitespace=cr-at-eol diff --check main HEAD`（0 错）；`scripts/sim_exam_flow.py`（37/37 `SIMULATION_OK`）；全套 CI 门禁与全部受影响非 Tk pytest 套件通过。

### Batch 7 — 批处理、离线分析与模拟脚本去重与降体量（全仓 0 个 > 600 行模块）
- **内容**：
  1. `core/pose/__init__.py` 导出 `as_landmark_objects`：消除 `analysis/offline_matching_profile.py` 与 `analysis/calibrate_body_core.py` 两份重复的 `_RowView`/`_Pt`（`offline_matching_profile.py` 612L→593L）；`analysis/bench_annotate_yolo.py` 改为复用 `core.pose.BODY_CONNECTIONS`。
  2. 新增 `analysis/yolo_report.py` 统一收口 `YOLO_ARTIFACT_METADATA`（源自 `core.pose.backends.yolo` 权威常量）、`collect_analysis_env()`、`write_dict_csv()` 与 Spike 导出/汇总；`analysis/spike_yolo_baseline.py` 复用 `core.pose.backends.yolo` 映射常量并降至 ≤ 450L；从 `analysis/calibrate_body_core.py` 拆出成对统计与输出模块 `analysis/calibration_stats.py` 并降至 ≤ 450L；同步修复 `analysis/bench_annotate_metrics.py` 对 `nvidia-smi` `PermissionError` 的捕获（`OSError`）。
  3. 从 `batch/batch_dual_compare.py` 拆出实验性 `body_core_v1` 批处理模块 `batch/body_core_compare.py`，消除重复的 `_jsonable`（复用 `core.foundation.to_jsonable`）与 `_VIDEO_SUFFIXES`（复用 `core.media.VIDEO_SUFFIXES`）；迁移 `tests/test_batch_backend_args.py` 与 `tests/test_yolo_analysis_artifact_metadata.py` 改用公开接口（顺带清除 9 条测试私调 warning）。
  4. 从 `scripts/sim_exam_flow.py` 拆出模拟驱动原语 `scripts/exam_sim_harness.py` 并抽离共用 `_make_exam`，满足模块与函数行数双预算。
- **验证**：`ruff check core/ apps/ batch/ analysis/ scripts/ --select F,E731` 全绿；`square check .` 通过（0 registered violations，0 `module_budget` warnings）；`scripts/sim_exam_flow.py` 37/37 `SIMULATION_OK`；12 套回归/架构/契约测试 **135 passed, 0 warnings**。

### Batch 6 — 测试契约债务清零（`.harness-baseline.json` 归零）
- **内容**：
  1. 清零 2 处 `test_private_import`：`tests/test_exam_roster.py` 改为通过公开入口 `import_roster_xlsx` 端到端验证 5 种数字格式；`batch/batch_dual_compare.py` 将 `write_pose33_jsonl` 明确为公开 JSONL 契约写出函数并迁移 `tests/test_shared_action_records.py`。
  2. 清零 6 处 `test_vacuous_assertion`：为 `test_camera_service.py`、`test_feedback_result_panel.py`（2 处）、`test_foundation_diag.py`、`test_packaging_build_info.py` 补全独立行为断言；将 `test_recording_benchmark.py` 的 `or True` 重言式替换为真实的摄像头池预热归还与二次接管验证。
  3. 将 `.harness-baseline.json` 归零（`entry_ceiling: 0`、`entries: {}`）。
- **验证**：`square check .` 通过（**0 registered violation(s)**）；73 项直接相关非 Tk 测试全绿；`test_feedback_result_panel.py` 通过语法编译（WSL 无 `tkinter`，UI 运行态待 Windows 环境复核）。另确认 `test_packaging_build_info.py` 中 2 项（`feedback_config.example.json` 漂移与 `check_feedback_icons == 24`）在 `main (a7caf10)` 基线上已存在失败。

### Batch 5 — 桌面端与分析脚本 Fail-Fast 治理（生产代码零基线债务）
- **内容**：
  1. 清零全仓剩余全部 16 个生产文件（`apps/tk/` 13 文件 + `analysis/` 3 文件）的静默吞异常（基线 24→8 键 / 38→8 条，**生产代码全域 0 基线违规**），补充结构化诊断日志并收窄异常类型。
  2. 在 `apps/tk/views/widgets.py` 抽离共用 `focus_window(win)` 收口多弹窗聚焦逻辑；在 `apps/tk/controllers/exam.py` 抽离 `_run_cleanup` 合并 8 处重复收尾块；将 `apps/tk/views/practice_controls.py` 硬编码视频后缀改为复用 `core.media.VIDEO_SUFFIXES`。
  3. 抽离无 `tkinter` 依赖的 `apps/tk/controllers/session_config.py`（`UiState`、`session_config`、`session_spec`、`clamp_workers`、`default_workers`、`next_rotation_cw`、`OccupancyPort`），保持 `apps/tk/controllers/session.py` ≤ 400 行并让相关配置单测可在无头环境运行；从 `analysis/offline_matching_profile.py` 拆出报表与计时原语 `analysis/offline_matching_report.py`。
- **验证**：`ruff check core apps/tk analysis/offline_matching_report.py analysis/offline_matching_profile.py --select F,E731,E402` 全绿；`square check .` 通过（基线 8 条，全在 `tests/`）；CI 门禁 + `test_clamp_workers` + `test_s5_hands_toggle` + `test_s5_offline_profile` + `test_s3_calibration` 共 87 passed。

### Batch 4 — 核心库 Fail-Fast 与可观测性治理（`core/` 零基线债务）
- **内容**：
  1. 逐点治理 `core/` L0–L5 全部 21 个文件的静默吞异常（基线 45→24 键 / 69→38 条，`core/` 全域清零）：窄化 `host.py`、`practice/session.py`、`workflows/presence.py` 异常边界，为其余非核心清理、硬件探测与外部回调边界接入 `logging.getLogger(__name__)` 结构化诊断日志。
  2. 抽离 `RecordingController._release_writer_best_effort` 合并 3 处重复的 writer 释放块；将录制性能测试工作线程原语拆至 `core/services/benchmark_workers.py`，保持 `recording_benchmark.py`（470L）与 `core/` 全域 0 个超 600 行模块。
- **验证**：`ruff check core` 全绿（0 错）；`square check .` 通过（基线 38 条，`core/` 0 项）；受影响 16 套 pytest 共 313 passed + 超时单测验证全绿。

### Batch 3 — 核心库 5 个超 600 行模块高内聚拆分与后端常量 SSOT 归一
- **内容**：
  1. `core/pose/extract.py`（790L→463L）拆出双摄并行原语模块 `core/pose/pair_extract.py`，保持 `resolve_engine_factory`/`extract_sequential` 单一构造点兼顾零漂移与测试打桩，全量迁移下游 4 处内部调用方与 `core/pose/__init__.py`。
  2. `core/pose/backends/router.py`（610L→454L）拆出纯契约模块 `core/pose/backends/contracts.py`，同步消除 `body_core.py`、`yolo/mapping.py`、`techeval/contract.py` 全部后端/YOLO 常量重复。
  3. `core/media/camera/pool.py`（692L→483L）拆出租约协议模块 `core/media/camera/lease.py`（`CameraLease` + `LeaseClaimMixin`），接口改为公开 `return_lease`/`restore_lease`。
  4. `core/recording/recorder.py`（617L→499L）拆出不可变值对象 `core/recording/segment_types.py`；`core/reporting/practice_model.py`（610L→455L）拆出只读模型 `core/reporting/practice_types.py`（消除 `evidence_selection.py` 的 `TYPE_CHECKING` 绕行）。
- **验证**：`core/` 全域 0 个 > 600 行模块（`module_budget` 警告 9→4）；`ruff check --select F,E731` 全绿；`square check .` 通过；344+ 回归测试与 CI 门禁全绿通过。

### Batch 2 — 消除全部嵌套三元与赋值 Lambda
- **内容**：
  1. 清零 `.harness-baseline.json` 全部 10 键（11 处）`anti_cheat_compression.nested_ternary`（`bench_annotate_metrics.py`、`practice_checks_dialog.py`、`practice.py`、`kick_quality.py`、`techeval/evaluate.py`、`yolo/adapter.py`、`evidence_selection.py`、`practice_model.py`、`reporting/text.py`），同步让 `practice_model.py` 复用 `VIEW_LABELS`。
  2. 在 `apps/tk/views/widgets.py` 抽取共用 `guarded_post(win, post)` 收口 4 个弹窗重复的 `winfo_exists()` 投递守卫；消除 `apps/tk/app.py`、`benchmark_dialog.py`、`template_builder_dialog.py`、`core/services/templates.py` 全部 9 处 `E731`；将 `close_extra_budget_s` 归位至 `apps/tk/shutdown.py` 保持 `apps/tk/app.py` ≤ 300 行。
- **验证**：`ruff check --select F,E731` 全仓 0 错；`square check .` 通过（基线 55→45 键 / 80→69 条）；CI 门禁 + 报告/黄金/证据测试 110 passed。

### Batch 1 — SSOT 归一与死导入/类型缺陷清理
- **内容**：
  1. `core/foundation/paths.py` 新增并导出 `bundle_root()` 统一解析 PyInstaller 冻结包根目录，`core/media/ffmpeg.py` 复用之，清零 `.harness-baseline.json` 全部 2 条 `fail_fast_defensive_getattr`（基线 57→55 键 / 82→80 条）。
  2. `core/media/segment_layout.py` 定义并导出不可变 `VIEW_LABELS` 收口 6 处重复；`core/workflows/exam/session.py` 导出 `IDLE_PHASES` 供 Tk 控制器复用；`core/workflows/practice/session.py` 复用 `core.recording.TERMINAL_STATUSES`；`batch/` 统一复用 `core.media.VIDEO_SUFFIXES`；`core/pose/landmarks.py` 新增 `landmark_px` 收口 3 处 `_pt2d` 且 `yolo/adapter.py` 复用 `angle_deg`。
  3. 删除 `core/workflows/exam/clip.py` 历史别名 `estimate_action_range_from_feature_seq`（迁移 2 处测试至 `core.evaluation.estimate_action_range_from_features`），解除 `core/services/__init__.py` 经 `templates.py` 中转导入并清除全仓所有 `F821`/`F401`/`F841` 及无效 `noqa`；抽离 `exam_rules.retest_resume_prompt` 保持 `apps/tk/controllers/exam.py` 格式化后 399 行。
- **验证**：`ruff check --select F821,F401,F841` 全绿；`square check .` 通过（80 基线违规）；CI 门禁 + 扩展单测 401 passed；`scripts/sim_exam_flow.py` 37/37 `SIMULATION_OK`。

### Batch 0 — 架构审计基线与治理文档初始化
- **内容**：完成全仓 274 模块（54,660 行）依赖图、状态所有权地图、技术栈与熵源盘点，建立 `ARCHITECTURE_MAP.md`、`ADRS.md`、`TASK_POOL.md`、`PROGRESS.md`。
- **基线验证**：`pytest tests/test_pose33_v3_golden.py tests/test_valid_mask_migration.py tests/test_tech_eval_contract.py tests/test_rule_availability.py tests/test_architecture.py -q`（63 passed）；`square check .`（PASS，82 基线违规，141 警告）。
