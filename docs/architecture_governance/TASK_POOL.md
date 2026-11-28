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
- [x] **Batch 9 — Batches 0–8 独立复审补漏、打包 Spec 对齐与 BOM/文档修正**：
  - 补齐 `CompareDialog.focus` 与 `TemplateBuilderDialog.focus` 迁移至 `focus_window`
  - 消除 `recording_benchmark.py` 重复常量 `SESSION_START_S`；加固 `host.py::desktop_dir` 对 `ctypes.ArgumentError`/空指针边界的处理
  - 同步 `packaging/pyinstaller/app_ui_onefile.spec` 的 `hiddenimports`（补入新拆出的 7 个 UI 可达子模块，保持 YOLO 排除）
  - 清除 4 个顶层 `__init__.py` 的 UTF-8 BOM；修正 `ADRS.md` 与 `TASK_POOL.md` P-5 漂移
- [x] **Batch 10 — 模型注册表 SSOT 与核心库死调试代码/`print()` 清除**：
  - 在 `core/pose/models.py` 抽离 `find_model_spec`/`is_model_installed`，消除 `engine.py`/`steps.py`/`recording.py`/`benchmark.py` 重复模型查找与 `HAND_MODEL_URL` 硬编码；消除 `engine.py` `print()` 并接入 `atomic_target` 原子落盘
  - 消除 `punch_events.py::straight_reference` 与 `hook_events.py::hook_reference` 10 语句结构克隆（统一为 `ArmMotionReference`/`arm_motion_reference`）
  - 将 `kick_quality.py::_demo()`（100L 死调试代码 + `print()`）转为真实 pytest 套件 `tests/test_kick_quality.py`
- [x] **Batch 11 — 报告/界面 Style A 视觉令牌 SSOT 与 Tk MVC 单向解耦**：
  - 在 `core/reporting/practice_types.py` 建立唯一 `STATUS_STYLE`（`core/reporting/__init__.py` 导出），供 HTML 图标与 Tk 结果页 `STYLE_A`/`HeaderCard` 共同消费
  - 消除全部 3 处 `apps/tk/controllers/ → apps/tk/views/` 逆向依赖（`NO_SECOND_CAMERA`、`READY_TEXT`、`EMPTY_SCORES`）并将纯函数 `row_values` 归位至 `exam_rules.py`（使 `tests/test_exam_panel.py` 11 项控制器测试可在无头环境运行通过）
- [x] **Batch 12 — 媒体时钟常量、批处理视频扫描与离线样本读取 SSOT**：
  - 统一 `NS_PER_S` 至 `core/media/frames.py`（`frame_clock.py`/`pacing.py` 复用）；抽离 `core/media/segment_layout.py::iter_videos` 收口 4 个批处理模块 5 处目录扫描；`spike_yolo_baseline.py` 复用 `bench_annotate_cases.load_samples`
- [x] **Batch 13 — 自动化防回归门禁增强与全量收口复审**：
  - 在 `tests/test_architecture.py` 新增 6 项机器防回归守护（`"feedback_config.json"` 单一入口、Tk `controllers ↛ views`、`core/` 禁 `print()`、`core/evaluation/` 禁私有关键点可见性比较、源码禁 UTF-8 BOM，连同 Batch 8 的 `_MEIPASS` 守护）
  - 锁定 `.harness.json` `subprocess_allowed_paths` 至 7 个真实边界模块；同步 `AGENTS.md`、`change.md` 与治理文档并完成全量非 Tk 回归复验
- [x] **Batch 14 — 模型注册表 SSOT 补漏、基准控制器无 Tk 解耦与浅封装清理**：
  - 删除 `recording_status.py::build_preflight_context` 浅封装并接入 `VIEW_LABELS`；`recording.py`/`benchmark.py` 直接复用 `core.pose.is_model_installed` 切断 `benchmark.py → recording.py → tkinter` 耦合，解锁 `tests/test_tk_benchmark.py` 10 项无头测试实跑通过
  - `pose_model_path` 归口查注册表、`_ensure_file` 增补 0 字节下载拒止与原子落盘测试，迁移 `spike_yolo_baseline.py` 与 `bench_annotate_yolo.py`
- [x] **Batch 15 — Style A 视觉与复核标签 SSOT 收口及残留静默异常治理**：
  - `core/reporting/practice_types.py` 新增导出不可变 `REVIEW_LABELS` 收口 3 处重复；补全 `timeline.py`、`review_box.py`、`action_bar.py` 与 `scripts/generate_feedback_icons.py` 消费 `STATUS_STYLE`/`STYLE_A`（HTML 黄金快照零漂移）
  - 治理 `core/live/stages.py`、`core/media/camera/devices.py`、`core/reporting/html/renderer.py`、`apps/tk/controllers/exam.py`、`apps/tk/views/{exam_window,practice_history}.py`、`batch/batch_export_skeleton.py` 7 处残留静默降级 `except Exception:`
- [x] **Batch 16 — 批处理执行/CSV/评分 SSOT、打包 Spec 修复与门禁增强**：
  - `run_in_order` 与 `write_dict_csv` 统一归位 `batch/backend_options.py`（消除 `batch_dual_compare → body_core_compare` 反向依赖与 4 处 CSV/线程池重复）；`calibration_stats.py` 与 `offline_matching_profile.py` 复用 `core.evaluation.score_from_avg_cost`
  - 移除 `app_ui_onefile.spec` 失效条目 `"core.evaluation.rules.formal_v1"` 并消除 `SyntaxWarning`；清除 `tests/__init__.py` UTF-8 BOM；`tests/test_architecture.py` 增补 spec `hiddenimports` 有效性/禁 YOLO 守护、链式下标可见性检测与含 `tests/`/`packaging/` 的全仓无 BOM 守护
- [x] **Batch 17 — CI/本地格式与 Lint 门禁闭环、边界加固及治理文档准确性收口**：
  - 落地增量格式检查脚本 `scripts/check_format.py`（支持 40/64 位全 0 SHA 空树、上游分叉 `merge-base`、`--head` 目标提交快照隔离、`--diff-filter=ACMR` 排除已删除文件、`-z` UTF-8 中文/空格/`-` 文件名、Windows `cp1252` 安全 UTF-8 输出、`-` 选项注入拒止与保留错误码优先级的防 Windows 命令行超限分批）并登记至 `.harness.json` `subprocess_allowed_paths`（8 处合法子进程边界）；在 `ruff.toml` 锁定 `required-version = "==0.14.3"` 与 `line-ending = "auto"`
  - 更新 `.github/workflows/gates.yml` 接入 `scripts/check_format.py` 增量格式检查、`ruff check core apps batch analysis scripts packaging` 静态 Lint 检查与 `tests/test_check_format.py` 格式门禁自测（不改动 798 行的 `tests/test_architecture.py`）
  - 补充 `ARCHITECTURE_MAP.md` §4.1 第 5 条关于 `usable_template` 与 `_default_writer_factory` 非重复实现的复核注记，并同步 `AGENTS.md`、`ADRS.md`、`PROGRESS.md`、`TASK_POOL.md` 与 `change.md`

## 二、待确认事项（需产品/重大架构决策，本分支不擅自变更）

- [?] **P-1：实验性 YOLO 后端是否下线归档**
  - 现状：`core/pose/backends/yolo/`（~1,100 行）、`core/pose/backends/router.py`、`batch/batch_dual_compare.py --backend yolo` 及 `analysis/*yolo*` 已在 S5/S6 决议中裁定“默认链路保持 MediaPipe、UI/CLI No-Go”，但保留了 reopen 门禁与契约测试。
  - 决策点：继续保留作为离线研发通道，或整体迁出/归档以大幅降低维护面？
- [?] **P-2：历史文档断言型测试（`test_s3_calibration.py`、`test_s5_*`、`test_s6_*`、`test_tracking_issue_sync.py`）的存废**
  - 现状：上述测试直接读取 `docs/*.md` 做字符串断言，触发 `square check` 约 20 条 `[WARNING][test_ungrounded_case]`，与 `specs/engineering_contract.md` 禁直读自然语言文档原则存在历史遗留冲突。
  - 决策点：随 YOLO 决策归档删除，或保留作为项目治理审计记录？
- [?] **P-3：测试套件超 800 行文件拆分与私有方法直调清理（`square check` 约 60 条测试侧 warning）**
  - 现状：8 个测试文件超过 800 行（最大 `test_recording_postprocess.py` 1,897 行），另有 3 个临时命名测试文件（`test_adversarial_m1.py`、`test_m2_adversarial_stress.py`、`test_benchmark_probes.py`）及约 40 处测试直调私有方法 warning。
  - 决策点：可在核心生产债务清零后作为独立测试治理专项分批推进。
- [?] **P-4：`core/foundation/diag.py` 与标准 `logging` 两条观测通道是否统一**
  - 现状：系统存在 `diag.event(...)`（JSONL 结构化录制/摄像头事件）与标准库 `logging`（业务/错误日志）两套观测通道；两者目前分工清晰（机器解析指标 vs 运维排错日志），若要合并需确认离线性能分析脚本对 JSONL 格式的依赖。
- [?] **P-5：`main (a7caf10)` 基线已存在的 5 项非门禁测试失败**
  - `tests/test_evidence_contract.py::test_unpaired_front_punch_does_not_change_combination_evidence_number`（证据编号 `{1, 2} == {1}`）
  - `tests/test_feedback_report_adversarial.py::TestLargeEvidenceSimulation::test_max_images_capping_and_thumbnail_downsampling`（嵌入图片数 `16 == 8`）
  - `tests/test_feedback_report_adversarial.py::TestMalformedRecordRobustness::test_string_side_offset_seconds_graceful`（HTML 缺少 `"0.000s"`）
  - `tests/test_packaging_build_info.py::test_feedback_config_example_matches_current_defaults`（`packaging/pyinstaller/attachments/feedback_config.example.json` 落后于当前 `FeedbackConfig` 默认值）
  - `tests/test_packaging_build_info.py::test_source_tree_has_all_feedback_icons_and_no_build_info`（当前 `assets/feedback/` 含 18 个图标，断言预期 24）
  - 决策点：均经实测在 `main (a7caf10)` 基线即已失败，涉及业务规则配置、报告渲染语义或交付产物清单，需单独按业务意图修复，不在架构治理分支顺手篡改断言。
