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
- [x] **Batch 18 — P-1 至 P-5 决议落地、历史文档断言测试清理与 P-5 五项基线失败全量闭环**：
  - **P-2 落地**：删除 `tests/test_s6_default_switch_decision.py`、`tests/test_tracking_issue_sync.py`、`tests/test_s5_cli_no_go.py`、`tests/test_s5_ui_no_go.py`、`tests/test_s5_hybrid_decision.py`（共 5 份过时决策文档测试）及 `test_s3_calibration.py`、`test_s5_gpu_recheck.py` 中共 15 项直读 `docs/*.md` 字面断言；将 3 项真实代码入口契约测试（CLI/Tk MediaPipe-only 表面与无 Hybrid 运行路径）迁入 `tests/test_backend_routing_contract.py`，保留 `test_s3_calibration.py`、`test_s5_gpu_recheck.py`、`test_s5_hands_toggle.py`、`test_s5_offline_profile.py`、`test_s5_realtime_latest_frame.py` 全部真实代码测试（`square check .` 警告 130→112）
  - **P-5 落地**：
    1. **HTML 报告全量正侧截图**：`core/reporting/html/renderer.py::render_html_report` 默认 `max_images: int | None = None`（默认按问题全量内嵌、不再以 12/8 张截断，仍支持显式 `max_images` 限额）；`core/evaluation/rules/evidence.py::build_rule_evidence` 直接依据 `outcome.spec.view`（双视角 `any` 规则在练习/考试/batch 统一跳过，免去额外参数透传）在双摄场景下为单视角规则补充同采样时刻的另一视角 `observation` 画面（含 `NaN`/1-ULP 丢帧/非重叠时间接缝守卫，不改规则结论与权重，缺路/遮挡/失同步优雅省略）；`core/reporting/evidence_selection.py` 令 HTML 与 Tk 统一按 `reference_for` 择优配对同刻正侧画面（单帧伴随漏检时优先选后续同刻成对帧、拒绝悬空错配）；刷新 `tests/fixtures/report_html/evidence_images.html`（第 7 项恢复完整正侧两图，其余 13 份 HTML 黄金零漂移）并同步 `test_feedback_report_adversarial.py`、`test_evidence_budget.py`、`test_evidence_contract.py`
    2. **组合未配对前手独立事件契约**：同步 `tests/test_evidence_contract.py::test_unpaired_front_punch_does_not_change_combination_evidence_number` 对齐 `7e9d2e0` 独立基础事件序号（`front_straight` `{1, 2}`、`rear_straight` `{1}`）与组合计次/步法 `{1}` 契约
    3. **异常时间偏移健壮性**：加固 `core/reporting/timing_diagnostics.py` 拒绝 `bool`/`NaN`/`Inf` 与非法字符串（不崩溃、不伪造 `0.000` 偏移），同步 `test_string_side_offset_seconds_graceful` 与 `test_timing_diagnostics.py`
    4. **交付配置样例同步**：同步 `packaging/delivery/feedback_config.example.json` 对齐当前 `FeedbackConfig` 全部 64 项默认字段（不含 `pose_variant`）
    5. **反馈状态图标基线同步**：对齐 `ea9470f` 废除 `pending_rule` 后的三态 18 图标契约，更新 `test_source_tree_has_all_feedback_icons_and_no_build_info` 校验精确 18 枚图标且无残留文件
- [x] **Batch 19 — PR #72 第一轮审查闭环修复（P0-1～P0-3、P1-1～P1-8 与 Windows CI 路径断言修复）**：
  - **P0-1 模型就位与原子并发下载单源收口**：`core/pose/models.py` 统一就位判据（`is_file() and st_size > 0`）、新增 `pose_model_spec`/`hand_model_spec`/`ensure_model_installed` 与按路径互斥锁+超时+代理+`Content-Length`+0 字节拒止+`atomic_target` 唯一实现；`core/pose/engine.py` 移除私造 `_ensure_file`/`_pose_model_url`，`create_engine(..., download=False)` 严禁联网并同时校验姿态与开启手部时的手部模型；`app_ui_onefile.spec` 从 `MEDIAPIPE_MODELS` 派生打包模型列表；`apps/tk/self_check.py::block_network` 补封 `OpenerDirector.open`
  - **P0-2 跨入口 CSV 写出下沉 L0 与 P1-7 并发快败**：在 `core/foundation/csv_io.py` 建立唯一 `write_dict_csv`（自动建父目录、UTF-8-SIG、异构键保序合并、空表表头契约、默认 `extrasaction="raise"`），迁移全仓 `batch/*` 与 `analysis/*` 并删除分叉实现；`batch/backend_options.py::run_in_order` 异常时 `shutdown(wait=True, cancel_futures=True)` 快速取消排队任务
  - **P0-3 残留核心常量/跨 L4 预算/有效性判据收口与门禁扩围**：跨 L4 录制与站位预算（`RECORDING_QUEUE_CAPACITY`/`WRITER_OPEN_TIMEOUT_S`/`PRESENCE_INTERVAL_S`）下沉 L1 `core/media/frames.py` 并删除末端对账测试；全仓清零残留 `VIEW_LABELS`/`REVIEW_LABELS`/`NS_PER_S`/`IDLE_PHASES`/`video_filetypes()`/`YOLO_REALTIME_TARGET_POLICY`/`BODY_CORE_V1.source_indices` 副本与 `calibrate_body_core.py` 私有可见性比较（`derive_valid_mask(..., strict=...)`）；`tests/test_architecture.py`（保持 800 行）新增 `view_labels_literal` 并将 `raw_visibility_compare` 扩围至全仓非权威模块
  - **P1-1 / P1-2 & Windows CI**：`core/media/segment_layout.py::iter_videos` 仅对相对扫描根的子目录段匹配 `skip_keywords` 并拒止裸 `str`/`bytes`；`scripts/check_format.py` 归一化 `--root` 至 Git 顶层、加 `--no-renames`、经 `--raw` 仅保留 `100644`/`100755` 普通文件跳过符号链接与 gitlink；修复 `tests/test_check_format.py` Windows `\` 路径分隔符断言失败并补齐 `git mv`/软链/子目录 `--root` 测试
  - **P1-3 / P1-4 双摄 `unable` 伴随图与单趟升序批量取帧**：`core/evaluation/rules/evidence.py` 仅排除已产出 `reference` 的视角，确保 `paired=True` 规则因遮挡或帧率微差判 `unable` 时保留另一视角 `observation` 画面（`evidence_selection.py` 保持 `reference` 配对优先）；新增 `VideoSource.iter_at`/`iter_frames_at` 与 `annotate_evidence_frame`/`iter_evidence_raw_frames`，`_EvidenceEmbedder.prepare` 改为按视频唯一帧号升序单趟读取并按需 `.copy()` 绘制，消除单 GOP 重复重开与同帧重解
  - **P1-5 / P1-6 异常边界、Tk 弹窗与无头单测守卫**：加固 `format_local_datetime`（`OverflowError`/`OSError`）、`timing_diagnostics`/`sanitize.safe_float`（`10**400` `OverflowError`）、`diag._write`/`event`（已关闭 `stderr` 回退 `desktop.log` 且隔离 `DEBUG` `StreamHandler` `ValueError`）与 `ExamScorebook`/`ScorebookRegistry.close_all()`（`ILLEGAL_CHARACTERS_RE` 清洗、非 `OSError` 记录与 `finally` 无条件 `close()`）；修复 `CompareDialog`/`TemplateBuilderDialog` 模态返回后窗口销毁 `TclError` 竞态，为 `ExamWindow`/`HistoryWindow` 接入 `focus_window` 并修复 `ExamHostAdapter.open` 已关闭面板重开；统一全仓 8 个 Tk 测试文件 `pytest.importorskip("tkinter")` 实现无头收集零错误
  - **P1-8 配置与治理文档事实同步**：`ruff.toml` 统一收口全部 13 个 `sys.path` 入口脚本并清除 28 处行内 `# noqa: E402`；同步 `AGENTS.md`、`docs/architecture_governance/{ADRS,ARCHITECTURE_MAP,PROGRESS,TASK_POOL}.md` 与 `change.md`消除与 HEAD 矛盾

## 二、待确认事项决议归档（均已由用户明确决策）

- [x] **P-1：实验性 YOLO 后端是否下线归档 — 决议：保留**
  - 用户确认继续保留 `core/pose/backends/yolo/`、`core/pose/backends/router.py`、`batch/batch_dual_compare.py --backend yolo` 及 `analysis/*yolo*` 作为离线研发通道（默认路径与 UI/CLI 维持 MediaPipe-only 契约不变）。
- [x] **P-2：历史文档断言型测试的存废 — 决议：删除（已于 Batch 18 闭环）**
  - 已删除全部 15 项直读 `docs/*.md` 的字符串断言与 5 份过时文档审计测试文件，3 项真实代码表面守护迁入 `tests/test_backend_routing_contract.py`，未误删任何真实代码契约测试。
- [x] **P-3：测试套件超 800 行文件拆分、临时命名测试与私有方法直调 warning — 决议：暂不处理**
  - 用户确认当前暂不拆分或重构测试侧 warning，保持既有测试结构稳定。
- [x] **P-4：`core/foundation/diag.py` 与标准 `logging` 两条观测通道是否统一 — 决议：不合并**
  - 用户确认保持两条通道职责分离（`diag.event(...)` 负责 JSONL 结构化录制/摄像头性能事件，`logging` 负责业务与错误排错日志）。
- [x] **P-5：`main (a7caf10)` 基线已存在的 5 项非门禁测试失败 — 决议：全量修复（已于 Batch 18 闭环）**
  - `tests/test_feedback_report_adversarial.py::TestLargeEvidenceSimulation::test_max_images_capping_and_thumbnail_downsampling`：按用户“有多少问题就给多少张（double，正侧都要）”改造为默认不设总图数上限且双摄单视角检查补充同刻另一视角观测图，显式 `max_images` 预算仍保留。
  - `tests/test_evidence_contract.py::test_unpaired_front_punch_does_not_change_combination_evidence_number`：同步对齐 `7e9d2e0` 独立基础事件编号与组合计次契约。
  - `tests/test_feedback_report_adversarial.py::TestMalformedRecordRobustness::test_string_side_offset_seconds_graceful`：加固 `timing_diagnostics.py` 数值边界并同步无伪造零值契约。
  - `tests/test_packaging_build_info.py::test_feedback_config_example_matches_current_defaults`：同步 `packaging/delivery/feedback_config.example.json` 至当前 `FeedbackConfig` 默认值。
  - `tests/test_packaging_build_info.py::test_source_tree_has_all_feedback_icons_and_no_build_info`：对齐 `ea9470f` 废除 `pending_rule` 后的 18 图标三态清单。
