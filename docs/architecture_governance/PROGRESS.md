# 架构治理进度记录（Progress Log）

- **工作分支**：`refactor/arch-governance`（隔离 worktree：`outputs/arch-governance`）
- **基线提交**：`a7caf10`（`main`）

## 核心健康度指标追踪

| 指标 | Baseline (`a7caf10`) | 当前值 | 目标 |
|---|---:|---:|---:|
| `.harness-baseline.json` 登记键 / 违规总数 | 57 键 / 82 条 | **0 键 / 0 条（全仓清零）** | 0 键 / 0 条 |
| `tests/test_architecture.py` 违规 / 扫描模块数 | 0 / 274 | **0 / 289（57,385 行）** | 0 |
| `module_budget` 预警（> 600 行生产模块） | 8（`core/` 4 + `analysis/scripts` 4） | **0（全仓生产模块清零）** | 0 |
| `ruff check` 错误（非 `E402` 入口壳） | 32（8 `F821`, 14 `F401`, 9 `E731`, 1 `F841`） | **0** | 0 |
| `ruff check` `E402`（入口 `sys.path`） | 18 + 28 处行内 `# noqa: E402` | **0（全部 13 个入口脚本归口 `ruff.toml`，0 行内 `noqa`）** | 纳入 `ruff.toml` 显式管理 |
| CI 门禁测试（golden + contract + arch + format gate） | 63 passed | **81 passed（45 基准/契约 + 23 架构含 8 项新增守护 + 13 格式门禁，0 warnings）** | 全绿零漂移 |
| CI 静态规范强制执行（`gates.yml`） | 缺失 `check_format.py` 与 `ruff check` | **已闭环（增量格式 + `ruff check` + 格式门禁自测）** | 全绿零漂移 |
| `apps/tk/controllers/ → views/` 逆向依赖 | 3 处 | **0（机器防回归锁定）** | 0 |
| `core/` 内 `print()` / 仓库源码与测试 UTF-8 BOM | 2 处 `print()` / 5 处 BOM | **0 / 0（机器防回归锁定）** | 0 |
| `packaging/pyinstaller/app_ui_onefile.spec` 失效 hiddenimports / `SyntaxWarning` | 1 失效 + 1 警告 | **0 / 0（机器防回归锁定）** | 0 |
| `square check .` 警告数（含历史文档断言） | 141（含 18 条历史决策/文档断言） | **110（0 条文档字面断言，0 条生产模块预警）** | 持续收敛 |
| 全量可收集非 Tk 回归测试收集/受影响套失败数 | 5 failed（`main a7caf10` 既有） | **0 failed（1688/1693 无头零收集错误）** | 0 failed |

## 批次执行流水

### Batch 20 — PR #72 第二轮审查闭环修复（P0-1～P0-2、P1-1～P1-6）
- **内容**：
  1. **P0-1 模型下载代理与禁代理分支修复**：`core/pose/models.py` 移除硬编码 `DEFAULT_MODEL_PROXY = "http://127.0.0.1:7890"`，未设 `VISION_MODEL_PROXY` 时 `model_download_proxy()` 返回 `None`、`_url_opener` 返回标准 `build_opener()`（沿用 `HTTP_PROXY`/`HTTPS_PROXY`/系统代理或直连），显式设 `VISION_MODEL_PROXY=""` 或传 `proxy=""` 时使用 `ProxyHandler({})` 强制直连；`tests/test_offline_desktop_paths.py` 新增 `test_model_download_proxy_contract` 覆盖无代理直连、标准环境代理与强制直连场景。
  2. **P0-2 `VideoSource.iter_at` 游标复位与帧索引契约闭环**：`core/media/video_source.py` 抽离 `_parse_optional_frame_index` / `_validate_frame_index` / `_parse_frame_indices` 严格校验非布尔整型帧号（非整型抛 `TypeError`，负数在 `iter_at`/`iter_frames_at` 抛 `ValueError`、在 `read_at`/`read_frame_at` 返回 `None`），`VideoSource.iter_at` 入口通过 `_rewind_to_start`（必要时 `_reopen_capture`）归零游标并同步维护 `frames_scanned` 与 `CancelToken` 取消检查；推翻 `tests/test_feedback_report_adversarial.py` 中 `-3 -> 0` 同谋断言并新建 `tests/test_video_source_iter_at.py` 覆盖重复 `iter_at`、`read_at`/常规迭代后重入、寻帧回退重开、取消中断与负向索引边界。
  3. **P1-1 / P1-2 报告限额死因保真与反序列化加固**：`core/reporting/practice_types.py` 收紧 `finite_float` 仅接受 `(Real, str) if allow_str else Real` 并排除 `bool`（拦截 `np.bool_` 与 `bytes`），新增共享 `parse_nonneg_int`；`core/reporting/practice_model.py::_build_header` 复用其解析 `revision`（`Infinity`/`bool`/`0`/负数回退 `1`）；`core/reporting/evidence.py` 保留序列/数组关键点原样避免 `np.asarray` 暗转布尔值且不再对 `frame_idx` 强转 `int`；`core/reporting/html/renderer.py` 改用 `parse_nonneg_int`、移除 `_prefetch_batch` 负数钳位、在 `_collect_prefetch_batch` 预算窗口内预登记缺录像与无效帧并将 `data_uri` 的 `_failed_frames`/`_failed_keys` 与 `video_path` 判序移至 `max_images` 上限之前；同步更新 `tests/test_evidence_budget.py` 与 `tests/test_feedback_report_adversarial.py`。
  4. **P1-3 / P1-4 / P1-6 标定 CSV 固定列序、诊断落点与测试拆分**：`analysis/calibration_stats.py` 为 4 张标定 CSV 声明固定列序常量（`PAIRWISE_CSV_COLUMNS`、`CONF_SWEEP_CSV_COLUMNS`、`PER_SAMPLE_CSV_COLUMNS`、`MULTI_PERSON_GATE_CSV_COLUMNS`）并在 `write_calibration_outputs` 自动建目录后显式传入 `fieldnames`，确保空结果集也写出/覆写带 UTF-8-SIG 表头的空文件；`core/foundation/diag.py` 新增 `_desktop_log_path()`，非冻结源码态回退写入 `outputs/desktop.log`（冻结态保留 `<repo_root>/desktop.log`），`.gitignore` 增补 `/desktop.log`；将 L0 `write_dict_csv` 单测从 `tests/test_batch_backend_args.py` 拆出至新建 `tests/test_foundation_csv_io.py`，并在 `tests/test_s3_calibration.py` 与 `tests/test_foundation_diag.py` 补齐回归单测。
  5. **P1-5 Tk 模态阻塞关窗竞态全仓收口**：全量排查并补齐 `apps/tk/` 下 16 个控制器与视图模块（`app.py`、`exam.py`、`exam_host.py`、`practice.py`、`recording.py`、`session.py`、`template_pools.py`、`benchmark_dialog.py`、`compare_dialog.py`、`exam_window.py`、`practice_checks_dialog.py`、`practice_controls.py`、`practice_history.py`、`recording_panel.py`、`settings_dialog.py`、`template_builder_dialog.py`）在模态阻塞返回后及弹窗前的 `is_open()` / `exists()` / `_alive()` / `closing` 与 `parent=self.root` 守卫；在 `tests/test_tk_compare_settings.py` 与 `tests/test_exam_panel.py` 补充无头回归单测。
- **验证**：运行 `square check .`（0 registered violations，110 条存量 warning 未新增）、`scripts/check_format.py origin/main --head HEAD`、`ruff check core apps batch analysis scripts packaging`、`git -c core.whitespace=cr-at-eol diff --check origin/main HEAD`、CI 门禁全套 pytest、受影响全部无头回归套件（含 `tests/test_foundation_csv_io.py`、`tests/test_video_source_iter_at.py`）、全仓 `pytest --collect-only -k "not real_tk"`（**1688/1693 零收集错误**）与 `scripts/sim_exam_flow.py`；Windows 真机相机切换、`gates` CI 复跑与 `vision_ui.exe --offline-self-check` 待 Windows 环境复核。

### Batch 19 — PR #72 第一轮审查闭环修复（P0-1～P0-3、P1-1～P1-8 与 Windows CI 路径断言修复）
- **内容**：
  1. **P0-1 模型就位与原子并发下载单源收口**：`core/pose/models.py` 统一就位判据为 `is_file() and st_size > 0`（拒判同名目录与 0 字节文件），新增并由 `core/pose/__init__.py` 导出 `pose_model_spec`（未知变体抛 `ValueError`）、`hand_model_spec`、`ensure_model_installed` 与按规范化路径互斥锁 `_path_lock`（带超时、`VISION_MODEL_PROXY`、去空白 `Content-Length` 完整度校验 + `downloaded > 0` 0 字节拒止与 `atomic_target`）；`core/pose/engine.py` 移除私造 `_ensure_file`/`_pose_model_url`，`create_engine(..., download=False)` 同时校验姿态与 `enable_hands=True` 手部模型并严禁联网；同步迁移 `analysis/bench_annotate_yolo.py` 复用 `hand_model_spec()` 与 `is_model_installed`；`packaging/pyinstaller/app_ui_onefile.spec` 从 `MEDIAPIPE_MODELS` 派生打包清单；`apps/tk/self_check.py::block_network` 补封 `urllib.request.OpenerDirector.open`。
  2. **P0-2 跨入口 CSV 写出下沉 L0 与 P1-7 并发快败**：新建 `core/foundation/csv_io.py::write_dict_csv`（自动建父目录、UTF-8-SIG、异构键保序合并、空表表头策略、默认 `extrasaction="raise"`、拒止裸字符串 `fieldnames`）并由 `core/foundation/__init__.py` 导出，迁移全部 `batch/*` 与 `analysis/*` 并删除 `batch/backend_options.py`、`analysis/yolo_report.py`、`analysis/offline_matching_report.py` 分叉实现；`batch/backend_options.py::run_in_order` 异常路径显式调用 `executor.shutdown(wait=True, cancel_futures=True)` 取消排队 Future。
  3. **P0-3 残留核心常量/跨 L4 预算/有效性判据收口与门禁扩围**：将跨 L4 共用预算 `RECORDING_QUEUE_CAPACITY`、`WRITER_OPEN_TIMEOUT_S`、`PRESENCE_INTERVAL_S` 下沉 L1 `core/media/frames.py` 并删除末端对账测试 `test_production_limits_match_the_recording_worker`；全仓清除残留 `VIEW_LABELS`、`REVIEW_LABELS`、`NS_PER_S`、`IDLE_PHASES`、`video_filetypes()`、`YOLO_REALTIME_TARGET_POLICY`、`BODY_CORE_V1.source_indices` 硬编码与 `analysis/calibrate_body_core.py` 私有可见性比较（`derive_valid_mask(..., strict=...)`）；`tests/test_architecture.py`（800 行）新增 `view_labels_literal` 并将 `raw_visibility_compare` 扩围至全仓非权威模块。
  4. **P1-1 / P1-2 与 Windows CI 修复**：`core/media/segment_layout.py::iter_videos` 仅对相对扫描根的子目录段匹配 `skip_keywords` 并拒止裸 `str`/`bytes`；`scripts/check_format.py` 归一化 `--root` 至 Git 顶层、加 `--no-renames`、通过 `git diff --raw -z` 仅保留 `100644`/`100755` 普通文件跳过符号链接与 gitlink；修复 `tests/test_check_format.py` Windows `\` 路径分隔符断言失败并补齐暂存区 `git mv`、`.py` 软链与子目录 `--root` 单测。
  5. **P1-3 / P1-4 双摄 `unable` 伴随图与单趟升序批量取帧**：`core/evaluation/rules/evidence.py` 仅排除已产出 `reference` 的视角，使 `paired=True` 规则因遮挡或帧率微差判 `unable` 时保留另一视角同刻 `observation` 画面（同步 `evidence_selection.py` 优先 `reference` 配对及 `tests/test_rule_evidence_entries.py` 契约断言）；在 `core/media/video_source.py` 新增 `VideoSource.iter_at`/`iter_frames_at` 与 `core/reporting/evidence.py::annotate_evidence_frame`/`iter_evidence_raw_frames`，`_EvidenceEmbedder.prepare` 按视频唯一帧号升序单趟读取并按需 `.copy()` 绘制，8 秒 1080p@30fps 单 GOP H.264 双摄 78 图实测 `0.945s` 且零 `read_frame_at` 调用。
  6. **P1-5 / P1-6 异常边界、Tk 弹窗与无头测试守卫**：在 `core/reporting/practice_types.py` 收口共享 `finite_float`，加固 `format_local_datetime`、`timing_diagnostics`、`sanitize.safe_float`、`evidence.is_valid_point`、`evidence_selection`（`weight`/`timeSeconds`）、`practice_model._phase_times`、`renderer._parse_frame_index`、`diag._write`/`event`（含无 `.closed` 属性自定义流）与 `ExamScorebook`/`ScorebookRegistry.close_all()`（`ILLEGAL_CHARACTERS_RE` 清洗、非 `OSError` 记录与 `finally` 无条件 `close()`）；在 `apps/tk/views/widgets.py` 收口共享 `window_exists` 统一覆盖 7 类弹窗及 `guarded_post` 的 `TclError` 防护，修复 `CompareDialog`/`TemplateBuilderDialog` 模态返回竞态，为 `ExamWindow`/`HistoryWindow` 接入 `focus_window` 并修复 `ExamHostAdapter.open` 已关闭面板重开；统一全仓 8 个 Tk 套件 `pytest.importorskip("tkinter")` 实现无头收集零错误。
  7. **P1-8 配置与治理文档同步**：`ruff.toml` 统一管理全部 13 个 `sys.path` 入口脚本并清除 28 处行内 `# noqa: E402`；同步修正 `AGENTS.md`、`ADRS.md`、`ARCHITECTURE_MAP.md`、`PROGRESS.md`、`TASK_POOL.md` 与 `change.md`。
- **验证**：全部 8 类 PR #72 最小复现反例实跑清零；`square check .`（0 registered violations，0 `module_budget` warnings，总警告 112→110）、`scripts/check_format.py origin/main --head HEAD`、`ruff check core apps batch analysis scripts packaging`（0 错，0 行内 `noqa: E402`）、`git -c core.whitespace=cr-at-eol diff --check origin/main HEAD`（0 错）、CI 门禁全套 pytest（**81 passed**）、82 套受影响非 Tk 套件全绿、全仓 `pytest --collect-only -k "not real_tk"`（**1649/1654 零收集错误**）与 `scripts/sim_exam_flow.py`（37/37 `SIMULATION_OK`）；Windows 真实 Tk 相机切换、Windows CI `gates` 复跑与 PyInstaller `vision_ui.exe --offline-self-check` 待 Windows 环境复核。

### Batch 18 — 清理历史文档断言测试、修复 P-5 五项基线失败并落地双摄全量正侧报告截图
- **内容**：
  1. **P-2 历史文档断言清理（不误删真实代码契约）**：删除 `tests/test_s6_default_switch_decision.py`、`tests/test_tracking_issue_sync.py`、`tests/test_s5_cli_no_go.py`、`tests/test_s5_ui_no_go.py`、`tests/test_s5_hybrid_decision.py` 5 份过时文档审计测试文件，以及 `tests/test_s3_calibration.py`（2 项）与 `tests/test_s5_gpu_recheck.py`（1 项）中共 15 项直读 `docs/*.md` 的字符串断言；将 3 项真实代码契约测试（CLI/Tk 保持 MediaPipe-only 表面与无 Hybrid 运行路径）迁入 `tests/test_backend_routing_contract.py`，保留其余全部真实代码测试（`square check .` 警告 130→112）。
  2. **P-5 #1 HTML 报告按问题全量输出正侧双视角截图**：将 `core/reporting/html/renderer.py::render_html_report` 默认 `max_images` 改为 `None`（默认有多少问题就完整内嵌多少组截图，不再以 12/8 张截断；显式传入 `max_images` 时仍按公共优先级限额并输出准确省略提示）；在 `core/evaluation/rules/evidence.py::build_rule_evidence` 新增 `_companion_observations`，直接依据唯一真相源 `outcome.spec.view` 区分单/双视角规则（练习、考试与 batch `judge_views` 全入口一致，双视角 `any` 规则不重复附带伴随图），双摄录制下为单视角规则按同采样周期（含 `NaN`、1-ULP 丢帧容差与非重叠时间接缝拒止守卫）补充另一视角 `observation` 画面（不影响规则结论/测量/权重，单摄、遮挡或失同步时静默省略）；更新 `core/reporting/evidence_selection.py` 使 HTML 与 Tk 在同级主图中优先选出可正侧成对的采样并拒绝悬空伴随错配；刷新 `tests/fixtures/report_html/evidence_images.html`（第 7 项补齐正侧两图，其余 13 份 HTML 黄金零漂移）并同步扩充 `test_feedback_report_adversarial.py`、`test_evidence_budget.py` 与 `test_evidence_contract.py`。
  3. **P-5 #2–#5 其余 4 项基线失败修复**：同步 `tests/test_evidence_contract.py::test_unpaired_front_punch_does_not_change_combination_evidence_number` 对齐 `7e9d2e0` 独立基础事件编号（前手 `{1, 2}`、后手 `{1}`）与组合计次/步法 `{1}` 契约；加固 `core/reporting/timing_diagnostics.py` 以 `numbers.Real` 拒绝 `bool`/`np.bool_`/`NaN`/`Inf` 与非法字符串（优雅省略不伪造零值，同时兼容 NumPy 实数标量）并同步 `test_string_side_offset_seconds_graceful` 与 `test_timing_diagnostics.py`；同步 `packaging/delivery/feedback_config.example.json` 匹配当前 `FeedbackConfig` 全部 64 项默认字段（不含 `pose_variant`）；更新 `tests/test_packaging_build_info.py::test_source_tree_has_all_feedback_icons_and_no_build_info` 对齐 `ea9470f` 废除 `pending_rule` 后的三态 18 图标基线并校验目录无多余图标。
  4. **P-1 至 P-5 决议归档**：在 `TASK_POOL.md`、`PROGRESS.md` 与 `change.md` 登记全部 5 项决议（P-1 保留 YOLO、P-2 删除文档断言测试、P-3 暂不管测试侧 warning、P-4 保持 `diag.py` 与 `logging` 分工不合并、P-5 全量闭环）。
- **验证**：`scripts/check_format.py origin/main --head HEAD`（全部 168 个变更/新增 `.py` 文件通过）、`ruff check core apps batch analysis scripts packaging` 及全部修改测试文件（0 错）、`square check .`（0 registered violations，0 `module_budget` warnings，总警告 130→112）、`git -c core.whitespace=cr-at-eol diff --check origin/main HEAD`（0 空白错误）、CI 门禁全套 pytest（**81 passed**，含 `test_pose33_v3_golden.py` 等 0 漂移）、受影响 33 套测试（**594 passed, 2 skipped, 3 deselected**，含 14 份 HTML 黄金快照、双摄全量正侧截帧、1-ULP 丢帧与非重叠接缝、单帧漏检同刻成对、`judge_views` 双视角规则一致性及 `NaN`/`bool`/NumPy 标量边界）与 `scripts/sim_exam_flow.py`（37/37 `SIMULATION_OK`）。

### Batch 17 — CI/本地格式与 Lint 门禁闭环、边界加固及治理文档准确性收口
- **内容**：
  1. 落地增量格式检查脚本 `scripts/check_format.py`：以 `git diff --name-only -z --diff-filter=ACMR` 识别相对 `base`（及可选 `--head`）的新增/复制/修改/重命名 `.py`/`.pyi` 文件，排除已删除文件；严格校验 40/64 位全 0 SHA 转空树并拒止短零串、`-` 开头选项注入及无效 `--root` 目录；当基线与目标均为提交时经 `git merge-base` 取共同祖先，避免上游前进引发无关旧文件误报；`--head <rev>` 下洁净文件走分批磁盘检查、与工作区不一致或已删除文件经 `git cat-file blob` + `ruff format --stdin-filename` 真正按目标提交快照检验；按文件数/字符数分批且错误退出码（如语法错 `2`）优先于格式差异（`1`）；CLI 入口统一配置 UTF-8 `stdout`/`stderr` 避免英文 Windows `cp1252` 下 `--help`/中文报错崩溃或乱码；同步登记至 `.harness.json` `subprocess_allowed_paths`（8 处合法子进程边界），并在 `ruff.toml` 固定 `required-version = "==0.14.3"` 与 `line-ending = "auto"`。
  2. 更新 `.github/workflows/gates.yml` 接入 `scripts/check_format.py "$env:FORMAT_BASE" --head HEAD` 增量格式检查、`ruff check core apps batch analysis scripts packaging` 静态 Lint 检查与 `tests/test_check_format.py` 格式门禁自测，确保 `ruff.toml` 规范与零 Lint 成果在 CI 强制防回归。
  3. 新增 `tests/test_check_format.py`（12 项真实 Git 临时仓 + 真实 `ruff` + 真实 CLI 子进程测试），覆盖根目录/嵌套 `.py`/`.pyi` 生命周期、未暂存/`git add -N`/已暂存新文件、删除排除与重命名、无 Python 改动跳过、40/64 位全 0 SHA 与短零拒止、`--head` 双向工作区隔离与历史删除提交快照、上游分叉 `merge-base`、中文/空格/`-` 开头文件名与 CRLF、分批上限/布尔参数拒止与跨批次退出码优先级（`2` 覆盖 `1`）、`-` 选项注入/无效目录与 `PYTHONIOENCODING=cp1252` 下 `--help`/报错输出，以及 `gates.yml`（剥离注释校验）/`ruff.toml` 版本锁定/README 外机读配置契约（保持 `tests/test_architecture.py` 798 行不变，零超线预警）。
  4. 补充 `ARCHITECTURE_MAP.md` §4.1 第 5 条复核注记，明确 `exam_pool.py::usable_template` 与 `compare.py::usable_template`（后者已复用前者并附加 UI 入池去重语义）、以及 `recording/controller.py::_default_writer_factory` 与 `recording_benchmark.py::_default_writer_factory`（3 参 `open_video_writer` vs 4 参含 `rotation` 的 `open_recording_writer`，分属隔离 L4 平级包）并非重复实现，避免误导后续开发者与 Agent；同步更新 `AGENTS.md`、`ADRS.md`、`TASK_POOL.md`、`PROGRESS.md` 与 `change.md`。
- **验证**：`scripts/check_format.py origin/main --head HEAD` 与 `scripts/check_format.py origin/main`（覆盖全分支 159 个变更/新增 `.py` 文件全通过）、`ruff check core apps batch analysis scripts packaging tests/test_check_format.py`（0 错）、`square check .`（0 registered violations，0 `module_budget` warnings，新文件 0 warnings）、CI 门禁全套 pytest（**81 passed**，0 warnings，含 `PYTHONIOENCODING=cp1252` 复跑 `test_check_format.py` 12/12 通过）与 `git -c core.whitespace=cr-at-eol diff --check origin/main HEAD`（0 空白错误）。

### Batch 16 — 批处理执行/CSV/评分 SSOT、打包 Spec 修复与防回归门禁增强
- **内容**：
  1. 将 `run_in_order` 从实验模块 `batch/body_core_compare.py` 归位至共享 `batch/backend_options.py`，并在同处新增统一 `write_dict_csv`；全量迁移 `batch_dual_compare.py`、`body_core_compare.py`、`batch_tech_eval.py`、`batch_export_skeleton.py`，消除反向导入、3 处平行 `ThreadPoolExecutor` 与 4 处重复 `csv.DictWriter`；补充单元测试。
  2. `analysis/calibration_stats.py::_score` 与 `analysis/offline_matching_profile.py::_score` 改委托权威实现 `core.evaluation.score_from_avg_cost`。
  3. 修复 `packaging/pyinstaller/app_ui_onefile.spec`：删除早已不存在的 `"core.evaluation.rules.formal_v1"` 僵尸条目，并将首行 docstring 改为原始字符串 `r"""` 消除 `SyntaxWarning`；清除 `tests/__init__.py` UTF-8 BOM。
  4. 增强 `tests/test_architecture.py`：`_is_raw_visibility_compare` 补充链式下标 `lm[0][3]` 检测；UTF-8 BOM 检查扩围至全仓源码、打包脚本与 `tests/`（`test_no_utf8_bom_in_source_and_tests`）；新增 `test_pyinstaller_spec_hiddenimports_exist_and_exclude_yolo` 机器校验 spec 语法无告警、全部内部 `hiddenimports` 真实存在且不泄露 YOLO。
  5. 同步修正 `PROGRESS.md`、`TASK_POOL.md`、`ADRS.md`、`AGENTS.md` 与 `change.md`。
- **验证**：`square check .`、`ruff check core apps batch analysis scripts`、`ruff format --check`（全部本分支改动/新增 `.py` 文件）、`git -c core.whitespace=cr-at-eol diff --check main HEAD`、`scripts/sim_exam_flow.py`（37/37 `SIMULATION_OK`）、CI 门禁（69 passed）及全量可收集非 Tk pytest 套件零回归通过。

### Batch 15 — Style A 视觉与复核标签 SSOT 收口及残留静默异常治理
- **内容**：
  1. 在 `core/reporting/practice_types.py` 新增并由 `core/reporting/__init__.py` 导出不可变 `REVIEW_LABELS`，统一替代 `core/reporting/practice_model.py`、`apps/tk/views/practice_result/review_box.py` 与 `apps/tk/views/practice_history.py` 3 处重复复核文案映射。
  2. 补齐 `STATUS_STYLE` / `STYLE_A` 遗漏调用方：`core/reporting/html/timeline.py` 改用已导入的 `COLOR_*` 常量（HTML 黄金快照零字节漂移）；`apps/tk/views/practice_result/{review_box,action_bar}.py` 改用 `STYLE_A` 令牌；`scripts/generate_feedback_icons.py` 改为直接从 `core.reporting.STATUS_STYLE` 派生 RGBA 颜色（与原色值逐字节一致）。
  3. 治理 7 处未记录日志的静默降级 `except Exception:`：`core/live/stages.py`、`core/media/camera/devices.py`、`core/reporting/html/renderer.py`、`apps/tk/controllers/exam.py`（2 处）、`batch/batch_export_skeleton.py` 接入结构化诊断日志；`apps/tk/views/exam_window.py` 与 `apps/tk/views/practice_history.py` 收窄至 `TclError`。
- **验证**：`ruff check`、`ruff format --check`、`py_compile`、`scripts.generate_feedback_icons.COLORS` 精确色值校验、`square check .`、144 passed（HTML 黄金/报告/摄像头/会话/批处理/架构）+ 14 passed（`test_exam_panel.py` 无头）。

### Batch 14 — 模型注册表 SSOT 补漏、基准控制器无 Tk 解耦与浅封装清理
- **内容**：
  1. 删除 `apps/tk/controllers/recording_status.py::build_preflight_context` 浅透传封装（未通过 Deletion Test），并将 `recording_status_text` 接入 `core.media.VIEW_LABELS` 与空视图防御；删除 `apps/tk/controllers/recording.py` 重复的 `model_installed` 实现，直接复用 `core.pose.is_model_installed`（`recording.py` 由 400L 降至 394L）。
  2. `apps/tk/controllers/benchmark.py` 改直接导入 `core.pose.is_model_installed`/`pose_model_path`，彻底切断 `benchmark.py → recording.py → tkinter` 传递耦合并清除硬编码模型文件名兜底；将 `tests/test_tk_benchmark.py` 的 `importorskip("tkinter")` 下沉至 2 项真实 Tk 窗口用例，使全部 10 项纯控制器/负载测试在无头 WSL 环境真实运行通过（修正此前 Batch 10 该套件实际整文件 skipped 的误报）。
  3. `core/pose/engine.py::pose_model_path` 改为查 `find_model_spec` 注册表，`_ensure_file` 增加 0 字节空文件拒止校验；同步迁移 `analysis/spike_yolo_baseline.py` 与 `analysis/bench_annotate_yolo.py` 消除硬编码模型文件名；在 `tests/test_offline_desktop_paths.py` 补齐 `create_engine(..., download=True)` 原子下载、断网清理、0 字节拒止与缓存复用单测。
- **验证**：`ruff check`、`ruff format --check`、`square check .`（0 registered violations，零新增 warning），`test_tk_benchmark.py`（10 passed, 2 skipped real-Tk）+ `test_recording_status.py` + `test_offline_desktop_paths.py` + `test_s5_hands_toggle.py` + `test_mediapipe_delegate_config.py` + `test_architecture.py` 共 61 passed, 2 skipped。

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
- **验证**：`square check .`、`ruff check`、`ruff format --check`、CI 门禁 + `test_kick_quality.py` + `test_offline_desktop_paths.py` + `test_mediapipe_delegate_config.py` + `test_s5_hands_toggle.py` + `test_hook_and_step_rules.py` + `test_shared_motion_timing.py` + `test_recording_controller.py` + `test_recording_postprocess.py` 全绿（注：`test_tk_benchmark.py` 当时因文件级 `importorskip("tkinter")` 在 WSL 上被整文件跳过，已于 Batch 14 解耦并在无头环境实跑通过 10 项）。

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
