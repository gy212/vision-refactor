# 架构地图与熵源盘点（Baseline @ `a7caf10` → 当前收口态）

> 审计范围：`core/`、`apps/`、`batch/`、`analysis/`、`scripts/` 与 `tests/`。
> - **历史基线快照（`a7caf10`）**：274 个生产模块（含 `core/__init__.py`）、54,660 行代码、`.harness-baseline.json` 57 键 / 82 条债务、8 个超 600 行模块、尚未落地 `ruff.toml`。
> - **当前收口态（`refactor/arch-governance`）**：**289 个生产模块**（含 `core/__init__.py`，**57,364 行**）、`.harness-baseline.json` **0 键 / 0 条**、0 个超 600 行生产模块、`ruff.toml`（13 个入口脚本显式 `E402`、0 处行内 `# noqa: E402`）+ `scripts/check_format.py` + `.github/workflows/gates.yml` 全绿运行。

## 1. 分层架构与实际依赖图（当前收口态 vs 基线）

系统严格遵循单向分层 DAG（`tests/test_architecture.py` 0 违规、0 循环依赖；下表含 `core/__init__.py` 共 289 个生产模块）：

| 层级 | 包 | 文件数（基线 → 当前） | 当前代码行数 | 直接下游依赖方向 |
|---|---|---:|---:|---|
| L0 | `core.foundation` | 17 → 18 | 1,987 | 无（仅标准库） |
| L1 | `core.media` | 22 → 23 | 4,579 | `foundation` |
| L2 | `core.pose` | 24 → 26 | 6,367 | `foundation`, `media` |
| L3 | `core.evaluation` | 76 → 76 | 14,619 | `foundation`, `media`, `pose` |
| L4 | `core.live` | 9 → 9 | 1,853 | `foundation`, `media`, `pose`, `evaluation` |
| L4 | `core.recording` | 8 → 9 | 2,753 | `foundation`, `media`, `pose`, `evaluation` |
| L4 | `core.reporting` | 14 → 15 | 2,411 | `foundation`, `media`, `evaluation` |
| L4 | `core.services` | 11 → 12 | 2,839 | `foundation`, `media`, `pose`, `evaluation` |
| L5 | `core.workflows` | 15 → 15 | 3,485 | `foundation`, `media`, `pose`, `evaluation`, `recording` |
| L6 | `apps` (`tk` + `cli` + 入口壳) | 61 → 63 | 10,400 | `L0..L5` 公共 `__init__`（`controllers ↛ views` 单向） |
| L6 | `batch` | 5 → 6 | 1,493 | `foundation`, `media`, `pose`, `evaluation`, `services` |
| L6 | `analysis` | 8 → 11 | 3,230 | `foundation`, `media`, `pose`, `evaluation` |
| L6 | `scripts` | 3 → 5 | 1,347 | `media`, `pose`, `evaluation`, `reporting`, `workflows` |

> 注：以上 13 行合计 288 个模块，加上顶层 `core/__init__.py`（1 行）共 289 个生产模块（与 `tests/test_architecture.py::modules()` 扫描口径一致）。

## 2. 状态所有权地图

| 状态域 | 唯一权威所有者 | 线程/并发模型 | 备注 |
|---|---|---|---|
| 用户偏好 (`user_prefs.json`) | `core/foundation/prefs.py` (`PreferenceStore`) | 原子替换写盘 | 测试由 `conftest.py` 钉死 `_prefs_path()` |
| 结构化诊断事件流 | `core/foundation/diag.py` (`_lock`) | 全局 `threading.Lock` | 旁路记录，关闭流回退 `desktop.log`，不抛异常阻塞主链路 |
| 模型注册表、就位判据与原子下载 | `core/pose/models.py` (`_path_lock` + `ensure_model_installed`) | 按规范化路径进程内互斥锁 + 双检就位 | 唯一就位判据 `is_file() and st_size > 0`；`download=False` 严禁联网 |
| 作用域姿态推理缓存 | `core/pose/extract.py` (`_CACHE: ContextVar`) | 线程/上下文局部，双摄并行结束后由父线程写回 | 离开 `with pose_cache():` 自动释放 |
| 物理摄像头句柄与租约 | `core/media/camera/pool.py` + `lease.py` (`CameraPool`) | `Condition(RLock)` + 每槽独立后台线程 / 子进程 | `CameraLease.release()`/`restore()` 归还 |
| 实时会话帧流与预览缓存 | `core/live/runner.py` + `core/live/preview.py` (`PreviewStore`) | 采集/推理线程写、UI 线程轮询只读副本 | `fit_preview_rgb` 返回 `owndata=True` |
| 双摄录像与后处理流水线 | `core/recording/recorder.py` + `finalizer.py` + `worker.py` | 每视角写盘线程 + 异步后处理队列 | 队列/超时预算下沉 L1 `core/media/frames.py`，步骤由 L5 注入 |
| 考场状态机与成绩台账 | `core/workflows/exam/{session,roster,scorebook}.py` | 主线程驱动状态机 + `Scorebook` 异步回调刷新 | `IDLE_PHASES` 已全仓收口；`ScorebookRegistry.close_all()` 无条件关闭台账 |
| 学生练习会话与历史 | `core/workflows/practice/session.py` + `core/services/practice_history.py` | 异步分析完成后按 `schemaVersion=1` 原子落盘 | `TERMINAL_STATUSES` 已统一复用 `core.recording` |
| 桌面 UI 控件与窗口生命周期 | `apps/tk/app.py` + `apps/tk/controllers/*` | 单一 Tk 主线程 + `ui.post` 跨线程投递 | `shutdown.py` 统一收口；弹窗统一复用 `focus_window` / `guarded_post` |

## 3. 技术方案清单（当前收口态）

- **姿态推理**：MediaPipe Tasks（正式主链路，CPU/VIDEO，pose33_v3）；YOLO11/26（实验性可选后端，`core/pose/backends/yolo/`，仅限 `batch`/`analysis` 显式调用，未进默认交付）。
- **视频解码与封装**：OpenCV `VideoCapture`/`VideoWriter`（含 `VideoSource.iter_at`/`iter_frames_at` 单趟升序批量取帧）+ 随包/系统 `ffmpeg`（`core/media/ffmpeg.py` + `writer.py` + `mjpeg_writer.py`），最终交付 H.264 MP4。
- **动作评分与规则**：DTW 模板比对（`core/evaluation/matching/`）+ 声明式策略注册与蓝图规则引擎（`core/evaluation/rules/`，12 类动作 149 项检查，双摄单视角及 `paired` `unable` 均保留另一视角伴随观测画面）。
- **报告导出**：统一结构化模型（`core/reporting/practice_model.py` + `practice_types.py`）→ 纯文本（`text.py`）+ 自包含离线 HTML（`html/`，默认全量正侧图单趟批量取帧）。
- **桌面 GUI / CLI / 打包**：Tkinter + ttk，PyInstaller 单文件 EXE（`packaging/pyinstaller/app_ui_onefile.spec`，模型清单源自 `MEDIAPIPE_MODELS`）。
- **架构守护**：`tests/test_architecture.py`（纯 stdlib AST，棘轮 0 条，新增 8 项架构防回归守护）+ Square `square check .`（`.harness.json` `ratchet_ceiling: 0` / `.harness-baseline.json` **0 键 / 0 条**）+ `ruff.toml`（`==0.14.3`、100 列、13 个入口脚本 `E402` 显式管理、0 处行内 `# noqa: E402`）+ `scripts/check_format.py` + `.github/workflows/gates.yml` 全绿门禁。

## 4. 历史基线熵源盘点与收口记录（Baseline @ `a7caf10` → 已全量清零）

### 4.1 单一事实来源（SSOT）偏离
1. **PyInstaller 冻结包目录解析重复**：`core/foundation/paths.py::_bundled_root` 与 `core/media/ffmpeg.py::_bundled` 各自 `getattr(sys, "_MEIPASS", ...)`（贡献 2 条 `fail_fast_defensive_getattr` 基线债务）。
2. **视角中文标签 `_VIEW_LABELS = {"front": "正面", "side": "侧面"}` 6 处重复**：散落在 `core/evaluation/{phase_alignment,practice}.py`、`core/recording/{recorder,steps}.py`、`apps/tk/controllers/template_builder.py`、`apps/tk/views/practice_result/evidence_view.py`。
3. **状态集合重复**：`IDLE_PHASES` 在 `core/workflows/exam/session.py` 与 `apps/tk/controllers/exam.py` 重复；`TERMINAL_STATUSES` 在 `core/recording/steps.py` 与 `core/workflows/practice/session.py` 重复。
4. **视频扩展名与目录扫描重复**：`batch/batch_export_skeleton.py` 与 `batch/batch_tech_eval.py` 各自手写 `VIDEO_EXTS` 与 `_iter_videos`，未复用 `core/media/videos.py::VIDEO_SUFFIXES`。
5. **同名函数初筛清单（含复核注记）**：基线初筛曾将 `usable_template`（`core/evaluation/scoring/exam_pool.py` 与 `apps/tk/controllers/compare.py`）、`_pt2d`（`core/pose/{live_labels,render}.py`）与 `_default_writer_factory`（`core/recording/controller.py` 与 `core/services/recording_benchmark.py`）一并归类。
   - **复核注记（Batch 17 核实）**：
     - `_pt2d` 确为重复实现，已于 Batch 1 统一收口至 `core/pose/landmarks.py::landmark_px`。
     - `exam_pool.py::usable_template(path: Path | str | None) -> Path | None`（L3 单模板契约校验）与 `compare.py::usable_template(path: str, existing: Sequence[str]) -> tuple[str | None, bool]`（L6 模板池入池去重适配器，底层已通过 `core.recording.try_load_heavy_template` 复用 `exam_pool.usable_template`）**语义与签名均不同**，并非重复实现，刻意保留不强行合并。
     - `core/recording/controller.py::_default_writer_factory(path, fps, size)`（绑定单路 `core.media.writer.open_video_writer`，3 参无旋转）与 `core/services/recording_benchmark.py::_default_writer_factory(path, fps, size, rotation)`（绑定双摄生产录像 `core.media.open_recording_writer`，4 参含 `rotation`）**底层 writer 与函数签名均不同**，且分属互不导入的 L4 平级包（`core.recording` 与 `core.services`），并非重复实现，刻意保留不强行合并。
6. **YOLO 常量与映射表多处复制**：`BACKEND_MEDIAPIPE`/`BACKEND_YOLO`/`DEFAULT_YOLO_*`/`YOLO_*` 在 `router.py`/`body_core.py`/`yolo/mapping.py`/`techeval/contract.py` 重复定义；`COCO17_TO_BLAZE33`/`BLAZE33_MISSING_IN_COCO17`/`BODY_CONNECTIONS`/`YOLO_ARTIFACT_METADATA` 被 `analysis/*.py` 复制粘贴。
7. **历史残留转发与死导入**：`core/workflows/exam/clip.py` 残留无调用方别名 `estimate_action_range_from_feature_seq`；`core/services/templates.py` 残留 8 个未用 `template_quality` 导入；`core/media/camera/pool.py` 缺 `CapturedFrame` 类型导入（8 处 `F821`）；`core/pose/backends/router.py` 残留未使用变量 `quality`（`F841`）；另有 6 处无用导入（`F401`）与 1 处无效 `# noqa: WPS433`。

### 4.2 模块体量超预警线（> 600 行，共 8 个）
- `core/pose/extract.py`（790 行 — 混合单路提取、缓存、分段与双摄并行提取，距 800 行硬红线仅 10 行）
- `core/media/camera/pool.py`（707 行 — 混合池编排、租约移交/归还协议与底层状态机）
- `core/reporting/practice_model.py`（612 行 — 混合检查项规范化、原因聚合与报告摘要构建）
- `core/pose/backends/router.py`（603 行 — 混合常量契约定义、结果模型序列化与路由决策引擎）
- `analysis/offline_matching_profile.py`（766 行）、`analysis/spike_yolo_baseline.py`（724 行）、`analysis/calibrate_body_core.py`（700 行）、`scripts/sim_exam_flow.py`（707 行）

### 4.3 静态门禁基线债务（`.harness-baseline.json`：57 键 / 82 条）
- `anti_cheat_compression.nested_ternary`：10 键 / 11 处（外加 `ruff` 9 处 `E731` 赋值 lambda）
- `fail_fast_defensive_getattr`：2 键 / 2 处（`_MEIPASS`）
- `fail_fast_silent_swallowing`：37 键 / 61 处（`core/` 21 文件 29 处，`apps/tk/` 13 文件 28 处，`analysis/` 3 文件 4 处）
- `test_private_import`：2 键 / 2 处（`test_exam_roster.py`、`test_shared_action_records.py`）
- `test_vacuous_assertion`：6 键 / 6 处

### 4.4 自动化防回归缺口（基线快照 → 已全部闭环）
- `AGENTS.md` 引用了 `ruff.toml` 与 `scripts/check_format.py`，仓库基线实际缺失二者，且 `.github/workflows/gates.yml` 尚未接入增量格式检查与 `ruff check`（分别于 Batch 8、Batch 17 与 Batch 19 闭环：全部 13 个入口脚本 `E402` 归口 `ruff.toml`，`check_format.py` 支持 `--no-renames`/普通文件 mode 过滤/`--root` 顶层归一）；
- `.harness.json` 中 `atomic_io_allowed_paths` 为空且 `ratchet_ceiling` 为 `null`，尚未在债务清零后锁死上限（已于 Batch 8 / Batch 13 / Batch 17 锁定 `ratchet_ceiling: 0`、原子写与 8 处子进程白名单）；
- `_MEIPASS`、`"feedback_config.json"`、`VIEW_LABELS` 字典字面量与全仓私有可见性比较等原语及 Tk MVC/`core/` 禁 `print()`/无 BOM/打包 spec 校验未纳入 `tests/test_architecture.py`（已于 Batch 8 / 13 / 16 / 19 落地 8 项防回归守护）。
