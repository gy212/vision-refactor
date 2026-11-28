# 架构地图与熵源盘点（Baseline @ `a7caf10`）

> 审计范围：`core/`、`apps/`、`batch/`、`analysis/`、`scripts/`（共 274 个生产模块、54,660 行代码）与 `tests/`。

## 1. 分层架构与实际依赖图

系统严格遵循单向分层 DAG（`tests/test_architecture.py` 0 违规、0 循环依赖）：

| 层级 | 包 | 文件数 | 代码行数 | 直接下游依赖（跨包导入计数） |
|---|---|---:|---:|---|
| L0 | `core.foundation` | 17 | 1,902 | 无（仅标准库） |
| L1 | `core.media` | 22 | 4,380 | `foundation(10)` |
| L2 | `core.pose` | 24 | 5,942 | `foundation(12)`, `media(5)` |
| L3 | `core.evaluation` | 76 | 14,496 | `foundation(27)`, `media(2)`, `pose(47)` |
| L4 | `core.live` | 9 | 1,766 | `foundation(8)`, `media(7)`, `pose(3)`, `evaluation(1)` |
| L4 | `core.recording` | 8 | 2,567 | `foundation(11)`, `media(7)`, `pose(5)`, `evaluation(3)` |
| L4 | `core.reporting` | 14 | 2,171 | `media(2)`, `evaluation(4)` |
| L4 | `core.services` | 11 | 2,671 | `foundation(15)`, `media(5)`, `pose(15)`, `evaluation(10)` |
| L5 | `core.workflows` | 15 | 3,444 | `foundation(4)`, `media(3)`, `pose(1)`, `evaluation(2)`, `recording(3)` |
| L6 | `apps` (`tk` + `cli` + 入口壳) | 61 | 9,921 | `L0..L5` 公共 `__init__` |
| L6 | `batch` | 5 | 1,291 | `foundation(5)`, `media(1)`, `pose(9)`, `evaluation(3)`, `services(2)` |
| L6 | `analysis` | 8 | 3,153 | `foundation(3)`, `media(3)`, `pose(14)`, `evaluation(3)` |
| L6 | `scripts` | 3 | 955 | `media(1)`, `pose(1)`, `evaluation(1)`, `workflows(1)` |

## 2. 状态所有权地图

| 状态域 | 唯一权威所有者 | 线程/并发模型 | 备注 |
|---|---|---|---|
| 用户偏好 (`user_prefs.json`) | `core/foundation/prefs.py` (`PreferenceStore`) | 原子替换写盘 | 测试由 `conftest.py` 钉死 `_prefs_path()` |
| 结构化诊断事件流 | `core/foundation/diag.py` (`_lock`) | 全局 `threading.Lock` | 旁路记录，不抛异常阻塞主链路 |
| 作用域姿态推理缓存 | `core/pose/extract.py` (`_CACHE: ContextVar`) | 线程/上下文局部，双摄并行结束后由父线程写回 | 离开 `with pose_cache():` 自动释放 |
| 物理摄像头句柄与租约 | `core/media/camera/pool.py` (`CameraPool`) | `Condition(RLock)` + 每槽独立后台线程 / 子进程 | `CameraLease.release()`/`restore()` 归还 |
| 实时会话帧流与预览缓存 | `core/live/runner.py` + `core/live/preview.py` (`PreviewStore`) | 采集/推理线程写、UI 线程轮询只读副本 | `fit_preview_rgb` 返回 `owndata=True` |
| 双摄录像与后处理流水线 | `core/recording/recorder.py` + `finalizer.py` + `worker.py` | 每视角写盘线程 + 异步后处理队列 | 步骤由 L5 计划构建方注入 |
| 考场状态机与成绩台账 | `core/workflows/exam/{session,roster,scorebook}.py` | 主线程驱动状态机 + `Scorebook` 异步回调刷新 | `IDLE_PHASES` 此前在 Tk 控制器侧重复一份 |
| 学生练习会话与历史 | `core/workflows/practice/session.py` + `core/services/practice_history.py` | 异步分析完成后按 `schemaVersion=1` 原子落盘 | `_TERMINAL` 此前与 `core/recording/steps.py` 重复 |
| 桌面 UI 控件与窗口生命周期 | `apps/tk/app.py` + `apps/tk/controllers/*` | 单一 Tk 主线程 + `ui.post` 跨线程投递 | `shutdown.py` 统一收口 |

## 3. 技术方案清单

- **姿态推理**：MediaPipe Tasks（正式主链路，CPU/VIDEO，pose33_v3）；YOLO11/26（实验性可选后端，`core/pose/backends/yolo/`，仅限 `batch`/`analysis` 显式调用，未进默认交付）。
- **视频解码与封装**：OpenCV `VideoCapture`/`VideoWriter` + 随包/系统 `ffmpeg`（`core/media/ffmpeg.py` + `writer.py` + `mjpeg_writer.py`），最终交付 H.264 MP4。
- **动作评分与规则**：DTW 模板比对（`core/evaluation/matching/`）+ 声明式策略注册与蓝图规则引擎（`core/evaluation/rules/`，12 类动作 149 项检查）。
- **报告导出**：统一结构化模型（`core/reporting/practice_model.py`）→ 纯文本（`text.py`）+ 自包含离线 HTML（`html/`）。
- **桌面 GUI / CLI / 打包**：Tkinter + ttk，PyInstaller 单文件 EXE（`packaging/pyinstaller/app_ui_onefile.spec`）。
- **架构守护**：`tests/test_architecture.py`（纯 stdlib AST，棘轮 0 条）+ Square `square check .`（`.harness.json` / `.harness-baseline.json`，基线 57 键 / 82 条）+ `ruff`（100 列格式，尚未落地 `ruff.toml`）。

## 4. 重复实现与规范偏离清单（基线）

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

### 4.4 自动化防回归缺口
- `AGENTS.md` 引用了 `ruff.toml` 与 `scripts/check_format.py`，仓库基线实际缺失二者，且 `.github/workflows/gates.yml` 尚未接入增量格式检查与 `ruff check`（分别于 Batch 8 与 Batch 17 闭环）；
- `.harness.json` 中 `atomic_io_allowed_paths` 为空且 `ratchet_ceiling` 为 `null`，尚未在债务清零后锁死上限（已于 Batch 8 / Batch 13 锁定）；
- `_MEIPASS` 未纳入 `tests/test_architecture.py` 原语单一入口守护（已于 Batch 8 落地）。
