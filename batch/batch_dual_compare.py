"""批处理入口：正/侧双模板比对、规则评分与原始骨架导出（含 --paired 与 body_core/YOLO 调试）。"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
import sys
from threading import Event
from typing import Any

# 允许以 ``python apps/xxx.py``、``python batch/xxx.py`` 方式运行（AGENTS.md 记载的命令）。
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from batch.backend_options import (
    add_backend_layout_args,
    is_default_pose33_path,
    normalize_backend_layout,
    run_in_order,
)
from batch.body_core_compare import run_body_core_batch
from batch.raw_skeleton_staging import RawSkeletonStager, stage_student_raw
from core.evaluation import (
    ACTIONS,
    DEFAULT_STANCE,
    DUAL_STREAM,
    DUAL_TEMPLATE,
    STANCES,
    is_static_action,
)
from core.foundation import outputs_dir, to_jsonable, write_dict_csv
from core.media import iter_videos
from core.pose import extract_pose_raw, pose_cache
from core.services import compare_dual, create_template_pair


_FRONT_KEYS = ("正面", "front", "face", "正", "前")
_SIDE_KEYS = ("侧面", "side", "ce", "侧")
_VIEW_SEPARATORS = " _-.()（）[]【】"


def _matches_view_key(name: str, key: str) -> re.Match[str] | None:
    stem = Path(name).stem
    if any(ord(ch) > 127 for ch in key):
        return re.search(re.escape(key), stem, flags=re.IGNORECASE)
    return re.search(rf"(?<![0-9a-zA-Z]){re.escape(key)}(?![0-9a-zA-Z])", stem, flags=re.IGNORECASE)


def _find_view_match(name: str) -> tuple[str, str, tuple[int, int]] | None:
    for view, keys in (("front", _FRONT_KEYS), ("side", _SIDE_KEYS)):
        for key in keys:
            match = _matches_view_key(name, key)
            if match:
                return view, key, match.span()
    return None


def _classify_view(name: str) -> str | None:
    match = _find_view_match(name)
    return None if match is None else match[0]


def _student_id_from_view_name(name: str) -> str:
    stem = Path(name).stem
    match = _find_view_match(name)
    if match is None:
        return stem.strip(_VIEW_SEPARATORS) or stem
    _view, _key, (start, end) = match
    cleaned = f"{stem[:start]}{stem[end:]}".strip(_VIEW_SEPARATORS)
    cleaned = re.sub(r"[\s_.-]+", "_", cleaned).strip("_")
    return cleaned or stem


def _pair_students(videos) -> list[tuple[str, Path, Path]]:
    buckets: dict[tuple[Path, str], dict[str, list[Path]]] = {}
    skipped_unknown: list[str] = []
    for video in sorted((Path(v) for v in videos), key=lambda p: p.name.lower()):
        view = _classify_view(video.name)
        if view is None:
            skipped_unknown.append(video.name)
            continue
        student_id = _student_id_from_view_name(video.name)
        buckets.setdefault((video.parent, student_id), {"front": [], "side": []})[view].append(
            video
        )

    if skipped_unknown:
        print(f"Skipping unclassified student videos: {skipped_unknown}")

    pairs: list[tuple[str, Path, Path]] = []
    skipped_pairs: list[str] = []
    for parent, student_id in sorted(buckets):
        front = buckets[(parent, student_id)]["front"]
        side = buckets[(parent, student_id)]["side"]
        if len(front) == 1 and len(side) == 1:
            pairs.append((student_id, front[0], side[0]))
            continue
        skipped_pairs.append(
            f"{parent / student_id}: front={[p.name for p in front]}, side={[p.name for p in side]}"
        )

    if skipped_pairs:
        print(f"Skipping unpaired student videos: {skipped_pairs}")
    return pairs


def _find_standard_video(std_dir: Path, *, kind: str) -> Path:
    """
    Find a front/side standard video in `std_dir` using filename heuristics.
    `kind` is "front" or "side".
    """
    if kind not in ("front", "side"):
        raise ValueError("kind must be 'front' or 'side'")

    vids = iter_videos(std_dir)
    if not vids:
        raise FileNotFoundError(f"No videos found in: {std_dir}")

    keys = _FRONT_KEYS if kind == "front" else _SIDE_KEYS
    for k in keys:
        for p in vids:
            if k.lower() in p.name.lower():
                return p

    raise FileNotFoundError(
        f"Cannot auto-detect {kind} standard video in {std_dir}. "
        f"Found: {[p.name for p in vids]}. Use --front/--side to specify explicitly."
    )


def _compare_pose33(
    item,
    paired_mode: bool,
    front_tpl: Path,
    side_tpl: Path,
    args,
    enable_error_analysis: bool,
    *,
    stop_evt: Event | None = None,
):
    """一个学员的 pose33_v3 正侧比对：paired 用 ``DUAL_STREAM``（正、侧两段视频），否则 ``DUAL_TEMPLATE``（单视频切分）。"""
    static_action = bool(args.rules) and is_static_action(str(args.rule_action))
    if paired_mode:
        student_id, front_student_video, side_student_video = item
        res = compare_dual(
            DUAL_STREAM,
            front_tpl,
            side_tpl,
            front_student_video,
            side_student_video,
            workers=1,
            enable_rules=bool(args.rules),
            rule_action=str(args.rule_action),
            rule_stance=str(args.rule_stance),
            enable_error_analysis=enable_error_analysis,
            is_static=static_action,
            stop_evt=stop_evt,
        )
        video_label = str(student_id)
        error_video_label = str(student_id)
        payload_extra = {
            "student_id": str(student_id),
            "front_video_path": str(front_student_video),
            "side_video_path": str(side_student_video),
        }
    else:
        v = item
        res = compare_dual(
            DUAL_TEMPLATE,
            front_tpl,
            side_tpl,
            v,
            workers=1,
            enable_rules=bool(args.rules),
            rule_action=str(args.rule_action),
            rule_stance=str(args.rule_stance),
            enable_error_analysis=enable_error_analysis,
            is_static=static_action,
            stop_evt=stop_evt,
        )
        video_label = str(v)
        error_video_label = str(v.name)
        payload_extra = None
    return res, video_label, error_video_label, payload_extra


_ERROR_RULE_FIELDS = [
    "video",
    "view",
    "check_id",
    "rule_name",
    "state",
    "skip_reason",
    "violation_ratio",
    "valid_frames",
    "total_frames",
    "detail",
    "missing_landmarks",
]
_ERROR_JOINT_FIELDS = [
    "video",
    "view",
    "joint",
    "mean_dist",
    "p90_dist",
    "max_dist",
    "valid_frames",
]


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Dual-template compare (front+side) + raw skeleton export."
    )
    ap.add_argument(
        "--standard_dir",
        type=str,
        default=None,
        help="Folder containing standard front/side videos",
    )
    ap.add_argument("--front", type=str, default=None, help="Explicit path to standard FRONT video")
    ap.add_argument("--side", type=str, default=None, help="Explicit path to standard SIDE video")
    ap.add_argument(
        "--student_dir", type=str, required=True, help="Folder containing student videos (*.mp4)"
    )
    ap.add_argument(
        "--pose", default="full", choices=["lite", "full", "heavy"], help="Pose model variant"
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output folder (default: ./outputs/dual_compare_<ts>)",
    )
    ap.add_argument(
        "--export_raw",
        action="store_true",
        help="Export raw pose landmarks (.npz) for std + student segments",
    )
    ap.add_argument(
        "--rules",
        action="store_true",
        help="Check the unified rule catalog per view (report only, not scored)",
    )
    ap.add_argument(
        "--rule-action",
        default="stance",
        choices=list(ACTIONS),
        help="Action checked by --rules for every video (default: stance)",
    )
    ap.add_argument(
        "--rule-stance",
        default=DEFAULT_STANCE,
        choices=list(STANCES),
        help="Stance for --rules (default: left, same as the exam)",
    )
    ap.add_argument(
        "--action",
        default="both",
        choices=["stance", "punch", "both"],
        help="Deprecated (D-3): no longer used; pick the checked action with --rule-action",
    )
    ap.add_argument(
        "--error-analysis", action="store_true", help="Export error analysis CSVs (rules + joints)"
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of videos to process concurrently (default: 1)",
    )
    ap.add_argument(
        "--paired",
        action="store_true",
        help="Pair student front/side files by filename and compare two streams",
    )
    add_backend_layout_args(ap)
    return ap.parse_args()


def _standard_videos(args) -> tuple[Path, Path]:
    """标准正、侧视频：显式 ``--front``/``--side`` 优先，否则在 ``--standard_dir`` 里按关键词找。"""
    std_dir = Path(args.standard_dir) if args.standard_dir else None
    videos = []
    for kind in ("front", "side"):
        explicit = getattr(args, kind)
        if explicit:
            videos.append(Path(explicit))
        elif std_dir is None:
            raise ValueError(f"Need --standard_dir or --{kind}")
        else:
            videos.append(_find_standard_video(std_dir, kind=kind))
    return videos[0], videos[1]


def _prepare_out_dir(args) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (outputs_dir() / f"dual_compare_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "templates").mkdir(parents=True, exist_ok=True)
    (out_dir / "skeleton").mkdir(parents=True, exist_ok=True)
    return out_dir


def _rule_error_rows(res, label: str) -> list[dict[str, Any]]:
    """统一规则目录的逐视角结论，每个检查项一行；``unable`` 的原因写在 ``skip_reason``/``detail``，不当作合格或不合格。"""
    rows = []
    for view, checks in (("front", res.front_rule_checks), ("side", res.side_rule_checks)):
        for rc in checks or ():
            rows.append(
                {
                    "video": label,
                    "view": str(view),
                    "check_id": str(rc.check_id),
                    "rule_name": str(rc.name),
                    "state": str(rc.state),
                    "skip_reason": str(rc.skip_reason or ""),
                    "violation_ratio": float(rc.violation_ratio),
                    "valid_frames": int(rc.valid_frames),
                    "total_frames": int(rc.total_frames),
                    "detail": str(rc.detail),
                    "missing_landmarks": ",".join(rc.missing_landmarks),
                }
            )
    return rows


def _count_state(checks, state: str) -> int | str:
    return "" if checks is None else sum(1 for rc in checks if rc.state == state)


def _joint_error_rows(res, label: str) -> list[dict[str, Any]]:
    rows = []
    for view, joints in (("front", res.front_joint_errors), ("side", res.side_joint_errors)):
        for je in joints or ():
            rows.append(
                {
                    "video": label,
                    "view": str(view),
                    "joint": str(je.joint),
                    "mean_dist": "" if je.mean_dist is None else float(je.mean_dist),
                    "p90_dist": "" if je.p90_dist is None else float(je.p90_dist),
                    "max_dist": "" if je.max_dist is None else float(je.max_dist),
                    "valid_frames": int(je.valid_frames),
                }
            )
    return rows


def _pose33_row(res, label: str) -> dict[str, Any]:
    """一个学员的汇总 CSV 行（分数口径：内部 0..1，综合列 ``combined_percent``；不可用时留空）。"""
    return {
        "video": label,
        "front_score": "" if res.front_score is None else float(res.front_score),
        "side_score": "" if res.side_score is None else float(res.side_score),
        "combined_percent": "" if res.combined_percent is None else int(res.combined_percent),
        # 规则只报告（D-3）：问题项数与证据不足项数，不折算分数。
        "front_rule_issues": _count_state(res.front_rule_checks, "violation"),
        "side_rule_issues": _count_state(res.side_rule_checks, "violation"),
        "front_rule_unable": _count_state(res.front_rule_checks, "unable"),
        "side_rule_unable": _count_state(res.side_rule_checks, "unable"),
        "front_segment": ""
        if res.front_segment is None
        else f"{res.front_segment[0]}..{res.front_segment[1]}",
        "side_segment": ""
        if res.side_segment is None
        else f"{res.side_segment[0]}..{res.side_segment[1]}",
        "front_matches": int(len(res.front_matches)),
        "side_matches": int(len(res.side_matches)),
        "pose_variant": str(res.pose_variant),
        "fps": float(res.fps),
    }


def _pose33_student(
    item,
    *,
    paired_mode: bool,
    templates: tuple[Path, Path],
    args,
    enable_error_analysis: bool,
    stager: RawSkeletonStager | None = None,
    stop_evt: Event | None = None,
):
    """单个学员任务：独立 ``pose_cache`` 内完成比对与可选分段原始骨架暂存，退出即释放序列。"""
    if stop_evt is not None and stop_evt.is_set():
        raise InterruptedError("批处理任务已取消")
    try:
        with pose_cache(isolated=True):
            res, video_label, error_label, payload_extra = _compare_pose33(
                item,
                paired_mode,
                templates[0],
                templates[1],
                args,
                enable_error_analysis,
                stop_evt=stop_evt,
            )
            if stop_evt is not None and stop_evt.is_set():
                raise InterruptedError("批处理任务已取消")
            staged_raw = (
                stage_student_raw(res, str(args.pose), stager, extract_raw=extract_pose_raw)
                if stager is not None
                else []
            )
    except BaseException:
        if stop_evt is not None:
            stop_evt.set()
        raise
    rule_rows = (
        _rule_error_rows(res, error_label) if enable_error_analysis and bool(args.rules) else []
    )
    joint_rows = _joint_error_rows(res, error_label) if enable_error_analysis else []
    return res, _pose33_row(res, video_label), rule_rows, joint_rows, payload_extra, staged_raw


def _work_items(student_dir: Path, paired_mode: bool) -> list:
    student_videos = iter_videos(student_dir)
    if not student_videos:
        raise FileNotFoundError(f"No student videos found in: {student_dir}")
    if not paired_mode:
        return student_videos
    paired_students = _pair_students(student_videos)
    if not paired_students:
        raise FileNotFoundError(f"No paired front/side student videos found in: {student_dir}")
    return paired_students


def _build_standard_templates_and_raw(
    front_video: Path,
    side_video: Path,
    *,
    pose: str,
    out_dir: Path,
    stager: RawSkeletonStager | None,
    stop_evt: Event | None,
) -> tuple[tuple[Path, Path], list[tuple[Path, Path]]]:
    """在标准对独立 ``pose_cache`` 内成对建库并按需暂存标准原始骨架，退出即释放序列。"""
    std_staged: list[tuple[Path, Path]] = []
    out_paths = {
        "front": out_dir / "templates" / f"standard_front_{pose}.npz",
        "side": out_dir / "templates" / f"standard_side_{pose}.npz",
    }
    with pose_cache(isolated=True):
        created = create_template_pair(
            {"front": front_video, "side": side_video},
            out_paths=out_paths,
            pose_variant=pose,
            auto_crop=True,
            stop_evt=stop_evt,
        )
        if stager is not None:
            for kind, video in (("front", front_video), ("side", side_video)):
                if stop_evt is not None and stop_evt.is_set():
                    raise InterruptedError("批处理任务已取消")
                arr, meta = extract_pose_raw(video, pose_variant=pose)
                std_staged.append(stager.stage(f"standard_{kind}_raw_{pose}.npz", arr, meta))
    by_view = {item.view: item.path for item in created}
    return (by_view["front"], by_view["side"]), std_staged


def write_pose33_jsonl(path: Path, results: list) -> None:
    """将 pose33 批量比对结果按行写入 ``compare_results.jsonl``。"""
    with path.open("w", encoding="utf-8") as jf:
        for entry in results:
            res, payload_extra = entry[0], entry[4]
            payload = to_jsonable(res)
            if payload_extra:
                payload.update(payload_extra)
            jf.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _run_pose33_batch(
    args,
    front_video: Path,
    side_video: Path,
    student_dir: Path,
    out_dir: Path,
    *,
    stop_evt: Event | None = None,
) -> None:
    """默认 MediaPipe pose33_v3 路径：成对建库，单学员作用域内比对与暂存，按序汇总写盘。"""
    enable_error_analysis = bool(getattr(args, "error_analysis", False))
    paired_mode = bool(getattr(args, "paired", False))
    work_items = _work_items(student_dir, paired_mode)
    export_raw_enabled = bool(args.export_raw) and not paired_mode
    if paired_mode and bool(args.export_raw):
        print("--export_raw is not supported in --paired mode; skipping raw skeleton export.")

    run_stop = stop_evt if stop_evt is not None else Event()
    stager = RawSkeletonStager(out_dir / "skeleton") if export_raw_enabled else None
    try:
        templates, std_staged = _build_standard_templates_and_raw(
            front_video,
            side_video,
            pose=str(args.pose),
            out_dir=out_dir,
            stager=stager,
            stop_evt=run_stop,
        )

        def process(item):
            return _pose33_student(
                item,
                paired_mode=paired_mode,
                templates=templates,
                args=args,
                enable_error_analysis=enable_error_analysis,
                stager=stager,
                stop_evt=run_stop,
            )

        results = run_in_order(work_items, process, max(1, int(args.workers)))
        jsonl_path = out_dir / "compare_results.jsonl"
        write_pose33_jsonl(jsonl_path, results)
        if stager is not None:
            all_staged = [*std_staged, *(pair for r in results for pair in r[5])]
            stager.commit_in_order(all_staged)
    finally:
        if stager is not None:
            stager.cleanup()

    rows = [r[1] for r in results]
    csv_path = out_dir / "compare_results.csv"
    write_dict_csv(csv_path, rows)
    if enable_error_analysis and bool(args.rules):
        write_dict_csv(
            out_dir / "error_rules.csv", [x for r in results for x in r[2]], _ERROR_RULE_FIELDS
        )
    if enable_error_analysis:
        write_dict_csv(
            out_dir / "error_joints.csv", [x for r in results for x in r[3]], _ERROR_JOINT_FIELDS
        )

    print(f"Saved templates: {templates[0]} , {templates[1]}")
    print(f"Saved results:   {csv_path}")
    print(f"Saved jsonl:     {jsonl_path}")
    if export_raw_enabled:
        print(f"Saved skeleton:  {out_dir / 'skeleton'}")
    if enable_error_analysis and bool(args.rules):
        print(f"Saved error rules: {out_dir / 'error_rules.csv'}")
    if enable_error_analysis:
        print(f"Saved error joints: {out_dir / 'error_joints.csv'}")


def main() -> None:
    args = _parse_args()
    if args.action != "both":
        print("--action 已不再使用（D-3）：规则按 --rule-action 指定的动作检查。")
    backend, feature_layout = normalize_backend_layout(args.backend, args.feature_layout)
    student_dir = Path(args.student_dir)
    if not student_dir.exists():
        raise FileNotFoundError(f"student_dir not found: {student_dir}")
    front_video, side_video = _standard_videos(args)
    out_dir = _prepare_out_dir(args)

    if bool(getattr(args, "paired", False)) and not is_default_pose33_path(backend, feature_layout):
        raise ValueError(
            "--paired 仅支持默认 MediaPipe pose33_v3 路径；body_core_v1 双文件批处理不在本期范围内。"
        )
    if not is_default_pose33_path(backend, feature_layout):
        run_body_core_batch(
            args=args,
            backend=backend,
            front_video=front_video,
            side_video=side_video,
            student_dir=student_dir,
            out_dir=out_dir,
        )
        return
    _run_pose33_batch(args, front_video, side_video, student_dir, out_dir)


if __name__ == "__main__":
    main()
