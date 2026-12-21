# -*- coding: utf-8 -*-
"""core.foundation.csv_io：UTF-8-SIG 字典 CSV 写出、列契约与跨入口复用测试。"""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.foundation import write_dict_csv


def _read_bom_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), f"缺少 UTF-8-SIG BOM: {path}"
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _read_bom_csv_rows(path: Path) -> list[list[str]]:
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), f"缺少 UTF-8-SIG BOM: {path}"
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.reader(fh))


def _verify_bench_annotate_csv(tmp_path: Path) -> None:
    from analysis import bench_annotate_metrics

    out = tmp_path / "bench" / "nested" / "metrics.csv"
    bench_annotate_metrics.write_csv(out, [])
    cols, rows = _read_bom_csv(out)
    assert cols == list(bench_annotate_metrics.CSV_COLUMNS)
    assert rows == []

    bench_annotate_metrics.write_csv(
        out,
        [
            {
                "sample_id": "s1",
                "gate_status": "需复核",
                "video": "示例.mp4",
                "extra_ignored": "drop_me",
            }
        ],
    )
    cols, rows = _read_bom_csv(out)
    assert cols == list(bench_annotate_metrics.CSV_COLUMNS)
    assert "extra_ignored" not in cols
    assert len(rows) == 1
    assert rows[0]["sample_id"] == "s1"
    assert rows[0]["gate_status"] == "需复核"
    assert rows[0]["video"] == "示例.mp4"


def _verify_calibration_csvs(tmp_path: Path) -> None:
    from analysis import calibration_stats

    specs = (
        (
            "calibration_pairwise.csv",
            "pairwise_rows",
            list(calibration_stats.PAIRWISE_CSV_COLUMNS),
        ),
        (
            "calibration_conf_sweep.csv",
            "yolo_conf_thr_sweep",
            list(calibration_stats.CONF_SWEEP_CSV_COLUMNS),
        ),
        (
            "calibration_per_sample.csv",
            "per_sample",
            list(calibration_stats.PER_SAMPLE_CSV_COLUMNS),
        ),
        (
            "calibration_multi_person_gate.csv",
            "multi_person_gate",
            list(calibration_stats.MULTI_PERSON_GATE_CSV_COLUMNS),
        ),
    )
    out_dir = tmp_path / "calibration"
    empty_summary = {key: [] for _fname, key, _cols in specs}
    calibration_stats.write_calibration_outputs(out_dir, empty_summary)
    for fname, _key, base_cols in specs:
        cols, rows = _read_bom_csv(out_dir / fname)
        assert cols == base_cols
        assert rows == []

    non_empty_summary = {
        key: [{base_cols[0]: "样本甲", "extra_note": "备注"}] for _fname, key, base_cols in specs
    }
    calibration_stats.write_calibration_outputs(out_dir, non_empty_summary)
    for fname, _key, base_cols in specs:
        cols, rows = _read_bom_csv(out_dir / fname)
        assert cols == [*base_cols, "extra_note"]
        assert len(rows) == 1
        assert rows[0][base_cols[0]] == "样本甲"
        assert rows[0]["extra_note"] == "备注"

    calibration_stats.write_calibration_outputs(out_dir, empty_summary)
    for fname, _key, base_cols in specs:
        cols, rows = _read_bom_csv(out_dir / fname)
        assert cols == base_cols
        assert rows == []


def _verify_offline_profile_csv(tmp_path: Path) -> None:
    from analysis import offline_matching_report

    expected_cols = [
        "profile_id",
        "target",
        "mode",
        "stage",
        "seconds",
        "percent",
        "count",
        "frames",
        "fps",
        "combined_percent",
        "score",
    ]
    out_dir = tmp_path / "profile"
    _json_path, csv_path = offline_matching_report.write_profile(out_dir, {"records": []})
    cols, rows = _read_bom_csv(csv_path)
    assert cols == expected_cols
    assert rows == []

    payload = {
        "records": [
            {
                "profile_id": "p1",
                "target": "直拳示例",
                "mode": "dual",
                "frames": 12,
                "fps": 30.0,
                "combined_percent": 85,
                "score": 0.85,
                "ignored_rec": "drop_rec",
                "stages": [
                    {
                        "stage": "video_io_read",
                        "seconds": 0.25,
                        "percent": 100.0,
                        "count": 1,
                        "ignored_stage": "drop_stage",
                    }
                ],
            }
        ]
    }
    _json_path, csv_path = offline_matching_report.write_profile(out_dir, payload)
    cols, rows = _read_bom_csv(csv_path)
    assert cols == expected_cols
    assert "ignored_rec" not in cols
    assert "ignored_stage" not in cols
    assert rows == [
        {
            "profile_id": "p1",
            "target": "直拳示例",
            "mode": "dual",
            "stage": "video_io_read",
            "seconds": "0.25",
            "percent": "100.0",
            "count": "1",
            "frames": "12",
            "fps": "30.0",
            "combined_percent": "85",
            "score": "0.85",
        }
    ]


def _verify_yolo_spike_csv(tmp_path: Path) -> None:
    from analysis import yolo_report

    expected_cols = [
        "video",
        "frames",
        "mp_fps_infer",
        "yolo_fps_infer",
        "fps_speedup_infer",
        "mp_miss_rate",
        "yolo_miss_rate",
        "mp_jitter_body_core",
        "yolo_jitter_body_core",
        "cross_diff_median",
        "cross_diff_p90",
        "yolo_multi_person_frames",
        "yolo_max_persons",
        "yolo_backend",
        "yolo_raw_layout",
        "yolo_feature_layout",
        "yolo_capability",
        "yolo_score_authorized",
        "yolo_calibration_status",
        "yolo_display_scope",
    ]
    out = tmp_path / "spike" / "spike.csv"
    yolo_report.write_spike_csv(out, [])
    raw_rows = _read_bom_csv_rows(out)
    assert raw_rows == [expected_cols]

    normal = {
        "video": "正常示例.mp4",
        "frames": 10,
        "fps_speedup_infer": 2.0,
        "mediapipe": {"fps_infer": 20.0, "miss_rate": 0.0, "jitter_body_core": 0.01},
        "yolo": {
            "fps_infer": 40.0,
            "miss_rate": 0.1,
            "jitter_body_core": 0.02,
            "multi_person_frames": 0,
            "max_persons": 1,
            **yolo_report.YOLO_ARTIFACT_METADATA,
        },
        "cross_backend_body_core_diff": {"median_diff": 0.03, "p90_diff": 0.05},
    }
    yolo_report.write_spike_csv(out, [normal, {"video": "坏视频.mp4", "error": "解码失败"}])
    raw_rows = _read_bom_csv_rows(out)
    assert len(raw_rows) == 3
    assert raw_rows[0] == expected_cols
    normal_map = dict(zip(raw_rows[0], raw_rows[1]))
    assert normal_map["video"] == "正常示例.mp4"
    assert normal_map["yolo_backend"] == "yolo"
    assert normal_map["yolo_score_authorized"] == "False"
    assert raw_rows[2] == ["坏视频.mp4", "ERROR", "解码失败"]


_POSE33_SUMMARY_COLUMNS = [
    "video",
    "front_score",
    "side_score",
    "combined_percent",
    "front_rule_issues",
    "side_rule_issues",
    "front_rule_unable",
    "side_rule_unable",
    "front_segment",
    "side_segment",
    "front_matches",
    "side_matches",
    "pose_variant",
    "fps",
]

_TECH_EVAL_POSE33_COLUMNS = [
    "video",
    "view_mode",
    "重心(侧面优先)",
    "重心说明",
    "重心原因类型",
    "重心缺失关键点",
    "重心_侧面",
    "重心_侧面说明",
    "重心_侧面原因类型",
    "重心_侧面缺失关键点",
    "重心_正面",
    "重心_正面说明",
    "重心_正面原因类型",
    "重心_正面缺失关键点",
    "回收速度",
    "回收速度说明",
    "回收速度原因类型",
    "回收速度缺失关键点",
    "发力顺序",
    "发力顺序说明",
    "发力顺序原因类型",
    "发力顺序缺失关键点",
    "拳面角度",
    "拳面角度说明",
    "拳面角度原因类型",
    "拳面角度缺失关键点",
    "backend",
    "重心_CoM(方案3)",
    "重心_CoM说明",
    "重心_CoM原因类型",
    "重心_CoM缺失关键点",
]


def _dual_result(front_tpl, side_tpl, video, *, rules=(), joints=()):
    from core.evaluation import DualCompareResult

    front_rules = tuple(r for r in rules if r.view == "front")
    side_rules = tuple(r for r in rules if r.view == "side")
    return DualCompareResult(
        front_template_path=Path(front_tpl),
        side_template_path=Path(side_tpl),
        video_path=Path(video),
        pose_variant="full",
        fps=30.0,
        front_score=0.6 if rules else 0.8,
        side_score=0.8 if rules else 0.7,
        combined_score=0.7 if rules else 0.75,
        combined_percent=70 if rules else 75,
        front_matches=[],
        side_matches=[],
        front_rule_checks=front_rules,
        side_rule_checks=side_rules,
        front_joint_errors=tuple(joints),
        side_joint_errors=(),
    )


def _sample_rule_checks_and_joints():
    from core.evaluation import JointErrorStat, RuleCheck

    rules = (
        RuleCheck(
            check_id="front_guard",
            code="G1",
            name="前手护头",
            segment="stance",
            phase="hold",
            view="front",
            state="violation",
            skip_reason="",
            violation_ratio=0.4,
            valid_frames=10,
            total_frames=12,
            detail="护手偏低",
            missing_landmarks=(),
        ),
        RuleCheck(
            check_id="side_elbow",
            code="E1",
            name="肘部夹紧",
            segment="stance",
            phase="hold",
            view="side",
            state="unable",
            skip_reason="点位缺失",
            violation_ratio=0.0,
            valid_frames=0,
            total_frames=12,
            detail="手腕不可见",
            missing_landmarks=("left_wrist",),
        ),
    )
    joints = (
        JointErrorStat(
            joint="left_wrist",
            mean_dist=0.12,
            p90_dist=0.25,
            max_dist=0.31,
            valid_frames=8,
        ),
    )
    return rules, joints


def _verify_batch_dual_compare_csvs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from batch import batch_dual_compare
    from batch.pose33_outputs import ERROR_JOINT_FIELDS, ERROR_RULE_FIELDS

    std_front = tmp_path / "std_front.mp4"
    std_side = tmp_path / "std_side.mp4"
    student_dir = tmp_path / "students"
    student_dir.mkdir()
    for p in (std_front, std_side, student_dir / "学员甲.mp4"):
        p.write_bytes(b"video")

    def fake_create_template_pair(_videos, *, out_paths, pose_variant="full", **kwargs):
        created = []
        for view, target in out_paths.items():
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                target,
                features=np.zeros((2, 22, 2), dtype=np.float32),
                meta=np.array(
                    {"pose_variant": pose_variant, "feature_layout": "pose33_v3"}, dtype=object
                ),
            )
            created.append(SimpleNamespace(view=view, path=Path(target)))
        return created

    monkeypatch.setattr(batch_dual_compare, "create_template_pair", fake_create_template_pair)
    args = SimpleNamespace(
        pose="full",
        rules=True,
        rule_action="stance",
        rule_stance="left",
        error_analysis=True,
        paired=False,
        export_raw=False,
        workers=1,
        foreground_recording=False,
    )

    monkeypatch.setattr(
        batch_dual_compare,
        "compare_dual",
        lambda _s, f_tpl, s_tpl, v, *_a, **_kw: _dual_result(f_tpl, s_tpl, v),
    )
    out_empty = tmp_path / "dual_empty"
    batch_dual_compare.run_pose33_batch(args, std_front, std_side, student_dir, out_empty)
    cols, rows = _read_bom_csv(out_empty / "compare_results.csv")
    assert cols == _POSE33_SUMMARY_COLUMNS
    assert len(rows) == 1 and rows[0]["combined_percent"] == "75"
    assert _read_bom_csv(out_empty / "error_rules.csv") == (list(ERROR_RULE_FIELDS), [])
    assert _read_bom_csv(out_empty / "error_joints.csv") == (list(ERROR_JOINT_FIELDS), [])

    rules, joints = _sample_rule_checks_and_joints()
    monkeypatch.setattr(
        batch_dual_compare,
        "compare_dual",
        lambda _s, f_tpl, s_tpl, v, *_a, **_kw: _dual_result(
            f_tpl, s_tpl, v, rules=rules, joints=joints
        ),
    )
    out_filled = tmp_path / "dual_filled"
    batch_dual_compare.run_pose33_batch(args, std_front, std_side, student_dir, out_filled)
    cols, rows = _read_bom_csv(out_filled / "compare_results.csv")
    assert cols == _POSE33_SUMMARY_COLUMNS
    assert rows[0]["front_rule_issues"] == "1" and rows[0]["side_rule_unable"] == "1"
    r_cols, r_rows = _read_bom_csv(out_filled / "error_rules.csv")
    assert r_cols == list(ERROR_RULE_FIELDS) and len(r_rows) == 2
    assert r_rows[0]["rule_name"] == "前手护头" and r_rows[0]["detail"] == "护手偏低"
    assert r_rows[1]["missing_landmarks"] == "left_wrist"
    j_cols, j_rows = _read_bom_csv(out_filled / "error_joints.csv")
    assert j_cols == list(ERROR_JOINT_FIELDS)
    assert j_rows == [
        {
            "video": "学员甲.mp4",
            "view": "front",
            "joint": "left_wrist",
            "mean_dist": "0.12",
            "p90_dist": "0.25",
            "max_dist": "0.31",
            "valid_frames": "8",
        }
    ]


def _verify_body_core_compare_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import core.evaluation as evaluation
    import core.pose.backends as backends
    import core.services as services
    from batch import body_core_compare
    from batch.backend_options import BATCH_META_FIELDS
    from core.evaluation import BodyCoreMatchResult

    std_front = tmp_path / "bc_front.mp4"
    std_side = tmp_path / "bc_side.mp4"
    student_dir = tmp_path / "bc_students"
    student_dir.mkdir()
    student_video = student_dir / "示例学员.mp4"
    for p in (std_front, std_side, student_video):
        p.write_bytes(b"video")

    def fake_create_bc_template(
        video, *, out_path, backend="mediapipe", pose_variant="full", **kwargs
    ):
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            features=np.zeros((2, 12, 2), dtype=np.float32),
            meta=np.array(
                {
                    "feature_layout": "body_core_v1",
                    "backend": backend,
                    "pose_variant": pose_variant,
                },
                dtype=object,
            ),
        )
        return target

    def fake_extract_bc(video, **kwargs):
        return np.zeros((2, 12, 2), dtype=np.float32), 30.0, {"backend": "mediapipe"}

    def fake_match_bc(tpl, video, **kwargs):
        is_side = "side" in Path(tpl).name
        return BodyCoreMatchResult(
            template_path=Path(tpl),
            video_path=Path(video),
            backend="mediapipe",
            feature_layout="body_core_v1",
            fps=30.0,
            start_frame=0,
            end_frame=1,
            cost=1.2,
            avg_cost=0.6,
            score=0.51 if is_side else 0.42,
            baseline=0.6,
            calibration_status="unvalidated",
            valid_frame_ratio=1.0,
            review_required=is_side,
        )

    monkeypatch.setattr(services, "create_body_core_template", fake_create_bc_template)
    monkeypatch.setattr(backends, "extract_body_core_features", fake_extract_bc)
    monkeypatch.setattr(evaluation, "match_body_core_template", fake_match_bc)

    args = SimpleNamespace(pose="full", rules=False, workers=1, foreground_recording=False)
    out_dir = tmp_path / "bc_out"
    body_core_compare.run_body_core_batch(
        args=args,
        backend="mediapipe",
        front_video=std_front,
        side_video=std_side,
        student_dir=student_dir,
        out_dir=out_dir,
    )
    cols, rows = _read_bom_csv(out_dir / "compare_results.csv")
    assert cols[0] == "video"
    assert cols[1 : 1 + len(BATCH_META_FIELDS)] == list(BATCH_META_FIELDS)
    assert {"review_status", "front_debug_score", "side_debug_score"}.issubset(cols)
    assert "front_score" not in cols
    assert "combined_percent" not in cols
    assert len(rows) == 1
    assert rows[0]["review_status"] == "需人工复核"
    assert rows[0]["front_debug_score"] == "0.42"
    assert rows[0]["side_debug_score"] == "0.51"


def _verify_batch_export_skeleton_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from batch import batch_export_skeleton
    from batch.backend_options import BATCH_META_FIELDS

    source_dir = tmp_path / "export_src"
    action_dir = source_dir / "直拳"
    action_dir.mkdir(parents=True)
    (action_dir / "示例.mp4").write_bytes(b"video")

    out_dir = tmp_path / "export_out"
    existing_npz = out_dir / "直拳" / "示例_pose33_full.npz"
    existing_npz.parent.mkdir(parents=True)
    np.savez_compressed(
        existing_npz,
        landmarks=np.zeros((2, 33, 4), dtype=np.float32),
        meta=np.array(
            {
                "fps": 25.0,
                "frame_count": 2,
                "width": 640,
                "height": 480,
                "backend": "mediapipe",
                "model_name": "pose_landmarker_full",
            },
            dtype=object,
        ),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch_export_skeleton.py",
            "--source_dir",
            str(source_dir),
            "--out_dir",
            str(out_dir),
            "--no_video",
        ],
    )
    batch_export_skeleton.main()

    expected_cols = [
        "action",
        "video_name",
        "source_video",
        "skeleton_npz",
        "skeleton_video",
        "pose_variant",
        "fps",
        "frame_count",
        "width",
        "height",
        *BATCH_META_FIELDS,
    ]
    cols, rows = _read_bom_csv(out_dir / "manifest.csv")
    assert cols == expected_cols
    assert len(rows) == 1
    assert rows[0]["action"] == "直拳"
    assert rows[0]["video_name"] == "示例.mp4"
    assert rows[0]["pose_variant"] == "full"
    assert rows[0]["fps"] == "25.0"
    assert rows[0]["backend"] == "mediapipe"


def _verify_batch_tech_eval_csvs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import core.pose.backends as backends
    from batch import batch_tech_eval
    from batch.backend_options import BATCH_META_FIELDS
    from core.evaluation import IndicatorResult, TechEvalResult

    video_dir = tmp_path / "tech_videos"
    video_dir.mkdir()
    video = video_dir / "直拳测试.mp4"
    video.write_bytes(b"video")

    def fake_evaluate(path, **kwargs):
        ind_ok = IndicatorResult(status="合格", reason="达标", backend="mediapipe")
        ind_na = IndicatorResult(
            status="无法判定",
            reason="缺关键点",
            detail={"primary_cause": "missing_wrist"},
            missing_landmarks=("left_wrist",),
            backend="mediapipe",
        )
        return TechEvalResult(
            video_path=Path(path),
            pose_variant="heavy",
            fps=30.0,
            view_mode="side",
            front_segment=None,
            side_segment=(0, 5),
            cog_final=ind_ok,
            cog_side=ind_ok,
            cog_front=ind_na,
            cog_com=None,
            retract_speed=ind_ok,
            force_sequence=ind_ok,
            wrist_angle=ind_na,
        )

    monkeypatch.setattr(batch_tech_eval, "evaluate_video_detail", fake_evaluate)
    pose33_out = tmp_path / "tech_pose33"
    monkeypatch.setattr(
        sys,
        "argv",
        ["batch_tech_eval.py", "--video_dir", str(video_dir), "--out_dir", str(pose33_out)],
    )
    batch_tech_eval.main()

    cols, rows = _read_bom_csv(pose33_out / "tech_report.csv")
    assert cols == _TECH_EVAL_POSE33_COLUMNS
    assert len(rows) == 1
    assert rows[0]["video"] == "直拳测试.mp4"
    assert rows[0]["重心(侧面优先)"] == "合格"
    assert rows[0]["重心_正面"] == "无法判定"
    assert rows[0]["重心_正面缺失关键点"] == "left_wrist"
    assert rows[0]["重心_CoM(方案3)"] == "未评估"

    def fake_extract_bc(path, **kwargs):
        return (
            np.zeros((2, 12, 2), dtype=np.float32),
            30.0,
            {"backend": "mediapipe", "review_required": False},
        )

    monkeypatch.setattr(backends, "extract_body_core_features", fake_extract_bc)
    bc_out = tmp_path / "tech_bc"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch_tech_eval.py",
            "--video_dir",
            str(video_dir),
            "--out_dir",
            str(bc_out),
            "--backend",
            "mediapipe",
            "--feature-layout",
            "body_core_v1",
        ],
    )
    batch_tech_eval.main()
    cols, rows = _read_bom_csv(bc_out / "tech_report.csv")
    # base dict 已在 CoM 前插入 "backend"，csv_meta_fields 更新原位并追加其余元数据列
    assert cols == [*_TECH_EVAL_POSE33_COLUMNS, *BATCH_META_FIELDS[1:], "review_status"]
    assert len(rows) == 1
    assert rows[0]["view_mode"] == "skipped"
    assert rows[0]["review_status"] == "未标定跳过"


def test_analysis_csv_consumers_write_utf8_bom_headers_and_empty_tables(tmp_path):
    _verify_bench_annotate_csv(tmp_path)
    _verify_calibration_csvs(tmp_path)
    _verify_offline_profile_csv(tmp_path)
    _verify_yolo_spike_csv(tmp_path)


def test_batch_csv_consumers_write_utf8_bom_headers_and_empty_tables(tmp_path, monkeypatch):
    _verify_batch_dual_compare_csvs(tmp_path, monkeypatch)
    _verify_body_core_compare_csv(tmp_path, monkeypatch)
    _verify_batch_export_skeleton_csv(tmp_path, monkeypatch)
    _verify_batch_tech_eval_csvs(tmp_path, monkeypatch)


def test_write_dict_csv_creates_parent_merges_keys_and_validates_fieldnames(tmp_path):
    # 自动建父目录、UTF-8-SIG、异构键按首次出现顺序合并
    out = tmp_path / "nested" / "sub" / "out.csv"
    write_dict_csv(out, [{"a": 1, "b": "甲"}, {"a": 2, "c": "乙"}])
    assert out.read_bytes().startswith(b"\xef\xbb\xbf")
    parsed = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    assert parsed == [{"a": "1", "b": "甲", "c": ""}, {"a": "2", "b": "", "c": "乙"}]

    # 拒止裸字符串或字节串列名
    with pytest.raises(TypeError, match="fieldnames"):
        write_dict_csv(tmp_path / "bad_str.csv", [{"a": 1}], fieldnames="ab")
    with pytest.raises(TypeError, match="fieldnames"):
        write_dict_csv(tmp_path / "bad_bytes.csv", [{"a": 1}], fieldnames=b"ab")


def test_write_dict_csv_empty_rows_and_overwrite_lifecycle(tmp_path):
    # 空行且未指定表头时不写出 0 字节残文件
    empty_out = tmp_path / "empty.csv"
    write_dict_csv(empty_out, [])
    assert not empty_out.exists()

    # 显式指定表头时即使空行也自动建目录并写出带 BOM 表头
    header_only = tmp_path / "missing_dir" / "header_only.csv"
    write_dict_csv(header_only, [], fieldnames=["col1", "col2"])
    assert header_only.read_bytes().startswith(b"\xef\xbb\xbf")
    assert header_only.read_text(encoding="utf-8-sig").strip() == "col1,col2"

    # 已有非空文件被空行 + 显式表头覆写时，必须清零旧数据行
    write_dict_csv(header_only, [{"col1": "v1", "col2": "v2"}], fieldnames=["col1", "col2"])
    assert list(csv.DictReader(header_only.open(encoding="utf-8-sig"))) == [
        {"col1": "v1", "col2": "v2"}
    ]
    write_dict_csv(header_only, [], fieldnames=["col1", "col2"])
    assert header_only.read_bytes().startswith(b"\xef\xbb\xbf")
    with header_only.open(encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["col1", "col2"]
        assert list(reader) == []


def test_write_dict_csv_extrasaction_modes(tmp_path):
    # 默认 extrasaction="raise" 捕获多余/拼错字段；显式 "ignore" 按给定列投影
    strict_out = tmp_path / "strict.csv"
    with pytest.raises(ValueError, match="typo"):
        write_dict_csv(strict_out, [{"a": 1, "typo": 2}], fieldnames=["a"])

    projected_out = tmp_path / "projected.csv"
    write_dict_csv(projected_out, [{"a": 1, "extra": 2}], fieldnames=["a"], extrasaction="ignore")
    assert list(csv.DictReader(projected_out.open(encoding="utf-8-sig"))) == [{"a": "1"}]
