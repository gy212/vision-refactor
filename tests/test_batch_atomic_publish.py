# -*- coding: utf-8 -*-
"""批处理报表与可选原始骨架成组原子发布契约测试（Issue #133）。"""

from __future__ import annotations

import csv
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest

from batch import batch_dual_compare, body_core_compare, staged_publish
from batch.backend_options import BATCH_META_FIELDS, yolo_batch_meta
from batch.pose33_outputs import ERROR_JOINT_FIELDS, ERROR_RULE_FIELDS
from batch.raw_skeleton_staging import RawSkeletonStager
from core.evaluation import DualCompareResult, JointErrorStat, RepetitionMatch, RuleCheck
from core.foundation import atomic_io

_POSE33_FIELDS = (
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
)
_BODY_CORE_FIELDS = (
    "video",
    *BATCH_META_FIELDS,
    "review_status",
    "front_debug_score",
    "side_debug_score",
    "front_avg_cost",
    "side_avg_cost",
    "front_valid_frame_ratio",
    "side_valid_frame_ratio",
    "front_review_required",
    "side_review_required",
    "max_persons",
    "multi_person_frames",
)
_STD_SKEL = ("standard_front_raw_full.npz", "standard_side_raw_full.npz")
_STU_SKEL = ("stu_a_front_raw_full.npz", "stu_a_side_raw_full.npz")
_OPT_NAMES = ("error_rules.csv", "error_joints.csv")


def _p33_args(**kw) -> SimpleNamespace:
    base = dict(
        pose="full",
        rules=False,
        rule_action="stance",
        rule_stance="left",
        error_analysis=False,
        paired=False,
        export_raw=False,
        workers=1,
        foreground_recording=False,
    )
    return SimpleNamespace(**{**base, **kw})


def _run_bc(f: Path, s: Path, sd: Path, out: Path, *, stop_evt: Event | None = None) -> None:
    args = SimpleNamespace(pose="full", rules=False, workers=1)
    body_core_compare.run_body_core_batch(
        args=args,
        backend="yolo",
        front_video=f,
        side_video=s,
        student_dir=sd,
        out_dir=out,
        stop_evt=stop_evt,
    )


def _ws(root: Path, students: tuple[str, ...] = ("stu_a.mp4",), *, mk_out: bool = True):
    root.mkdir(parents=True, exist_ok=True)
    front, side, sdir, out = root / "front.mp4", root / "side.mp4", root / "students", root / "out"
    sdir.mkdir(exist_ok=True)
    if mk_out:
        out.mkdir(exist_ok=True)
    for p in (front, side):
        p.write_bytes(b"std")
    for name in students:
        (sdir / name).write_bytes(f"v:{name}".encode())
    return front, side, sdir, out


def _fake_tpl_pair(_videos, *, out_paths, pose_variant: str = "full", **_kw):
    items = []
    for view, target in out_paths.items():
        p = Path(target)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {"pose_variant": pose_variant, "feature_layout": "pose33_v3"}
        np.savez_compressed(
            p, features=np.zeros((2, 22, 2), np.float32), meta=np.array(meta, object)
        )
        items.append(SimpleNamespace(view=view, path=p))
    return items


def _patch_p33(mp, *, pct=90, opt=False, marker=2.0, cmp_hook=None, raw_hook=None) -> None:
    rule = RuleCheck(
        check_id="stance_check",
        code="S01",
        name="站姿",
        segment="stance",
        phase="start",
        view="front",
        state="violation",
        skip_reason=None,
        violation_ratio=0.25,
        valid_frames=8,
        total_frames=10,
        detail="偏差",
        missing_landmarks=("left_ankle",),
    )
    joint = JointErrorStat("left_elbow", 0.1, 0.2, 0.3, 10)
    rules, joints = ((rule,), (joint,)) if opt else (None, None)

    def fake_cmp(_sc, ft, st, vid, *_a, **_kw):
        v = Path(vid)
        res = DualCompareResult(
            Path(ft),
            Path(st),
            v,
            "full",
            30.0,
            pct / 100.0,
            pct / 100.0,
            pct / 100.0,
            pct,
            (RepetitionMatch(1, 2, 0.1, 0.9),),
            (RepetitionMatch(3, 4, 0.2, 0.8),),
            (1, 2),
            (3, 4),
            rules,
            rules,
            joints,
            joints,
        )
        if cmp_hook:
            cmp_hook(v, res)
        return res

    def fake_raw(vid, *, pose_variant="full", start_frame=None, end_frame=None):
        v = Path(vid)
        if raw_hook:
            raw_hook(v, start_frame, end_frame)
        return np.full((2, 33, 4), marker, np.float32), {
            "pose_variant": pose_variant,
            "source_name": v.name,
        }

    mp.setattr(batch_dual_compare, "create_template_pair", _fake_tpl_pair)
    mp.setattr(batch_dual_compare, "compare_dual", fake_cmp)
    mp.setattr(batch_dual_compare, "extract_pose_raw", fake_raw)


def _patch_bc(mp: pytest.MonkeyPatch, *, score: float = 0.65) -> None:
    from core import evaluation, services
    from core.pose import backends

    def fake_tpl(_v, *, backend, pose_variant, out_path, yolo_model):
        del yolo_model
        meta = {
            **yolo_batch_meta({"model_name": "fake.pt"}),
            "backend": backend,
            "pose_variant": pose_variant,
        }
        t = Path(out_path)
        t.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            t, features=np.zeros((2, 12, 2), np.float32), meta=np.array(meta, object)
        )
        return t

    def fake_extract(_v, **kw):
        m = {
            "backend": str(kw["backend"]),
            "display_scope": "internal",
            "body_core_valid_frame_ratio": 1.0,
        }
        return np.zeros((3, 12, 2), np.float32), 30.0, m

    def fake_match(tpl, vid, **_kw):
        return SimpleNamespace(
            template_path=Path(tpl),
            video_path=Path(vid),
            backend="yolo",
            feature_layout="body_core_v1",
            start_frame=1,
            end_frame=2,
            cost=1.0,
            avg_cost=0.5,
            score=score,
            calibration_status="unvalidated",
            valid_frame_ratio=0.9,
            review_required=False,
            multi_person_detected=False,
            max_persons=1,
            multi_person_frames=0,
            multi_person_gate_source="",
        )

    mp.setattr(services, "create_body_core_template", fake_tpl)
    mp.setattr(backends, "extract_body_core_features", fake_extract)
    mp.setattr(evaluation, "match_body_core_template", fake_match)


def _seed_p33(out: Path, *, opt=True, skeletons=(*_STD_SKEL, *_STU_SKEL)) -> dict[Path, bytes]:
    out.mkdir(parents=True, exist_ok=True)
    c, j = out / "compare_results.csv", out / "compare_results.jsonl"
    c.write_text("video,combined_percent\nold_stu,11\n", encoding="utf-8-sig")
    j.write_text(json.dumps({"batch": "old", "combined_percent": 11}) + "\n", encoding="utf-8")
    snap = {c: c.read_bytes(), j: j.read_bytes()}
    if opt:
        for name, cols in zip(_OPT_NAMES, (ERROR_RULE_FIELDS, ERROR_JOINT_FIELDS)):
            p = out / name
            p.write_text(",".join(cols) + "\nold\n", encoding="utf-8-sig")
            snap[p] = p.read_bytes()
        skel = out / "skeleton"
        skel.mkdir(parents=True, exist_ok=True)
        for name in skeletons:
            p = skel / name
            p.write_bytes(f"OLD:{name}".encode())
            snap[p] = p.read_bytes()
    return snap


def _seed_bc(out: Path) -> dict[Path, bytes]:
    out.mkdir(parents=True, exist_ok=True)
    c, j = out / "compare_results.csv", out / "compare_results.jsonl"
    c.write_text("old_bc_csv\n", encoding="utf-8-sig")
    j.write_text(json.dumps({"batch": "old_bc"}) + "\n", encoding="utf-8")
    return {c: c.read_bytes(), j: j.read_bytes()}


def _assert_same(snap: dict[Path, bytes]) -> None:
    for path, data in snap.items():
        assert path.exists() and path.read_bytes() == data, path


def _assert_clean(out: Path) -> None:
    assert not [p for p in out.rglob("*") if p.suffix in {".tmp", ".bak"}]


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        r = csv.DictReader(fh)
        return list(r.fieldnames or ()), list(r)


def _read_jsonl(path: Path) -> list[dict]:
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines()]


def _npz_src(path: Path) -> str:
    with np.load(path, allow_pickle=True) as d:
        return str(dict(d["meta"].item())["source_name"])


def _spy_commit(mp: pytest.MonkeyPatch, *, fast_retry: bool = True) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []
    real = staged_publish.atomic_commit_staged

    def wrapped(pairs, *, durable=True, check_cancelled=None, wait_retry=None, on_commit=None):
        plist = [(Path(s), Path(d)) for s, d in pairs]
        calls.append({"pairs": plist, "wait_retry": wait_retry})
        retry = wait_retry
        if fast_retry:
            retry = (lambda _d: check_cancelled()) if check_cancelled else (lambda _d: None)
        return real(
            plist,
            durable=durable,
            check_cancelled=check_cancelled,
            wait_retry=retry,
            on_commit=on_commit,
        )

    mp.setattr(staged_publish, "atomic_commit_staged", wrapped)
    return calls


def _lock_replace(mp: pytest.MonkeyPatch, target: str, stage: str) -> None:
    real = os.replace

    def fake(src, dst):
        sp, dp = Path(src), Path(dst)
        if (stage == "dst_to_bak" and sp.name == target and dp.suffix == ".bak") or (
            stage == "src_to_dst" and dp.name == target and sp.suffix == ".tmp"
        ):
            raise PermissionError(f"locked: {target}")
        real(src, dst)

    mp.setattr(atomic_io.os, "replace", fake)


def _assert_absent(out: Path, names: tuple[str, ...]) -> None:
    for rel in names:
        assert not (out / rel).exists()
    assert not list((out / "skeleton").glob("*.npz"))


def test_t1_grouped_publish_pose33_and_body_core_single_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    f, s, sd, out = _ws(tmp_path)
    _patch_p33(monkeypatch, pct=92, opt=True, marker=3.0)
    calls = _spy_commit(monkeypatch)
    batch_dual_compare.run_pose33_batch(
        _p33_args(rules=True, error_analysis=True, export_raw=True), f, s, sd, out
    )
    assert len(calls) == 1
    pairs = calls[0]["pairs"]
    assert isinstance(pairs, list) and all(
        a.parent == b.parent and a.suffix == ".tmp" for a, b in pairs
    )
    expected = {
        out / "compare_results.jsonl",
        out / "compare_results.csv",
        *(out / n for n in _OPT_NAMES),
    }
    expected |= {out / "skeleton" / n for n in (*_STD_SKEL, *_STU_SKEL)}
    assert {b for _a, b in pairs} == expected
    cols, rows = _read_csv(out / "compare_results.csv")
    assert tuple(cols) == _POSE33_FIELDS and [int(r["combined_percent"]) for r in rows] == [92]
    assert tuple(_read_csv(out / "error_rules.csv")[0]) == ERROR_RULE_FIELDS
    assert tuple(_read_csv(out / "error_joints.csv")[0]) == ERROR_JOINT_FIELDS
    assert [p["combined_percent"] for p in _read_jsonl(out / "compare_results.jsonl")] == [92]
    assert _npz_src(out / "skeleton" / "stu_a_front_raw_full.npz") == "stu_a.mp4"
    _assert_clean(out)
    text = capsys.readouterr().out
    for tag in ("Saved templates: ", "Saved results:   ", "Saved jsonl:     ", "Saved skeleton:  "):
        assert tag in text
    assert "Saved error rules: " in text and "Saved error joints: " in text

    bc_out = tmp_path / "bc_out"
    _patch_bc(monkeypatch, score=0.44)
    bc_calls = _spy_commit(monkeypatch)
    _run_bc(f, s, sd, bc_out)
    assert len(bc_calls) == 1
    bc_pairs = bc_calls[0]["pairs"]
    assert isinstance(bc_pairs, list)
    assert {b for _a, b in bc_pairs} == {
        bc_out / "compare_results.jsonl",
        bc_out / "compare_results.csv",
    }
    assert all(a.parent == b.parent and a.suffix == ".tmp" for a, b in bc_pairs)
    bc_cols, bc_rows = _read_csv(bc_out / "compare_results.csv")
    assert tuple(bc_cols) == _BODY_CORE_FIELDS and bc_rows[0]["score_authorized"] == "False"
    assert "front_score" not in bc_cols and "combined_percent" not in bc_cols
    assert (
        _read_jsonl(bc_out / "compare_results.jsonl")[0]["front_debug_match"]["score_authorized"]
        is False
    )
    _assert_clean(bc_out)
    bc_text = capsys.readouterr().out
    assert "Saved debug/calibration results:" in bc_text and "Saved jsonl:" in bc_text


@pytest.mark.parametrize(
    ("opt", "target", "stage"),
    [
        (False, "compare_results.csv", "dst_to_bak"),
        (True, "compare_results.csv", "dst_to_bak"),
        (True, "compare_results.csv", "src_to_dst"),
        (True, "error_rules.csv", "dst_to_bak"),
    ],
)
def test_t2_reused_dir_locked_csv_rolls_back_all_targets(
    tmp_path, monkeypatch, capsys, opt: bool, target: str, stage: str
) -> None:
    f, s, sd, out = _ws(tmp_path)
    snap = _seed_p33(out, opt=opt)
    _patch_p33(monkeypatch, pct=88, opt=opt)
    _spy_commit(monkeypatch)
    _lock_replace(monkeypatch, target, stage)
    with pytest.raises(PermissionError, match=target):
        batch_dual_compare.run_pose33_batch(
            _p33_args(rules=opt, error_analysis=opt, export_raw=opt), f, s, sd, out
        )
    _assert_same(snap)
    _assert_clean(out)
    assert "Saved " not in capsys.readouterr().out


def test_t3_first_run_and_mixed_reused_dir_failure_rollback(tmp_path, monkeypatch, capsys) -> None:
    _patch_p33(monkeypatch, pct=85, opt=True)
    _spy_commit(monkeypatch)
    args = _p33_args(rules=True, error_analysis=True, export_raw=True)

    f1, s1, sd1, out1 = _ws(tmp_path / "fresh", mk_out=False)
    with monkeypatch.context() as mp:
        _lock_replace(mp, "compare_results.csv", "src_to_dst")
        with pytest.raises(PermissionError, match="compare_results.csv"):
            batch_dual_compare.run_pose33_batch(args, f1, s1, sd1, out1)
    _assert_absent(out1, ("compare_results.csv", "compare_results.jsonl", *_OPT_NAMES))
    _assert_clean(out1)
    assert "Saved " not in capsys.readouterr().out

    f2, s2, sd2, out2 = _ws(tmp_path / "mixed")
    old_csv = out2 / "compare_results.csv"
    old_csv.write_text("video,combined_percent\nlocked,12\n", encoding="utf-8-sig")
    old_bytes = old_csv.read_bytes()
    with monkeypatch.context() as mp:
        _lock_replace(mp, "compare_results.csv", "dst_to_bak")
        with pytest.raises(PermissionError, match="compare_results.csv"):
            batch_dual_compare.run_pose33_batch(args, f2, s2, sd2, out2)
    assert old_csv.read_bytes() == old_bytes
    _assert_absent(out2, ("compare_results.jsonl", *_OPT_NAMES))
    _assert_clean(out2)
    assert "Saved " not in capsys.readouterr().out


def test_t4_and_t5_unlock_retry_and_body_core_channel_consistency(
    tmp_path, monkeypatch, capsys
) -> None:
    f, s, sd, out = _ws(tmp_path)
    snap = _seed_p33(out)
    _patch_p33(monkeypatch, pct=94, opt=True, marker=5.0)
    args = _p33_args(rules=True, error_analysis=True, export_raw=True)
    with monkeypatch.context() as mp:
        _spy_commit(mp)
        _lock_replace(mp, "compare_results.csv", "dst_to_bak")
        with pytest.raises(PermissionError):
            batch_dual_compare.run_pose33_batch(args, f, s, sd, out)
    _assert_same(snap)
    capsys.readouterr()

    batch_dual_compare.run_pose33_batch(args, f, s, sd, out)
    cols, rows = _read_csv(out / "compare_results.csv")
    assert tuple(cols) == _POSE33_FIELDS and [int(r["combined_percent"]) for r in rows] == [94]
    assert [p["combined_percent"] for p in _read_jsonl(out / "compare_results.jsonl")] == [94]
    assert (
        len(_read_csv(out / "error_rules.csv")[1]) == 2
        and len(_read_csv(out / "error_joints.csv")[1]) == 2
    )
    assert _npz_src(out / "skeleton" / "stu_a_front_raw_full.npz") == "stu_a.mp4"
    _assert_clean(out)
    assert "Saved results:   " in capsys.readouterr().out

    bc_out = tmp_path / "bc_out"
    bc_snap = _seed_bc(bc_out)
    _patch_bc(monkeypatch, score=0.77)
    with monkeypatch.context() as mp:
        _spy_commit(mp)
        _lock_replace(mp, "compare_results.csv", "dst_to_bak")
        with pytest.raises(PermissionError):
            _run_bc(f, s, sd, bc_out)
    _assert_same(bc_snap)
    _assert_clean(bc_out)
    assert "Saved " not in capsys.readouterr().out

    pre_stop = Event()
    pre_stop.set()
    with pytest.raises(InterruptedError):
        _run_bc(f, s, sd, bc_out, stop_evt=pre_stop)
    _assert_same(bc_snap)

    mid_stop, real_replace = Event(), os.replace
    with monkeypatch.context() as mp:

        def stop_mid(src, dst):
            real_replace(src, dst)
            if Path(src).suffix == ".tmp" and Path(dst).name == "compare_results.jsonl":
                mid_stop.set()

        mp.setattr(atomic_io.os, "replace", stop_mid)
        with pytest.raises(InterruptedError):
            _run_bc(f, s, sd, bc_out, stop_evt=mid_stop)
    _assert_same(bc_snap)
    _assert_clean(bc_out)
    assert "Saved " not in capsys.readouterr().out

    _run_bc(f, s, sd, bc_out)
    bc_cols, bc_rows = _read_csv(bc_out / "compare_results.csv")
    assert tuple(bc_cols) == _BODY_CORE_FIELDS and float(
        bc_rows[0]["front_debug_score"]
    ) == pytest.approx(0.77)
    assert bc_rows[0]["score_authorized"] == "False"
    assert (
        _read_jsonl(bc_out / "compare_results.jsonl")[0]["front_debug_match"]["score_authorized"]
        is False
    )
    _assert_clean(bc_out)
    assert "Saved debug/calibration results:" in capsys.readouterr().out


def test_t6_unrequested_optional_outputs_remain_untouched(tmp_path, monkeypatch) -> None:
    f, s, sd, out = _ws(tmp_path)
    snap = _seed_p33(out, skeletons=("legacy_raw.npz",))
    _patch_p33(monkeypatch, pct=81, opt=True)
    batch_dual_compare.run_pose33_batch(_p33_args(), f, s, sd, out)
    assert [int(r["combined_percent"]) for r in _read_csv(out / "compare_results.csv")[1]] == [81]
    assert [p["combined_percent"] for p in _read_jsonl(out / "compare_results.jsonl")] == [81]
    _assert_same(
        {
            p: snap[p]
            for p in (
                out / "error_rules.csv",
                out / "error_joints.csv",
                out / "skeleton" / "legacy_raw.npz",
            )
        }
    )

    _patch_p33(monkeypatch, pct=83, opt=True)
    batch_dual_compare.run_pose33_batch(_p33_args(error_analysis=True), f, s, sd, out)
    assert len(_read_csv(out / "error_joints.csv")[1]) == 2
    _assert_same(
        {p: snap[p] for p in (out / "error_rules.csv", out / "skeleton" / "legacy_raw.npz")}
    )

    locked_snap = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    with monkeypatch.context() as mp:
        _spy_commit(mp)
        _lock_replace(mp, "compare_results.csv", "dst_to_bak")
        with pytest.raises(PermissionError):
            batch_dual_compare.run_pose33_batch(_p33_args(), f, s, sd, out)
    _assert_same(locked_snap)
    _assert_clean(out)


def test_t7_cancel_and_keyboard_interrupt_rollback_cleanly(tmp_path, monkeypatch, capsys) -> None:
    f, s, sd, out = _ws(tmp_path)
    snap = _seed_p33(out)
    args = _p33_args(rules=True, error_analysis=True, export_raw=True)
    real_replace = os.replace

    stop1, raw_n = Event(), 0

    def cancel_after_raw(_v, _s, _e):
        nonlocal raw_n
        raw_n += 1
        if raw_n >= 4:
            stop1.set()

    _patch_p33(monkeypatch, pct=70, opt=True, raw_hook=cancel_after_raw)
    with pytest.raises(InterruptedError):
        batch_dual_compare.run_pose33_batch(args, f, s, sd, out, stop_evt=stop1)
    _assert_same(snap)
    _assert_clean(out)

    f2, s2, sd2, out2 = _ws(tmp_path / "mid_jsonl", students=("stu_a.mp4", "stu_b.mp4"))
    snap2 = _seed_p33(out2)
    stop2, real_jsonable = Event(), staged_publish.to_jsonable
    _patch_p33(monkeypatch, pct=71, opt=True)
    with monkeypatch.context() as mp:
        mp.setattr(staged_publish, "to_jsonable", lambda obj: (stop2.set(), real_jsonable(obj))[1])
        with pytest.raises(InterruptedError):
            batch_dual_compare.run_pose33_batch(args, f2, s2, sd2, out2, stop_evt=stop2)
    _assert_same(snap2)
    _assert_clean(out2)

    stop3 = Event()
    with monkeypatch.context() as mp:

        def cancel_after_first(src, dst):
            real_replace(src, dst)
            if Path(src).suffix == ".tmp" and Path(dst).name == "compare_results.jsonl":
                stop3.set()

        mp.setattr(atomic_io.os, "replace", cancel_after_first)
        with pytest.raises(InterruptedError):
            batch_dual_compare.run_pose33_batch(args, f, s, sd, out, stop_evt=stop3)
    _assert_same(snap)
    _assert_clean(out)

    stop4, retry_entered, attempts = Event(), Event(), 0
    spy = _spy_commit(monkeypatch, fast_retry=False)
    waker = Thread(target=lambda: retry_entered.wait(timeout=2.0) and stop4.set(), daemon=True)
    waker.start()
    try:
        with monkeypatch.context() as mp:

            def lock_once(src, dst):
                nonlocal attempts
                if Path(src).name == "compare_results.csv" and Path(dst).suffix == ".bak":
                    attempts += 1
                    retry_entered.set()
                    raise PermissionError("transient lock")
                real_replace(src, dst)

            mp.setattr(atomic_io.os, "replace", lock_once)
            with pytest.raises(InterruptedError):
                batch_dual_compare.run_pose33_batch(args, f, s, sd, out, stop_evt=stop4)
    finally:
        retry_entered.set()
        waker.join(timeout=2.0)
    assert spy[0]["wait_retry"] is not None and attempts == 1
    _assert_same(snap)
    _assert_clean(out)

    with monkeypatch.context() as mp:

        def interrupt_csv(src, dst):
            if Path(src).name == "compare_results.csv" and Path(dst).suffix == ".bak":
                raise KeyboardInterrupt()
            real_replace(src, dst)

        mp.setattr(atomic_io.os, "replace", interrupt_csv)
        with pytest.raises(KeyboardInterrupt):
            batch_dual_compare.run_pose33_batch(args, f, s, sd, out)
    _assert_same(snap)
    _assert_clean(out)
    assert "Saved " not in capsys.readouterr().out


def test_t8_duplicate_names_order_and_paired_skips_raw_export(
    tmp_path, monkeypatch, capsys
) -> None:
    f, s, sd, out = _ws(tmp_path, students=("alice.avi", "alice.mp4", "standard.mp4"))
    mp4_done = Event()

    def delay_avi(vid: Path, _res: DualCompareResult) -> None:
        if vid.name == "alice.avi":
            mp4_done.wait(timeout=2.0)
        elif vid.name == "alice.mp4":
            mp4_done.set()

    _patch_p33(monkeypatch, pct=86, cmp_hook=delay_avi)
    batch_dual_compare.run_pose33_batch(_p33_args(export_raw=True, workers=2), f, s, sd, out)
    assert [Path(r["video"]).name for r in _read_csv(out / "compare_results.csv")[1]] == [
        "alice.avi",
        "alice.mp4",
        "standard.mp4",
    ]
    assert [Path(p["video_path"]).name for p in _read_jsonl(out / "compare_results.jsonl")] == [
        "alice.avi",
        "alice.mp4",
        "standard.mp4",
    ]
    assert _npz_src(out / "skeleton" / "alice_front_raw_full.npz") == "alice.mp4"
    assert _npz_src(out / "skeleton" / "standard_front_raw_full.npz") == "standard.mp4"
    _assert_clean(out)

    snap = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    mp4_done.clear()
    with monkeypatch.context() as mp:
        _spy_commit(mp)
        _lock_replace(mp, "compare_results.csv", "dst_to_bak")
        with pytest.raises(PermissionError):
            batch_dual_compare.run_pose33_batch(
                _p33_args(export_raw=True, workers=2), f, s, sd, out
            )
    _assert_same(snap)
    _assert_clean(out)

    pf, ps, psd, pout = _ws(tmp_path / "paired", students=("s1_front.mp4", "s1_side.mp4"))
    p_old = _seed_p33(pout, skeletons=("keep_raw.npz",))
    _patch_p33(monkeypatch, pct=79, raw_hook=lambda *_a: pytest.fail("--paired 不应导出原始骨架"))
    capsys.readouterr()
    with monkeypatch.context() as mp:
        _spy_commit(mp)
        _lock_replace(mp, "compare_results.csv", "dst_to_bak")
        with pytest.raises(PermissionError):
            batch_dual_compare.run_pose33_batch(
                _p33_args(paired=True, export_raw=True), pf, ps, psd, pout
            )
    _assert_same(p_old)
    _assert_clean(pout)
    assert "--export_raw is not supported in --paired mode" in capsys.readouterr().out


def test_t9_publish_group_and_stager_boundary_contracts(tmp_path: Path) -> None:
    with staged_publish.BatchPublishGroup() as group:
        assert group.stage_csv(tmp_path / "skip.csv", [], fieldnames=None) is None
        assert (
            group.stage_csv(tmp_path / "hdr.csv", [], fieldnames=("a", "b")) == tmp_path / "hdr.csv"
        )
        committed = group.commit()
    assert not (tmp_path / "skip.csv").exists() and committed == [tmp_path / "hdr.csv"]
    assert _read_csv(tmp_path / "hdr.csv") == (["a", "b"], [])

    with pytest.raises(TypeError):
        with staged_publish.BatchPublishGroup() as group:
            group.stage_csv(tmp_path / "bad.csv", [], fieldnames="ab")
    dir_t = tmp_path / "as_dir"
    dir_t.mkdir()
    with pytest.raises(IsADirectoryError):
        with staged_publish.BatchPublishGroup() as group:
            group.stage_jsonl(dir_t, [{"k": 1}])
    dup_t = tmp_path / "dup.jsonl"
    with pytest.raises(ValueError):
        with staged_publish.BatchPublishGroup() as group:
            group.stage_jsonl(dup_t, [{"k": 1}])
            group.stage_jsonl(dup_t, [{"k": 2}])
            group.commit()
    _assert_clean(tmp_path)

    ext_tmp = tmp_path / "ext.tmp"
    ext_tmp.write_bytes(b"staged")
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        with staged_publish.BatchPublishGroup(stop_evt=stop) as group:
            group.add_staged([(ext_tmp, tmp_path / "dst.npz")])
    assert not ext_tmp.exists()

    stager = RawSkeletonStager(tmp_path / "skel")
    src, dst = stager.stage("same.npz", np.zeros((1, 2, 3), np.float32), {"ok": True})
    assert stager.resolve_in_order([(src, dst), (src, dst)]) == [(src, dst)] and src.exists()
    stager.cleanup()
    assert not src.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="需要 Windows CreateFileW 独占共享锁")
def test_t9_windows_create_file_exclusive_lock_e2e(tmp_path, monkeypatch, capsys) -> None:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    invalid_h = ctypes.c_void_p(-1).value

    def cycle(out: Path, fn, snap: dict[Path, bytes]) -> None:
        h = k32.CreateFileW(
            str(out / "compare_results.csv"), 0x80000000, 0x00000001, None, 3, 0x80, None
        )
        assert h not in (None, 0, invalid_h)
        try:
            with pytest.raises(PermissionError):
                fn()
            _assert_same(snap)
            _assert_clean(out)
            assert "Saved " not in capsys.readouterr().out
        finally:
            k32.CloseHandle(h)
        fn()
        _assert_clean(out)

    for export_raw in (False, True):
        f, s, sd, out = _ws(tmp_path / f"p33_{export_raw}")
        snap = _seed_p33(out, opt=export_raw)
        _patch_p33(monkeypatch, pct=91, marker=7.0)
        args = _p33_args(export_raw=export_raw)
        cycle(out, lambda: batch_dual_compare.run_pose33_batch(args, f, s, sd, out), snap)
        assert [int(r["combined_percent"]) for r in _read_csv(out / "compare_results.csv")[1]] == [
            91
        ]
        assert [p["combined_percent"] for p in _read_jsonl(out / "compare_results.jsonl")] == [91]
        if export_raw:
            assert _npz_src(out / "skeleton" / "stu_a_front_raw_full.npz") == "stu_a.mp4"

    bf, bs, bsd, bout = _ws(tmp_path / "bc_win")
    bc_snap = _seed_bc(bout)
    _patch_bc(monkeypatch, score=0.63)
    cycle(bout, lambda: _run_bc(bf, bs, bsd, bout), bc_snap)
    assert float(
        _read_csv(bout / "compare_results.csv")[1][0]["front_debug_score"]
    ) == pytest.approx(0.63)
    assert (
        _read_jsonl(bout / "compare_results.jsonl")[0]["front_debug_match"]["score_authorized"]
        is False
    )
