# -*- coding: utf-8 -*-
"""core.foundation.csv_io：UTF-8-SIG 字典 CSV 写出、列契约与跨入口复用测试。"""

from __future__ import annotations

import csv

import pytest

from core.foundation import write_dict_csv


def test_batch_and_analysis_reuse_foundation_write_dict_csv():
    from analysis import (
        bench_annotate_metrics,
        calibration_stats,
        offline_matching_report,
        yolo_report,
    )
    from batch import (
        backend_options,
        batch_dual_compare,
        batch_export_skeleton,
        batch_tech_eval,
        body_core_compare,
    )

    # batch 与 analysis 跨入口统一复用 L0 core.foundation.write_dict_csv，不再保留各自私造版本
    assert not hasattr(backend_options, "write_dict_csv")
    assert not hasattr(yolo_report, "write_dict_csv")
    for mod in (
        batch_dual_compare,
        batch_export_skeleton,
        batch_tech_eval,
        body_core_compare,
        calibration_stats,
        bench_annotate_metrics,
        offline_matching_report,
    ):
        assert mod.write_dict_csv is write_dict_csv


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
