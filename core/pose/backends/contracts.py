# -*- coding: utf-8 -*-
"""姿态后端路由的共享常量、枚举与决策数据契约（纯标准库 + 布局常量，不加载任何推理后端）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from core.pose.layouts import BODY_CORE_V1, POSE33_V3

BACKEND_MEDIAPIPE = "mediapipe"
BACKEND_YOLO = "yolo"

FEATURE_LAYOUT_POSE33 = POSE33_V3.name
FEATURE_LAYOUT_BODY_CORE = BODY_CORE_V1.name
RAW_LAYOUT_POSE33 = POSE33_V3.name
RAW_LAYOUT_YOLO_COCO17 = "pose33_like_coco17"

CAPABILITY_BODY = "body"
CAPABILITY_BODY_ONLY = "body_only"
CAPABILITY_FINGERS = "fingers"
CAPABILITY_HANDS = "hands"
CAPABILITY_MOUTH_CORNERS = "mouth_corners"
CAPABILITY_HEELS = "heels"
CAPABILITY_FOOT_TIPS = "foot_tips"
CAPABILITY_FULL_TECH_EVAL = "full_tech_eval"
CAPABILITY_FORMAL_SCORE = "formal_score"

DISPLAY_SCOPE_STANDARD = "standard"
DISPLAY_SCOPE_LIMITED = "limited"
DISPLAY_SCOPE_INTERNAL = "internal"

EVAL_COMPLETENESS_FULL = "full"
EVAL_COMPLETENESS_PARTIAL = "partial"
EVAL_COMPLETENESS_BODY_ONLY = "body_only"
EVAL_COMPLETENESS_UNAVAILABLE = "unavailable"

# YOLO 侧 valid_conf_thr 已在 S3（#10）定为 0.6；跨视频 go/no-go 未通过，仍标 unvalidated。
DEFAULT_YOLO_MODEL_NAME = "yolo11n-pose.pt"
DEFAULT_YOLO_VALID_CONF_THR = 0.6
YOLO_CALIBRATION_STATUS = "unvalidated"
YOLO_CONFIDENCE_KIND = "yolo_conf"
YOLO_VALIDITY_POLICY = "confidence_thr"
YOLO_REALTIME_TARGET_POLICY = "select_main_person_largest_box_highest_score"


class TaskType(str, Enum):
    REALTIME_PREVIEW = "realtime_preview"
    OFFLINE_BODY_ANALYSIS = "offline_body_analysis"
    FORMAL_SCORE = "formal_score"
    FULL_TECH_EVAL = "full_tech_eval"
    BATCH_BODY_CORE = "batch_body_core"


class QualityProfile(str, Enum):
    DEFAULT = "default"
    REALTIME = "realtime"
    HIGH_QUALITY = "high_quality"
    EXTREME = "extreme"


class ScoreMode(str, Enum):
    NONE = "none"
    PREVIEW = "preview"
    INTERNAL = "internal"
    FORMAL = "formal"
    FULL_TECH_EVAL = "full_tech_eval"


@dataclass(frozen=True)
class ModelAvailability:
    """Known model/packaging availability for routing decisions."""

    yolo_realtime: bool = False
    yolo_realtime_model: str = ""
    yolo26l: bool = False
    yolo_supported: bool = True
    reason: str = ""


@dataclass(frozen=True)
class BackendRouteRequest:
    task_type: str
    enable_hands: bool = False
    quality_profile: str = QualityProfile.DEFAULT.value
    score_mode: str = ScoreMode.NONE.value
    requires_capabilities: tuple[str, ...] = ()
    model_availability: ModelAvailability = field(default_factory=ModelAvailability)
    multi_person_detected: bool = False
    person_count: int = 0
    requested_backend: str | None = None
    installed_app: bool = False


@dataclass(frozen=True)
class BackendRouteDecision:
    backend: str
    model_profile: str
    raw_layout: str
    feature_layout: str
    capability: str
    capabilities: tuple[str, ...]
    requires_capabilities: tuple[str, ...]
    calibration_status: str
    score_authorized: bool
    display_scope: str
    eval_completeness: str
    skipped_capabilities: tuple[str, ...] = ()
    missing_capabilities: tuple[str, ...] = ()
    fallback_reason: str | None = None
    requested_backend: str | None = None
    reason: str = ""
    multi_person_detected: bool = False
    person_count: int = 0
    review_required: bool = False
    target_policy: str = ""
    error_code: str | None = None
    user_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.error_code is None

    def to_snake_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "backend": self.backend,
            "model_profile": self.model_profile,
            "raw_layout": self.raw_layout,
            "feature_layout": self.feature_layout,
            "capability": self.capability,
            "capabilities": list(self.capabilities),
            "requires_capabilities": list(self.requires_capabilities),
            "calibration_status": self.calibration_status,
            "score_authorized": self.score_authorized,
            "display_scope": self.display_scope,
            "eval_completeness": self.eval_completeness,
            "skipped_capabilities": list(self.skipped_capabilities),
            "missing_capabilities": list(self.missing_capabilities),
            "fallback_reason": self.fallback_reason,
            "requested_backend": self.requested_backend,
            "reason": self.reason,
            "multi_person_detected": self.multi_person_detected,
            "person_count": self.person_count,
            "review_required": self.review_required,
            "target_policy": self.target_policy,
            "error_code": self.error_code,
            "user_message": self.user_message,
        }

    def to_camel_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "backend": self.backend,
            "modelProfile": self.model_profile,
            "rawLayout": self.raw_layout,
            "featureLayout": self.feature_layout,
            "capability": self.capability,
            "capabilities": list(self.capabilities),
            "requiresCapabilities": list(self.requires_capabilities),
            "calibrationStatus": self.calibration_status,
            "scoreAuthorized": self.score_authorized,
            "displayScope": self.display_scope,
            "evalCompleteness": self.eval_completeness,
            "skippedCapabilities": list(self.skipped_capabilities),
            "missingCapabilities": list(self.missing_capabilities),
            "fallbackReason": self.fallback_reason,
            "requestedBackend": self.requested_backend,
            "reason": self.reason,
            "multiPersonDetected": self.multi_person_detected,
            "personCount": self.person_count,
            "reviewRequired": self.review_required,
            "targetPolicy": self.target_policy,
            "errorCode": self.error_code,
            "userMessage": self.user_message,
        }


def model_availability_from_mapping(values: dict[str, Any] | None) -> ModelAvailability:
    values = dict(values or {})
    yolo_supported = bool(values.get("yoloSupported", values.get("yolo_supported", True)))
    return ModelAvailability(
        yolo_realtime=bool(
            values.get(
                "yoloRealtime",
                values.get("yolo_realtime", values.get("yolo26n", values.get("yolo26s", False))),
            )
        ),
        yolo_realtime_model=str(
            values.get("yoloRealtimeModel", values.get("yolo_realtime_model", ""))
        )
        .strip()
        .lower(),
        yolo26l=bool(values.get("yolo26L", values.get("yolo26l", values.get("yolo_l", False)))),
        yolo_supported=yolo_supported,
        reason=str(values.get("reason") or values.get("message") or ""),
    )
