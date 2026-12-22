"""Compatibility facade for panel detection and verification mixins."""

from .detection_ocr import DetectionOcrMixin
from .detection_recovery import DetectionRecoveryMixin
from .detection_stage3 import DetectionStage3Mixin
from .detection_verify import DetectionVerifyMixin


class DetectionMixin(
    DetectionStage3Mixin, DetectionOcrMixin, DetectionRecoveryMixin, DetectionVerifyMixin
):
    """Composed detection behavior used by RadiolarianPipeline."""
