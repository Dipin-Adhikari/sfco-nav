"""Perception package for SFCo-Nav."""

from sfco_nav.perception.canonicalizer import DEFAULT_INDOOR_OBJECTS, LabelCanonicalizer
from sfco_nav.perception.detector import (
    BaseObjectDetector,
    DetectionOutput,
    GroundingDINODetector,
    MockObjectDetector,
    RawDetection,
    build_detector,
    compute_vision_tokens,
)
from sfco_nav.perception.object_graph import PerceivedObjectGraph
from sfco_nav.perception.projection import (
    agent_to_world_3d,
    extract_robust_bbox_depth,
    project_bbox_to_3d,
    world_to_agent_relative,
)

__all__ = [
    "BaseObjectDetector",
    "DEFAULT_INDOOR_OBJECTS",
    "DetectionOutput",
    "GroundingDINODetector",
    "LabelCanonicalizer",
    "MockObjectDetector",
    "PerceivedObjectGraph",
    "RawDetection",
    "agent_to_world_3d",
    "build_detector",
    "compute_vision_tokens",
    "extract_robust_bbox_depth",
    "project_bbox_to_3d",
    "world_to_agent_relative",
]
