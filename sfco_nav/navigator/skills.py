"""Low-level object-skill primitives for the Fast Reactive Navigator (Section IV-C.2).

Canonical continuous actions match See2Seek / Habitat discrete action indices:
  0 = move_forward
  1 = turn_left
  2 = turn_right
  3 = stop
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence, Set, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

ACT_MOVE_FORWARD = 0
ACT_TURN_LEFT = 1
ACT_TURN_RIGHT = 2
ACT_STOP = 3


@dataclass
class NavDecision:
    """Output of one Fast Reactive Navigator step."""

    action: Any  # int (0..3) in continuous mode, or viewpoint_id / 'STOP' in discrete mode
    subgoal_completed: bool = False
    request_replan: bool = False
    note: str = ""


def measure_sector_depths(
    depth_image: Any,
    min_depth_m: float = 0.10,
    max_depth_m: float = 10.0,
) -> Tuple[float, float, float]:
    """Measure median free depth (m) in (left, center, right) horizontal sectors of the middle band."""
    if depth_image is None:
        return (3.0, 3.0, 3.0)

    if np is not None and isinstance(depth_image, np.ndarray):
        arr = depth_image[..., 0] if depth_image.ndim == 3 else depth_image
        h, w = int(arr.shape[0]), int(arr.shape[1])
        if h == 0 or w == 0:
            return (3.0, 3.0, 3.0)
        r1, r2 = int(0.30 * h), max(int(0.30 * h) + 1, int(0.75 * h))
        c_left = int(w / 3)
        c_right = int(2 * w / 3)
        sectors = [arr[r1:r2, :c_left], arr[r1:r2, c_left:c_right], arr[r1:r2, c_right:]]
        vals = []
        for patch in sectors:
            mask = np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)
            vals.append(float(np.median(patch[mask])) if np.any(mask) else 0.3)
        return (vals[0], vals[1], vals[2])

    # Pure-Python sequence fallback for dependency-free unit tests
    if isinstance(depth_image, Sequence) and len(depth_image) > 0 and isinstance(depth_image[0], Sequence):
        h = len(depth_image)
        w = len(depth_image[0])
        r1, r2 = int(0.30 * h), max(int(0.30 * h) + 1, int(0.75 * h))
        c_left = max(1, w // 3)
        c_right = max(c_left + 1, (2 * w) // 3)
        bounds = [(0, c_left), (c_left, c_right), (c_right, w)]
        out = []
        for c1, c2 in bounds:
            buf = []
            for r in range(r1, r2):
                for c in range(c1, c2):
                    cell = depth_image[r][c]
                    d = float(cell[0]) if isinstance(cell, Sequence) else float(cell)
                    if math.isfinite(d) and min_depth_m <= d <= max_depth_m:
                        buf.append(d)
            if not buf:
                out.append(0.3)
            else:
                buf.sort()
                out.append(buf[len(buf) // 2])
        return (out[0], out[1], out[2])

    return (3.0, 3.0, 3.0)


def steer_toward_bearing(
    bearing_rad: float,
    turn_threshold_rad: float,
    depth_image: Any,
    obstacle_clearance_m: float = 0.45,
    collided_last_step: bool = False,
) -> int:
    """Choose turn_left / turn_right / move_forward toward `bearing_rad` with obstacle avoidance."""
    if bearing_rad < -turn_threshold_rad:
        return ACT_TURN_LEFT
    if bearing_rad > turn_threshold_rad:
        return ACT_TURN_RIGHT

    left_d, center_d, right_d = measure_sector_depths(depth_image)
    if collided_last_step or center_d < obstacle_clearance_m:
        return ACT_TURN_LEFT if left_d >= right_d else ACT_TURN_RIGHT
    return ACT_MOVE_FORWARD


def jaccard_overlap(observed: Set[str], imagined: Set[str]) -> float:
    """Compute normalized set overlap between observed objects and imagined object graph G_t^i."""
    if not imagined:
        return 0.0
    inter = len(observed & imagined)
    union = len(observed | imagined)
    return float(inter) / float(max(union, 1))
