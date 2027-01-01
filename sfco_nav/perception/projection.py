"""RGB-D pinhole back-projection and ego/world coordinate transforms for SFCo-Nav.

Coordinate conventions:
  - Ego camera frame:
      x_right   : +right, -left (meters)
      y_up      : +up, -down (meters)
      z_forward : +forward in front of camera (meters)
      bearing   : atan2(x_right, z_forward) in [-pi, pi]
                  (< 0 => target is to the LEFT; > 0 => target is to the RIGHT)
  - World frame (Habitat / OpenGL convention):
      +X right, +Y up, -Z forward at yaw = 0; +yaw rotates CCW around +Y (turn_left).
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - allows unit tests without numpy installed locally
    np = None  # type: ignore[assignment]


def extract_robust_bbox_depth(
    depth_image: Any,
    bbox_xyxy: Tuple[float, float, float, float],
    min_depth_m: float = 0.15,
    max_depth_m: float = 10.0,
) -> Optional[float]:
    """Compute robust median valid depth (m) inside the central 50% crop of a 2D bounding box."""
    height, width = _get_hw(depth_image)
    if height <= 0 or width <= 0:
        return None

    x1, y1, x2, y2 = bbox_xyxy
    x1_c = max(0.0, min(float(width - 1), float(x1)))
    y1_c = max(0.0, min(float(height - 1), float(y1)))
    x2_c = max(x1_c + 1.0, min(float(width), float(x2)))
    y2_c = max(y1_c + 1.0, min(float(height), float(y2)))

    bw = x2_c - x1_c
    bh = y2_c - y1_c
    # Inner 50% box reduces background depth bleeding around object silhouettes
    ix1 = int(max(0, min(width - 1, round(x1_c + 0.25 * bw))))
    iy1 = int(max(0, min(height - 1, round(y1_c + 0.25 * bh))))
    ix2 = int(max(ix1 + 1, min(width, round(x2_c - 0.25 * bw))))
    iy2 = int(max(iy1 + 1, min(height, round(y2_c - 0.25 * bh))))

    val = _median_valid_depth_region(depth_image, iy1, iy2, ix1, ix2, min_depth_m, max_depth_m)
    if val is not None:
        return val

    # Fallback to full bounding box if central crop had missing/invalid depth
    fx1 = int(max(0, min(width - 1, math.floor(x1_c))))
    fy1 = int(max(0, min(height - 1, math.floor(y1_c))))
    fx2 = int(max(fx1 + 1, min(width, math.ceil(x2_c))))
    fy2 = int(max(fy1 + 1, min(height, math.ceil(y2_c))))
    return _median_valid_depth_region(depth_image, fy1, fy2, fx1, fx2, min_depth_m, max_depth_m)


def _get_hw(depth_image: Any) -> Tuple[int, int]:
    if np is not None and isinstance(depth_image, np.ndarray):
        return int(depth_image.shape[0]), int(depth_image.shape[1])
    if isinstance(depth_image, Sequence) and len(depth_image) > 0:
        first_row = depth_image[0]
        if isinstance(first_row, Sequence):
            return len(depth_image), len(first_row)
    return 0, 0


def _median_valid_depth_region(
    depth_image: Any,
    r1: int,
    r2: int,
    c1: int,
    c2: int,
    min_d: float,
    max_d: float,
) -> Optional[float]:
    if np is not None and isinstance(depth_image, np.ndarray):
        patch = depth_image[r1:r2, c1:c2]
        if patch.ndim == 3:
            patch = patch[..., 0]
        mask = np.isfinite(patch) & (patch >= min_d) & (patch <= max_d)
        if not np.any(mask):
            return None
        return float(np.median(patch[mask]))

    valid: List[float] = []
    for r in range(r1, r2):
        row = depth_image[r]
        for c in range(c1, c2):
            cell = row[c]
            d = float(cell[0]) if isinstance(cell, Sequence) else float(cell)
            if math.isfinite(d) and min_d <= d <= max_d:
                valid.append(d)
    if not valid:
        return None
    valid.sort()
    mid = len(valid) // 2
    if len(valid) % 2 == 1:
        return valid[mid]
    return 0.5 * (valid[mid - 1] + valid[mid])


def project_bbox_to_3d(
    bbox_xyxy: Tuple[float, float, float, float],
    depth_m: float,
    image_width: int,
    image_height: int,
    hfov_deg: float = 90.0,
) -> Tuple[Tuple[float, float, float], float, float, float]:
    """Back-project a 2D bounding box center and depth (m) into 3D ego coordinates.

    Returns:
        (rel_pos_3d, euclidean_distance_m, bearing_rad, elevation_rad)
        where rel_pos_3d = (x_right, y_up, z_forward).
    """
    x1, y1, x2, y2 = bbox_xyxy
    u = 0.5 * (float(x1) + float(x2))
    v = 0.5 * (float(y1) + float(y2))

    cx = 0.5 * float(image_width)
    cy = 0.5 * float(image_height)
    half_hfov_rad = 0.5 * math.radians(float(hfov_deg))
    fx = cx / max(math.tan(half_hfov_rad), 1e-6)
    fy = fx

    z_forward = float(depth_m)
    x_right = ((u - cx) / fx) * z_forward
    y_up = ((cy - v) / fy) * z_forward

    horiz_dist = math.hypot(x_right, z_forward)
    euclid_dist = math.sqrt(x_right * x_right + y_up * y_up + z_forward * z_forward)
    bearing_rad = math.atan2(x_right, max(z_forward, 1e-6))
    elevation_rad = math.atan2(y_up, max(horiz_dist, 1e-6))

    return (x_right, y_up, z_forward), euclid_dist, bearing_rad, elevation_rad


def agent_to_world_3d(
    rel_pos_3d: Tuple[float, float, float],
    agent_position: Tuple[float, float, float],
    agent_heading_rad: float,
) -> Tuple[float, float, float]:
    """Transform ego (x_right, y_up, z_forward) to Habitat world (X, Y, Z)."""
    x_r, y_u, z_f = rel_pos_3d
    ax, ay, az = agent_position
    sin_y = math.sin(agent_heading_rad)
    cos_y = math.cos(agent_heading_rad)

    # forward = (-sin(yaw), 0, -cos(yaw)), right = (cos(yaw), 0, -sin(yaw))
    wx = ax + x_r * cos_y - z_f * sin_y
    wy = ay + y_u
    wz = az - x_r * sin_y - z_f * cos_y
    return (wx, wy, wz)


def world_to_agent_relative(
    world_pos_3d: Tuple[float, float, float],
    agent_position: Tuple[float, float, float],
    agent_heading_rad: float,
) -> Tuple[Tuple[float, float, float], float, float, float]:
    """Transform Habitat world (X, Y, Z) into current ego frame and (dist, bearing, elevation)."""
    dx = world_pos_3d[0] - agent_position[0]
    dy = world_pos_3d[1] - agent_position[1]
    dz = world_pos_3d[2] - agent_position[2]

    sin_y = math.sin(agent_heading_rad)
    cos_y = math.cos(agent_heading_rad)

    x_right = dx * cos_y - dz * sin_y
    z_forward = -dx * sin_y - dz * cos_y
    y_up = dy

    horiz_dist = math.hypot(x_right, z_forward)
    euclid_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    bearing_rad = math.atan2(x_right, z_forward)
    elevation_rad = math.atan2(y_up, max(horiz_dist, 1e-6))
    return (x_right, y_up, z_forward), euclid_dist, bearing_rad, elevation_rad
