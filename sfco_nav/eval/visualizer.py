"""Visual HUD renderer, H.264 MP4 episode recorder, and live Google Colab preview streamer.

Renders a side-by-side diagnostic HUD frame at every navigation timestep:
  - Left panel      : Ego RGB camera view overlaid with Grounding-DINO 2D bounding boxes
                      (gold = final goal, green = active subgoal target, cyan = context objects).
  - Top-right panel : Colorized ego Depth sensor map (meters) or viewpoint connectivity view.
  - Bottom-right    : Live top-down 2D trajectory minimap (start, walked path, heading arrow,
                      discovered 3D object landmarks, and goal + d_stop radius ring).
  - Header & Footer : Mode badge ([FAST REACTIVE NAV] vs [SLOW LLM TRIGGERED]), confidence gauge
                      bar C_t vs tau_C, instruction, active (object, skill), and token/step counters.

Supports:
  1. Browser-compatible H.264 (`yuv420p`, `+faststart`) `.mp4` video recording via `ffmpeg`
     (system `/usr/bin/ffmpeg` or `imageio_ffmpeg`), with automatic `.gif` fallback if `ffmpeg`
     is unavailable on an offline host.
  2. Live step-by-step Google Colab inline preview, both in-kernel (`IPython.display` handle)
     and across `micromamba` subprocesses via atomic JPEG frame streaming (`--live-preview-path`).
"""

from __future__ import annotations

import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw, ImageFont

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

from sfco_nav.envs.base import VLNEpisode
from sfco_nav.perception.canonicalizer import LabelCanonicalizer
from sfco_nav.perception.detector import RawDetection
from sfco_nav.types import ObjectNode, StepRecord, TokenTimingStats

ACTION_LABELS = {
    0: "MOVE_FORWARD",
    1: "TURN_LEFT",
    2: "TURN_RIGHT",
    3: "STOP",
}


def resolve_ffmpeg_binary() -> Optional[str]:
    """Locate an `ffmpeg` executable from PATH or `imageio_ffmpeg`."""
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return str(exe)
    except Exception:
        pass
    return None


def _rgb_to_pil(rgb: Any, size: Tuple[int, int]) -> Image.Image:
    target_w, target_h = size
    if isinstance(rgb, Image.Image):
        return rgb.convert("RGB").resize((target_w, target_h), Image.Resampling.BILINEAR)
    if np is not None and isinstance(rgb, np.ndarray) and rgb.ndim >= 2:
        arr = rgb[..., :3] if rgb.ndim == 3 else np.stack([rgb] * 3, axis=-1)
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr_u8, mode="RGB").resize((target_w, target_h), Image.Resampling.BILINEAR)

    # Synthetic/discrete mode placeholder canvas when raw RGB frame is None
    canvas = Image.new("RGB", (target_w, target_h), (26, 32, 44))
    draw = ImageDraw.Draw(canvas)
    # Draw subtle perspective room wireframe so discrete/synthetic runs look crisp too
    pad_x, pad_y = int(0.22 * target_w), int(0.22 * target_h)
    inner = (pad_x, pad_y, target_w - pad_x, target_h - pad_y)
    draw.rectangle(inner, outline=(65, 80, 108), width=2)
    draw.line((0, 0, pad_x, pad_y), fill=(65, 80, 108), width=2)
    draw.line((target_w, 0, target_w - pad_x, pad_y), fill=(65, 80, 108), width=2)
    draw.line((0, target_h, pad_x, target_h - pad_y), fill=(65, 80, 108), width=2)
    draw.line((target_w, target_h, target_w - pad_x, target_h - pad_y), fill=(65, 80, 108), width=2)
    return canvas


def _depth_to_pil(depth: Any, size: Tuple[int, int], max_depth_m: float = 8.0) -> Image.Image:
    target_w, target_h = size
    if np is not None and isinstance(depth, np.ndarray) and depth.ndim >= 2:
        d = depth[..., 0] if depth.ndim == 3 else depth
        norm = np.clip(np.nan_to_num(d, nan=max_depth_m) / max(max_depth_m, 0.5), 0.0, 1.0)
        # Warm-near (orange/yellow) -> cool-far (deep blue/purple) colormap without matplotlib
        inv = 1.0 - norm
        r = np.clip(255.0 * np.power(inv, 0.75), 0, 255).astype(np.uint8)
        g = np.clip(255.0 * np.sin(norm * math.pi) * 0.85, 0, 255).astype(np.uint8)
        b = np.clip(255.0 * (0.25 + 0.75 * norm), 0, 255).astype(np.uint8)
        rgb_d = np.stack([r, g, b], axis=-1)
        img = Image.fromarray(rgb_d, mode="RGB").resize((target_w, target_h), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(img)
        draw.rectangle((4, 4, 108, 22), fill=(15, 20, 28))
        draw.text((8, 7), "EGO DEPTH (m)", fill=(220, 230, 245))
        return img

    # Pure-Python nested sequence depth fallback or discrete graph mode card
    if isinstance(depth, Sequence) and len(depth) > 0 and isinstance(depth[0], Sequence):
        h = len(depth)
        w = len(depth[0])
        img = Image.new("RGB", (w, h))
        px = img.load()
        assert px is not None
        for r_idx in range(h):
            row = depth[r_idx]
            for c_idx in range(w):
                cell = row[c_idx]
                val = float(cell[0]) if isinstance(cell, Sequence) else float(cell)
                t = max(0.0, min(1.0, val / max(max_depth_m, 0.5)))
                inv = 1.0 - t
                px[c_idx, r_idx] = (
                    int(255 * (inv ** 0.75)),
                    int(215 * math.sin(t * math.pi)),
                    int(255 * (0.25 + 0.75 * t)),
                )
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(img)
        draw.rectangle((4, 4, 108, 22), fill=(15, 20, 28))
        draw.text((8, 7), "EGO DEPTH (m)", fill=(220, 230, 245))
        return img

    card = Image.new("RGB", (target_w, target_h), (22, 28, 38))
    draw = ImageDraw.Draw(card)
    draw.rectangle((0, 0, target_w - 1, target_h - 1), outline=(55, 68, 92), width=1)
    draw.text((10, 10), "DISCRETE VIEWPOINT GRAPH MODE", fill=(180, 198, 225))
    draw.text((10, 32), "(No dense depth sensor stream)", fill=(125, 142, 168))
    return card


def _draw_topdown_minimap(
    size: Tuple[int, int],
    trajectory_xz: Sequence[Tuple[float, float]],
    agent_heading_rad: Optional[float],
    start_pos: Tuple[float, float, float],
    goal_pos: Tuple[float, float, float],
    stop_distance_m: float,
    persistent_nodes: Dict[str, ObjectNode],
    active_target: str,
    final_goal: str,
    canonicalizer: LabelCanonicalizer,
) -> Image.Image:
    w, h = size
    panel = Image.new("RGB", (w, h), (18, 24, 34))
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, w - 1, h - 1), outline=(55, 68, 92), width=1)

    pts_x: List[float] = [start_pos[0], goal_pos[0]] + [p[0] for p in trajectory_xz]
    pts_z: List[float] = [start_pos[2], goal_pos[2]] + [p[1] for p in trajectory_xz]
    for node in persistent_nodes.values():
        if node.world_pos_3d is not None:
            pts_x.append(node.world_pos_3d[0])
            pts_z.append(node.world_pos_3d[2])

    min_x, max_x = min(pts_x) - stop_distance_m, max(pts_x) + stop_distance_m
    min_z, max_z = min(pts_z) - stop_distance_m, max(pts_z) + stop_distance_m
    span = max(max_x - min_x, max_z - min_z, 4.0)
    cx_world = 0.5 * (min_x + max_x)
    cz_world = 0.5 * (min_z + max_z)

    margin = 22.0
    usable = max(20.0, float(min(w, h)) - 2.0 * margin)
    scale = usable / span

    def to_px(wx: float, wz: float) -> Tuple[int, int]:
        px = int(round(0.5 * w + (wx - cx_world) * scale))
        py = int(round(0.5 * h + (wz - cz_world) * scale))
        return (px, py)

    # 1. Goal stopping radius ring (d_stop) & goal marker
    gx, gy = to_px(goal_pos[0], goal_pos[2])
    r_px = max(4, int(round(stop_distance_m * scale)))
    draw.ellipse((gx - r_px, gy - r_px, gx + r_px, gy + r_px), outline=(218, 175, 55), width=1)
    draw.ellipse((gx - 5, gy - 5, gx + 5, gy + 5), fill=(250, 204, 21), outline=(255, 255, 255))

    # 2. Start marker
    sx, sy = to_px(start_pos[0], start_pos[2])
    draw.ellipse((sx - 4, sy - 4, sx + 4, sy + 4), fill=(59, 130, 246))

    # 3. Discovered 3D object nodes
    for node in persistent_nodes.values():
        if node.world_pos_3d is None:
            continue
        ox, oy = to_px(node.world_pos_3d[0], node.world_pos_3d[2])
        if canonicalizer.matches(node.canonical_label, final_goal):
            col = (250, 204, 21)
        elif canonicalizer.matches(node.canonical_label, active_target):
            col = (52, 211, 153)
        else:
            col = (100, 180, 220)
        draw.rectangle((ox - 2, oy - 2, ox + 2, oy + 2), fill=col)

    # 4. Walked trajectory polyline
    if len(trajectory_xz) >= 2:
        poly = [to_px(px_w, pz_w) for px_w, pz_w in trajectory_xz]
        draw.line(poly, fill=(56, 189, 248), width=2)

    # 5. Current agent pose + heading arrow
    if trajectory_xz:
        ax, ay = to_px(trajectory_xz[-1][0], trajectory_xz[-1][1])
        draw.ellipse((ax - 5, ay - 5, ax + 5, ay + 5), fill=(16, 185, 129), outline=(255, 255, 255))
        if agent_heading_rad is not None:
            # Habitat world forward = (-sin(yaw), -cos(yaw))
            hx = ax + int(round(13.0 * (-math.sin(agent_heading_rad))))
            hy = ay + int(round(13.0 * (-math.cos(agent_heading_rad))))
            draw.line((ax, ay, hx, hy), fill=(255, 255, 255), width=2)

    draw.rectangle((4, 4, 156, 22), fill=(12, 16, 24))
    draw.text((8, 7), "TOP-DOWN MAP (Blue->Gold)", fill=(220, 230, 245))
    return panel


def render_navigation_frame(
    obs: Dict[str, Any],
    episode: VLNEpisode,
    step_record: StepRecord,
    detections: Sequence[RawDetection],
    persistent_nodes: Dict[str, ObjectNode],
    trajectory_xz: Sequence[Tuple[float, float]],
    stats: TokenTimingStats,
    confidence_threshold: float,
    distance_to_goal: Optional[float],
    final_goal: str,
    canonicalizer: LabelCanonicalizer,
    method_name: str = "SFCo-Nav",
    banner_override: Optional[str] = None,
    canvas_size: Tuple[int, int] = (864, 520),
) -> Image.Image:
    """Compose a full 864x520 (even-dimension H.264-ready) SFCo-Nav diagnostic frame."""
    total_w, total_h = canvas_size
    # Enforce even dimensions required by H.264 yuv420p
    total_w = (total_w // 2) * 2
    total_h = (total_h // 2) * 2

    header_h = 54
    footer_h = 106
    body_h = total_h - header_h - footer_h
    left_w = int(round(total_w * 0.60))
    right_w = total_w - left_w
    right_top_h = body_h // 2
    right_bot_h = body_h - right_top_h

    frame = Image.new("RGB", (total_w, total_h), (13, 17, 23))
    draw = ImageDraw.Draw(frame)
    font = ImageFont.load_default()

    # ------------------------------------------------------------------
    # 1. Left panel: Ego RGB + Grounding-DINO 2D bounding boxes
    # ------------------------------------------------------------------
    raw_rgb = obs.get("rgb")
    src_h, src_w = body_h, left_w
    if np is not None and isinstance(raw_rgb, np.ndarray) and raw_rgb.ndim >= 2:
        src_h, src_w = int(raw_rgb.shape[0]), int(raw_rgb.shape[1])
    elif isinstance(raw_rgb, Image.Image):
        src_w, src_h = raw_rgb.size

    rgb_panel = _rgb_to_pil(raw_rgb, (left_w, body_h))
    rgb_draw = ImageDraw.Draw(rgb_panel)
    sx = float(left_w) / float(max(src_w, 1))
    sy = float(body_h) / float(max(src_h, 1))

    if raw_rgb is None:
        vp_str = str(obs.get("viewpoint_id", "synthetic_view"))
        rgb_draw.text((16, 16), f"Viewpoint: {vp_str}", fill=(210, 225, 245), font=font)
        obs_str = ", ".join(step_record.observed_objects) or "(none)"
        rgb_draw.text((16, 38), f"Visible Objects: {obs_str}", fill=(130, 220, 190), font=font)

    for det in detections:
        if raw_rgb is None:
            break
        x1, y1, x2, y2 = det.bbox_xyxy
        bx1 = max(2, min(left_w - 4, int(round(x1 * sx))))
        by1 = max(2, min(body_h - 4, int(round(y1 * sy))))
        bx2 = max(bx1 + 4, min(left_w - 2, int(round(x2 * sx))))
        by2 = max(by1 + 4, min(body_h - 2, int(round(y2 * sy))))

        if canonicalizer.matches(det.label, final_goal):
            box_col = (250, 204, 21)  # Gold: global final goal
        elif canonicalizer.matches(det.label, step_record.active_target):
            box_col = (34, 197, 94)   # Emerald: active subgoal target
        else:
            box_col = (56, 189, 248)  # Cyan: scene context object

        rgb_draw.rectangle((bx1, by1, bx2, by2), outline=box_col, width=2)
        tag = f"{det.label} {det.score:.2f}"
        tag_w = max(44, 6 * len(tag) + 8)
        ty = max(2, by1 - 15)
        rgb_draw.rectangle((bx1, ty, min(left_w - 2, bx1 + tag_w), ty + 14), fill=box_col)
        rgb_draw.text((bx1 + 4, ty + 2), tag, fill=(10, 14, 20), font=font)

    rgb_draw.rectangle((6, 6, 142, 24), fill=(12, 16, 24))
    rgb_draw.text((10, 9), "EGO RGB + DETECTIONS", fill=(230, 238, 250), font=font)
    frame.paste(rgb_panel, (0, header_h))

    # ------------------------------------------------------------------
    # 2. Right panels: Depth map (top) + Top-down trajectory map (bottom)
    # ------------------------------------------------------------------
    depth_panel = _depth_to_pil(obs.get("depth"), (right_w, right_top_h))
    frame.paste(depth_panel, (left_w, header_h))

    minimap_panel = _draw_topdown_minimap(
        size=(right_w, right_bot_h),
        trajectory_xz=trajectory_xz,
        agent_heading_rad=obs.get("agent_heading_rad"),
        start_pos=episode.start_position,
        goal_pos=episode.goal_position,
        stop_distance_m=3.0,
        persistent_nodes=persistent_nodes,
        active_target=step_record.active_target,
        final_goal=final_goal,
        canonicalizer=canonicalizer,
    )
    frame.paste(minimap_panel, (left_w, header_h + right_top_h))

    # ------------------------------------------------------------------
    # 3. Header: Method, Episode, Slow/Fast Trigger Badge & Confidence Bar
    # ------------------------------------------------------------------
    draw.rectangle((0, 0, total_w, header_h - 1), fill=(20, 26, 36))
    draw.text(
        (12, 8),
        f"{method_name}  |  Ep: {episode.episode_id}  |  Step: {step_record.timestep}",
        fill=(240, 246, 255),
        font=font,
    )
    dist_txt = f"{distance_to_goal:.2f}m" if distance_to_goal is not None and math.isfinite(distance_to_goal) else "N/A"
    act_txt = ACTION_LABELS.get(step_record.action, str(step_record.action))
    draw.text(
        (12, 29),
        f"Action: {act_txt}  |  Dist to Goal: {dist_txt}  |  Triggers: {stats.llm_trigger_count}  |  L-Tok: {stats.l_tok}",
        fill=(170, 190, 215),
        font=font,
    )

    # Slow vs Fast status badge
    if banner_override:
        badge_bg = (37, 99, 235)
        badge_txt = banner_override
    elif step_record.triggered_slow:
        badge_bg = (220, 88, 32)
        badge_txt = "SLOW LLM TRIGGERED"
    else:
        badge_bg = (22, 163, 74)
        badge_txt = "FAST REACTIVE NAV"

    bx1 = total_w - 410
    draw.rectangle((bx1, 8, bx1 + 172, 44), fill=badge_bg)
    draw.text((bx1 + 12, 20), badge_txt, fill=(255, 255, 255), font=font)

    # Confidence C_t progress gauge + tau_C threshold marker
    gx1, gy1, gw, gh = total_w - 224, 24, 210, 16
    draw.text(
        (gx1, 7),
        f"Bridge C_t={step_record.confidence:.2f} (tau={confidence_threshold:.2f})",
        fill=(220, 230, 245),
        font=font,
    )
    draw.rectangle((gx1, gy1, gx1 + gw, gy1 + gh), fill=(42, 50, 66), outline=(90, 105, 130))
    fill_w = int(round(max(0.0, min(1.0, step_record.confidence)) * gw))
    bar_col = (34, 197, 94) if step_record.confidence > confidence_threshold else (245, 158, 11)
    if fill_w > 0:
        draw.rectangle((gx1 + 1, gy1 + 1, gx1 + fill_w, gy1 + gh - 1), fill=bar_col)
    tau_x = gx1 + int(round(max(0.0, min(1.0, confidence_threshold)) * gw))
    draw.line((tau_x, gy1 - 3, tau_x, gy1 + gh + 3), fill=(255, 80, 80), width=2)

    # ------------------------------------------------------------------
    # 4. Footer: Instruction, Subgoal/Skill, and Imagined vs Observed Graphs
    # ------------------------------------------------------------------
    fy = total_h - footer_h
    draw.rectangle((0, fy, total_w, total_h), fill=(18, 23, 32))
    draw.line((0, fy, total_w, fy), fill=(55, 68, 92), width=1)

    wrapped_instr = textwrap.shorten(episode.instruction, width=130, placeholder="...")
    draw.text((12, fy + 8), f"Instruction: \"{wrapped_instr}\"", fill=(248, 250, 252), font=font)
    draw.text(
        (12, fy + 30),
        f"Active Subgoal: {step_record.active_target}  [skill: {step_record.active_skill}]   |   "
        f"Global Stop Target (o_goal): {final_goal}",
        fill=(110, 231, 183),
        font=font,
    )
    imag_str = textwrap.shorten(", ".join(step_record.imagined_objects) or "(none)", width=115, placeholder="...")
    obs_str = textwrap.shorten(", ".join(step_record.observed_objects) or "(none)", width=115, placeholder="...")
    draw.text((12, fy + 54), f"Imagined Graph G_t^i : [{imag_str}]", fill=(196, 181, 253), font=font)
    draw.text((12, fy + 76), f"Observed Graph G_t^p : [{obs_str}]", fill=(147, 197, 253), font=font)

    return frame


class EpisodeVideoRecorder:
    """Streams rendered PIL frames into a browser-compatible H.264 `.mp4` video (with `.gif` fallback)."""

    def __init__(
        self,
        output_path: Union[str, Path],
        fps: int = 4,
    ) -> None:
        self.requested_path = Path(output_path)
        self.requested_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = max(1, int(fps))
        self._ffmpeg_bin = resolve_ffmpeg_binary()
        self._proc: Optional[subprocess.Popen] = None
        self._frame_size: Optional[Tuple[int, int]] = None
        self._gif_frames: List[Image.Image] = []
        self.final_path: Optional[Path] = None
        self.frame_count: int = 0

    def add_frame(self, frame: Image.Image) -> None:
        rgb_frame = frame.convert("RGB")
        w, h = rgb_frame.size
        # Ensure even dimensions for yuv420p H.264 compatibility
        even_w, even_h = (w // 2) * 2, (h // 2) * 2
        if (even_w, even_h) != (w, h):
            rgb_frame = rgb_frame.resize((even_w, even_h), Image.Resampling.BILINEAR)

        if self._frame_size is None:
            self._frame_size = rgb_frame.size
            if self._ffmpeg_bin is not None:
                self._start_ffmpeg(self._frame_size)
        elif rgb_frame.size != self._frame_size:
            rgb_frame = rgb_frame.resize(self._frame_size, Image.Resampling.BILINEAR)

        self.frame_count += 1
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(rgb_frame.tobytes())
                return
            except BrokenPipeError:
                self._proc = None

        # Fallback buffer if ffmpeg was unavailable
        self._gif_frames.append(rgb_frame.copy())

    def _start_ffmpeg(self, size: Tuple[int, int]) -> None:
        assert self._ffmpeg_bin is not None
        w, h = size
        mp4_path = self.requested_path.with_suffix(".mp4")
        cmd = [
            self._ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self.final_path = mp4_path
        except Exception:
            self._proc = None
            self.final_path = None

    def close(self, hold_last_frames: int = 0, last_frame: Optional[Image.Image] = None) -> Optional[Path]:
        if last_frame is not None and hold_last_frames > 0:
            for _ in range(int(hold_last_frames)):
                self.add_frame(last_frame)

        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=30)
            except Exception:
                self._proc.kill()
            finally:
                rc = self._proc.returncode
                self._proc = None
            if rc == 0 and self.final_path is not None and self.final_path.is_file():
                return self.final_path

        if self._gif_frames:
            gif_path = self.requested_path.with_suffix(".gif")
            duration_ms = max(50, int(round(1000.0 / float(self.fps))))
            self._gif_frames[0].save(
                gif_path,
                save_all=True,
                append_images=self._gif_frames[1:],
                duration=duration_ms,
                loop=0,
            )
            self.final_path = gif_path
            self._gif_frames.clear()
            return gif_path

        return None


class LivePreviewStreamer:
    """Streams live HUD frames to an atomic JPEG path (for Colab subprocess monitor) and/or IPython display."""

    def __init__(
        self,
        live_preview_path: Optional[Union[str, Path]] = None,
        inline_ipython: bool = False,
        jpeg_quality: int = 85,
    ) -> None:
        self.live_preview_path = Path(live_preview_path) if live_preview_path else None
        if self.live_preview_path is not None:
            self.live_preview_path.parent.mkdir(parents=True, exist_ok=True)
        self.inline_ipython = bool(inline_ipython)
        self.jpeg_quality = int(jpeg_quality)
        self._display_handle: Any = None
        self._ip_image_cls: Any = None

    def push(self, frame: Image.Image) -> None:
        rgb = frame.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=self.jpeg_quality)
        jpg_bytes = buf.getvalue()

        if self.live_preview_path is not None:
            tmp_path = self.live_preview_path.with_name(self.live_preview_path.name + ".tmp")
            tmp_path.write_bytes(jpg_bytes)
            os.replace(tmp_path, self.live_preview_path)

        if self.inline_ipython:
            try:
                from IPython.display import Image as IPImage, display  # type: ignore[import-not-found]

                self._ip_image_cls = IPImage
                widget = IPImage(data=jpg_bytes, format="jpeg")
                if self._display_handle is None:
                    self._display_handle = display(widget, display_id=True)
                else:
                    self._display_handle.update(widget)
            except Exception:
                self.inline_ipython = False
