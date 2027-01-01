"""Episode rollout runner for SFCo-Nav evaluation, live preview streaming, and MP4 recording."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Callable, List, Optional, Tuple, Union

from sfco_nav.agent import SFCoNavAgent
from sfco_nav.envs.base import BaseVLNEnv
from sfco_nav.eval.metrics import BenchmarkSummary, summarize_episodes
from sfco_nav.eval.visualizer import (
    EpisodeVideoRecorder,
    LivePreviewStreamer,
    render_navigation_frame,
)
from sfco_nav.types import EpisodeResult


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\-]+", "_", text.strip())
    return s.strip("_") or "run"


def run_episodes(
    agent: SFCoNavAgent,
    env: BaseVLNEnv,
    num_episodes: Optional[int] = None,
    method_name: str = "SFCo-Nav",
    on_episode_end: Optional[Callable[[int, EpisodeResult], None]] = None,
    video_dir: Optional[Union[str, Path]] = None,
    video_fps: Optional[int] = None,
    max_videos: Optional[int] = None,
    live_preview_path: Optional[Union[str, Path]] = None,
    inline_ipython_preview: Optional[bool] = None,
) -> BenchmarkSummary:
    """Evaluate `agent` across `num_episodes` in `env`, optionally streaming live HUD & saving `.mp4` videos."""
    total = int(num_episodes) if num_episodes is not None else env.num_episodes
    total = max(0, min(total, env.num_episodes)) if env.num_episodes > 0 else 0

    eval_cfg = agent.cfg.get("eval", {})
    vis_cfg = agent.cfg.get("visualization", {})
    vision_weight = float(eval_cfg.get("vision_token_weight", 4.0))

    resolved_video_dir = video_dir
    if resolved_video_dir is None and bool(vis_cfg.get("save_video", False)):
        resolved_video_dir = vis_cfg.get("video_dir", "results/videos")

    fps = int(video_fps if video_fps is not None else vis_cfg.get("fps", 4))
    max_rec = max_videos if max_videos is not None else vis_cfg.get("max_videos", None)
    max_rec_int = int(max_rec) if (max_rec is not None and int(max_rec) > 0) else None

    resolved_live_path = live_preview_path or vis_cfg.get("live_preview_path", "") or None
    use_inline_ipy = (
        bool(inline_ipython_preview)
        if inline_ipython_preview is not None
        else bool(vis_cfg.get("inline_ipython", False))
    )

    streamer: Optional[LivePreviewStreamer] = None
    if resolved_live_path is not None or use_inline_ipy:
        streamer = LivePreviewStreamer(
            live_preview_path=resolved_live_path,
            inline_ipython=use_inline_ipy,
        )

    method_slug = _slugify(method_name.split("(")[0])
    results: List[EpisodeResult] = []
    videos_recorded = 0

    for ep_idx in range(total):
        obs, episode = env.reset()
        agent.reset(episode.instruction)

        record_this_ep = resolved_video_dir is not None and (
            max_rec_int is None or videos_recorded < max_rec_int
        )
        recorder: Optional[EpisodeVideoRecorder] = None
        if record_this_ep and resolved_video_dir is not None:
            ep_slug = _slugify(episode.episode_id)
            out_file = Path(resolved_video_dir) / f"{method_slug}_ep{ep_idx + 1:03d}_{ep_slug}.mp4"
            recorder = EpisodeVideoRecorder(output_path=out_file, fps=fps)

        need_frames = (recorder is not None) or (streamer is not None)
        traj_xz: List[Tuple[float, float]] = []
        init_pos = obs.get("agent_position") or episode.start_position
        traj_xz.append((float(init_pos[0]), float(init_pos[2])))

        done = False
        last_info = {}
        last_hud_frame = None

        while not done:
            pre_step_obs = obs
            action = agent.step(pre_step_obs)
            obs, done, last_info = env.step(action)

            cur_pos = obs.get("agent_position")
            if cur_pos is not None:
                traj_xz.append((float(cur_pos[0]), float(cur_pos[2])))

            if need_frames and agent.trace:
                banner = None
                if done:
                    succ_ok = float(last_info.get("success", 0.0)) > 0.0
                    banner = "GOAL REACHED (SUCCESS)" if succ_ok else "EPISODE FINISHED"

                hud_frame = render_navigation_frame(
                    obs=pre_step_obs,
                    episode=episode,
                    step_record=agent.trace[-1],
                    detections=agent.last_detections,
                    persistent_nodes=agent.perceived_graph.persistent_nodes,
                    trajectory_xz=traj_xz,
                    stats=agent.stats,
                    confidence_threshold=agent.bridge.confidence_threshold,
                    distance_to_goal=float(last_info.get("distance_to_goal", 0.0)),
                    final_goal=agent.final_goal,
                    canonicalizer=agent.canonicalizer,
                    method_name=method_name,
                    banner_override=banner,
                )
                last_hud_frame = hud_frame
                if recorder is not None:
                    recorder.add_frame(hud_frame)
                if streamer is not None:
                    streamer.push(hud_frame)

        saved_video_str: Optional[str] = None
        if recorder is not None:
            saved_p = recorder.close(hold_last_frames=fps, last_frame=last_hud_frame)
            if saved_p is not None:
                saved_video_str = str(saved_p)
                videos_recorded += 1

        ep_res = EpisodeResult(
            episode_id=episode.episode_id,
            scene_id=episode.scene_id,
            instruction=episode.instruction,
            final_goal_object=agent.final_goal,
            success=float(last_info.get("success", 0.0)),
            spl=float(last_info.get("spl", 0.0)),
            oracle_success=float(last_info.get("oracle_success", 0.0)),
            navigation_error=float(last_info.get("distance_to_goal", 0.0)),
            trajectory_length=float(last_info.get("trajectory_length", 0.0)),
            num_steps=int(last_info.get("episode_steps", agent.timestep)),
            stop_called=bool(last_info.get("stop_called", False)),
            stats=agent.stats,
            vision_weight=vision_weight,
            video_path=saved_video_str,
            trace=list(agent.trace),
        )
        results.append(ep_res)
        if on_episode_end is not None:
            on_episode_end(ep_idx + 1, ep_res)

    return summarize_episodes(results, method_name=method_name, vision_weight=vision_weight)
