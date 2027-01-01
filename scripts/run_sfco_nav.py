#!/usr/bin/env python3
"""Run SFCo-Nav evaluation (and optional SF-Nav side-by-side comparison) on Habitat, R2R/REVERIE, or synthetic suites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sfco_nav.agent import SFCoNavAgent
from sfco_nav.config import ConfigNode, load_sfco_config
from sfco_nav.envs.base import BaseVLNEnv
from sfco_nav.envs.discrete_vln_env import DiscreteVLNEnv
from sfco_nav.envs.habitat_vln_env import HabitatVLNEnv
from sfco_nav.eval.metrics import BenchmarkSummary, format_comparison_table
from sfco_nav.eval.runner import run_episodes
from sfco_nav.perception.detector import MockObjectDetector, build_detector
from sfco_nav.types import EpisodeResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SFCo-Nav: Slow-Fast Collaborative Zero-Shot Visual Language Navigation"
    )
    parser.add_argument("--config", type=str, default=None, help="Base YAML config path")
    parser.add_argument("--profile", type=str, default=None, help="Optional profile YAML override")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotlist config override, e.g. bridge.confidence_threshold=0.90",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["auto", "habitat", "discrete", "synthetic"],
        default="auto",
        help="Environment backend mode",
    )
    parser.add_argument("--data-root", type=str, default=None, help="Root folder for scenes/datasets")
    parser.add_argument("--scene", action="append", default=[], help="Explicit .glb scene path(s) for Habitat")
    parser.add_argument("--vlnce-episodes", type=str, default=None, help="VLN-CE / R2R-CE .json(.gz) path")
    parser.add_argument("--dataset-json", type=str, default=None, help="Discrete R2R or REVERIE dataset .json")
    parser.add_argument("--connectivity-dir", type=str, default=None, help="MP3D connectivity/*.json folder")
    parser.add_argument(
        "--viewpoint-objects-json",
        type=str,
        default=None,
        help="Optional precomputed viewpoint objects JSON for discrete mode",
    )
    parser.add_argument("--images-dir", type=str, default=None, help="Optional viewpoint RGB folder")
    parser.add_argument("--num-episodes", type=int, default=None, help="Max episodes to evaluate")
    parser.add_argument(
        "--compare-sf-nav",
        action="store_true",
        help="Also run SF-Nav (bridge disabled, per-step Slow LLM) for Table I/II comparison",
    )
    parser.add_argument(
        "--save-video-dir",
        type=str,
        default=None,
        help="Directory to save per-episode H.264 .mp4 HUD videos (e.g. Drive videos folder)",
    )
    parser.add_argument("--video-fps", type=int, default=None, help="Frame rate for saved .mp4 videos (default 4)")
    parser.add_argument("--max-videos", type=int, default=None, help="Max episodes to record as .mp4 per method")
    parser.add_argument(
        "--live-preview-path",
        type=str,
        default=None,
        help="Atomic JPEG path updated every step for live inline Colab camera preview",
    )
    parser.add_argument(
        "--inline-preview",
        action="store_true",
        help="Stream live frames directly via IPython.display when running inside a notebook kernel",
    )
    parser.add_argument("--output-json", type=str, default=None, help="Write full JSON metrics report to path")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-episode progress logs")
    return parser.parse_args()


def build_environment(args: argparse.Namespace, cfg: ConfigNode) -> BaseVLNEnv:
    mode = args.mode
    if mode == "auto":
        if args.dataset_json:
            mode = "discrete"
        else:
            mode = str(cfg.get("env", {}).get("mode", "habitat")).lower()

    stop_dist = float(cfg.get("navigator", {}).get("stop_distance_m", 3.0))
    eval_cfg = cfg.get("eval", {})

    if mode == "synthetic":
        return DiscreteVLNEnv.from_synthetic_suite(
            stop_distance_m=stop_dist,
            max_episode_steps=int(eval_cfg.get("max_episode_steps_discrete", 15)),
        )

    if mode == "discrete":
        if not args.dataset_json or not args.connectivity_dir:
            raise ValueError("Discrete R2R/REVERIE mode requires `--dataset-json` and `--connectivity-dir`.")
        return DiscreteVLNEnv.from_r2r_or_reverie_json(
            dataset_json_path=args.dataset_json,
            connectivity_dir=args.connectivity_dir,
            viewpoint_objects_json=args.viewpoint_objects_json,
            images_dir=args.images_dir,
            max_episodes=args.num_episodes,
            stop_distance_m=stop_dist,
            max_episode_steps=int(eval_cfg.get("max_episode_steps_discrete", 15)),
        )

    if mode == "habitat":
        grounding_det = build_detector(cfg.get("perception", {}))
        eps_per_scene = int(args.num_episodes or 5)
        return HabitatVLNEnv(
            cfg=cfg,
            scene_paths=args.scene or None,
            vlnce_episodes_path=args.vlnce_episodes,
            num_generated_episodes_per_scene=eps_per_scene,
            grounding_detector=grounding_det,
            seed=int(cfg.get("seed", 42)),
        )

    raise ValueError(f"Unknown mode: '{mode}'")


def main() -> None:
    args = parse_args()
    cfg = load_sfco_config(
        config_path=args.config,
        profile_path=args.profile,
        overrides=args.override,
        data_root=args.data_root,
    )

    if args.mode == "synthetic" and cfg.perception.detector == "grounding_dino":
        # Synthetic graph viewpoints supply precomputed object detections if no RGB renders are used
        cfg.perception.detector = "mock"

    def _progress_logger(method_tag: str):
        def _cb(idx: int, res: EpisodeResult) -> None:
            if not args.quiet:
                vid_note = f" | Video={res.video_path}" if res.video_path else ""
                print(
                    f"[{method_tag}] Ep {idx} ({res.episode_id}) | "
                    f"Goal='{res.final_goal_object}' | SR={res.success:.0f} SPL={res.spl:.2f} "
                    f"NE={res.navigation_error:.2f}m | Steps={res.num_steps} "
                    f"Triggers={res.stats.llm_trigger_count} FastSteps={res.stats.fast_steps} | "
                    f"L-Tok={res.stats.l_tok} U-Tok={res.stats.u_tok(res.vision_weight):.0f} "
                    f"T-Time={res.stats.t_time:.2f}s{vid_note}"
                )
        return _cb

    summaries: List[BenchmarkSummary] = []

    with build_environment(args, cfg) as env:
        detector = (
            MockObjectDetector(vision_token_mode=str(cfg.perception.vision_token_mode))
            if cfg.perception.detector in ("mock", "precomputed")
            else build_detector(cfg.perception)
        )
        sfco_agent = SFCoNavAgent(cfg=cfg, detector=detector)
        if not args.quiet:
            print(
                f"Running SFCo-Nav | LLM={sfco_agent.llm_client.provider_name}:{sfco_agent.llm_client.model_name} "
                f"| tau_C={cfg.bridge.confidence_threshold} | Episodes={args.num_episodes or env.num_episodes}"
            )

        tau_str = f"{float(cfg.bridge.confidence_threshold):.2f}".rstrip("0").rstrip(".")
        sfco_name = (
            f"SFCo-Nav-{tau_str} ({sfco_agent.llm_client.model_name})"
            if bool(cfg.bridge.enabled)
            else f"SF-Nav ({sfco_agent.llm_client.model_name})"
        )
        sfco_summary = run_episodes(
            agent=sfco_agent,
            env=env,
            num_episodes=args.num_episodes,
            method_name=sfco_name,
            on_episode_end=_progress_logger("SFCo-Nav"),
            video_dir=args.save_video_dir,
            video_fps=args.video_fps,
            max_videos=args.max_videos,
            live_preview_path=args.live_preview_path,
            inline_ipython_preview=True if args.inline_preview else None,
        )
        summaries.append(sfco_summary)

    if args.compare_sf_nav:
        sf_cfg = cfg.copy_deep()
        sf_cfg.bridge.enabled = False
        with build_environment(args, sf_cfg) as env_sf:
            det_sf = (
                MockObjectDetector(vision_token_mode=str(sf_cfg.perception.vision_token_mode))
                if sf_cfg.perception.detector in ("mock", "precomputed")
                else build_detector(sf_cfg.perception)
            )
            sf_agent = SFCoNavAgent(cfg=sf_cfg, detector=det_sf)
            sf_summary = run_episodes(
                agent=sf_agent,
                env=env_sf,
                num_episodes=args.num_episodes,
                method_name=f"SF-Nav ({sf_agent.llm_client.model_name})",
                on_episode_end=_progress_logger("SF-Nav"),
                video_dir=args.save_video_dir,
                video_fps=args.video_fps,
                max_videos=args.max_videos,
                live_preview_path=args.live_preview_path,
                inline_ipython_preview=True if args.inline_preview else None,
            )
            summaries.insert(0, sf_summary)

    print("\n=== SFCo-Nav Evaluation Summary ===")
    print(format_comparison_table(summaries))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summaries": [s.to_dict() for s in summaries], "episodes": {s.method_name: s.episodes for s in summaries}}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved detailed report to: {out_path}")


if __name__ == "__main__":
    main()
