#!/usr/bin/env python3
"""Reproduce SFCo-Nav ablation studies (Table III confidence sweep & Table IV Chain/Object-Skill matrix)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List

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
from sfco_nav.llm.client import build_llm_client
from sfco_nav.perception.detector import build_detector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFCo-Nav Table III & Table IV Ablation Runner")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument(
        "--mode",
        type=str,
        choices=["synthetic", "discrete", "habitat"],
        default="synthetic",
    )
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--dataset-json", type=str, default=None)
    parser.add_argument("--connectivity-dir", type=str, default=None)
    parser.add_argument("--viewpoint-objects-json", type=str, default=None)
    parser.add_argument("--vlnce-episodes", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument(
        "--study",
        type=str,
        choices=["all", "threshold", "modules"],
        default="all",
        help="Run Table III ('threshold'), Table IV ('modules'), or both ('all')",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[1.0, 0.95, 0.85, 0.6, 0.4],
        help="Confidence thresholds tau_C for Table III sweep",
    )
    parser.add_argument("--output-json", type=str, default=None)
    return parser.parse_args()


def make_env(args: argparse.Namespace, cfg: ConfigNode, shared_detector) -> BaseVLNEnv:
    stop_dist = float(cfg.navigator.stop_distance_m)
    if args.mode == "synthetic":
        return DiscreteVLNEnv.from_synthetic_suite(
            stop_distance_m=stop_dist,
            max_episode_steps=int(cfg.eval.max_episode_steps_discrete),
        )
    if args.mode == "discrete":
        if not args.dataset_json or not args.connectivity_dir:
            raise ValueError("Discrete mode requires --dataset-json and --connectivity-dir.")
        return DiscreteVLNEnv.from_r2r_or_reverie_json(
            dataset_json_path=args.dataset_json,
            connectivity_dir=args.connectivity_dir,
            viewpoint_objects_json=args.viewpoint_objects_json,
            max_episodes=args.num_episodes,
            stop_distance_m=stop_dist,
            max_episode_steps=int(cfg.eval.max_episode_steps_discrete),
        )
    return HabitatVLNEnv(
        cfg=cfg,
        vlnce_episodes_path=args.vlnce_episodes,
        num_generated_episodes_per_scene=2,
        max_total_episodes=int(args.num_episodes or 5),
        grounding_detector=shared_detector,
        seed=int(cfg.seed),
    )


def main() -> None:
    args = parse_args()
    base_cfg = load_sfco_config(
        config_path=args.config,
        overrides=args.override,
        data_root=args.data_root,
    )
    if args.mode == "synthetic" and base_cfg.perception.detector == "grounding_dino":
        base_cfg.perception.detector = "mock"

    shared_detector = build_detector(base_cfg.perception)
    shared_llm = build_llm_client(base_cfg.llm)
    report = {}

    with make_env(args, base_cfg, shared_detector) as env:
        # Table III: Confidence threshold sweep (1.0, 0.95, 0.85, 0.6, 0.4)
        if args.study in ("all", "threshold"):
            thresh_summaries: List[BenchmarkSummary] = []
            for tau in args.thresholds:
                env.rewind()
                cfg_t = base_cfg.copy_deep()
                cfg_t.bridge.enabled = True
                cfg_t.bridge.confidence_threshold = float(tau)
                agent = SFCoNavAgent(cfg=cfg_t, llm_client=shared_llm, detector=shared_detector)
                summary = run_episodes(
                    agent=agent,
                    env=env,
                    num_episodes=args.num_episodes,
                    method_name=f"SFCo-Nav-{tau}",
                )
                thresh_summaries.append(summary)
            print("\n=== Table III: Confidence Threshold Ablation ===")
            print(format_comparison_table(thresh_summaries))
            report["table_iii_thresholds"] = [s.to_dict() for s in thresh_summaries]

        # Table IV: 2x2 Ablation of Chain Decision x Object-Skill Pair
        if args.study in ("all", "modules"):
            mod_summaries: List[BenchmarkSummary] = []
            combos = [
                (False, False, "Chain=x | ObjSkill=x"),
                (True, False, "Chain=v | ObjSkill=x"),
                (False, True, "Chain=x | ObjSkill=v"),
                (True, True, "Chain=v | ObjSkill=v (Full SFCo-Nav)"),
            ]
            for use_chain, use_skill, label in combos:
                env.rewind()
                cfg_m = base_cfg.copy_deep()
                cfg_m.planner.enable_chain_decision = use_chain
                cfg_m.planner.enable_object_skill = use_skill
                agent = SFCoNavAgent(cfg=cfg_m, llm_client=shared_llm, detector=shared_detector)
                summary = run_episodes(
                    agent=agent,
                    env=env,
                    num_episodes=args.num_episodes,
                    method_name=label,
                )
                mod_summaries.append(summary)
            print("\n=== Table IV: Chain Decision & Object-Skill Pair Ablation ===")
            print(format_comparison_table(mod_summaries))
            report["table_iv_modules"] = [s.to_dict() for s in mod_summaries]

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved ablation results to: {out_p}")


if __name__ == "__main__":
    main()
