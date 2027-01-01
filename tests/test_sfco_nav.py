"""Comprehensive unit and end-to-end integration tests for SFCo-Nav (arXiv:2603.01477v1)."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sfco_nav.agent import SFCoNavAgent
from sfco_nav.bridge.graph_alignment import (
    AttributedGraphAligner,
    compute_pq_matrices,
    compute_psi,
)
from sfco_nav.config import load_sfco_config
from sfco_nav.envs.discrete_vln_env import DiscreteVLNEnv
from sfco_nav.envs.habitat_vln_env import HabitatVLNEnv
from sfco_nav.eval.runner import run_episodes
from sfco_nav.eval.visualizer import render_navigation_frame, resolve_ffmpeg_binary
from sfco_nav.llm.client import MockScriptedLLMClient, RuleBasedFreeLLMClient
from sfco_nav.llm.parsers import (
    parse_final_object_response,
    parse_policy_response,
    parse_subgoal_chain_response,
)
from sfco_nav.llm.planner import SlowLLMPlanner
from sfco_nav.navigator.fast_navigator import FastReactiveNavigator
from sfco_nav.navigator.skills import (
    ACT_MOVE_FORWARD,
    ACT_STOP,
    ACT_TURN_LEFT,
    ACT_TURN_RIGHT,
)
from sfco_nav.perception.canonicalizer import LabelCanonicalizer
from sfco_nav.perception.detector import MockObjectDetector, RawDetection, compute_vision_tokens
from sfco_nav.perception.object_graph import PerceivedObjectGraph
from sfco_nav.perception.projection import (
    agent_to_world_3d,
    extract_robust_bbox_depth,
    project_bbox_to_3d,
    world_to_agent_relative,
)
from sfco_nav.types import ImaginedSubgoal, SkillType, TokenTimingStats


class TestSFCoNavArchitectureBoundaries(unittest.TestCase):
    """Ensure simulator imports stay strictly inside sfco_nav/envs/ and never enter scripts/."""

    def test_no_simulator_imports_outside_envs(self) -> None:
        forbidden = {"habitat", "habitat_sim"}
        violations = []

        for py_file in (REPO_ROOT / "sfco_nav").rglob("*.py"):
            rel = py_file.relative_to(REPO_ROOT)
            if rel.parts[:2] == ("sfco_nav", "envs"):
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in forbidden:
                            violations.append(f"{rel}:{node.lineno} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.split(".")[0] in forbidden:
                        violations.append(f"{rel}:{node.lineno} imports from {node.module}")

        for py_file in (REPO_ROOT / "scripts").rglob("*.py"):
            rel = py_file.relative_to(REPO_ROOT)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in forbidden:
                            violations.append(f"{rel}:{node.lineno} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.split(".")[0] in forbidden:
                        violations.append(f"{rel}:{node.lineno} imports from {node.module}")

        self.assertEqual(violations, [], f"Forbidden simulator imports: {violations}")


class TestLabelCanonicalizer(unittest.TestCase):
    def test_synonyms_and_formatting(self) -> None:
        canon = LabelCanonicalizer()
        self.assertEqual(canon.canonicalize("Couch"), "sofa")
        self.assertEqual(canon.canonicalize("the round table"), "table")
        self.assertEqual(canon.canonicalize("A. stairs_1"), "stairs")
        self.assertEqual(canon.canonicalize("wooden door_2"), "door")
        self.assertTrue(canon.matches("couch", "Sofa"))
        self.assertTrue(canon.matches("dining table", "round table"))
        self.assertFalse(canon.matches("bed", "sink"))


class TestAttributedGraphAlignmentBridge(unittest.TestCase):
    """Test Algorithm 1 and Equations (5)-(10) of the Slow-Fast Bridge."""

    def test_algorithm1_pq_normalization_and_high_confidence_match(self) -> None:
        perceived = {
            0: {"bed", "pillow", "lamp"},
            1: {"door", "pillow", "sofa"},
            2: {"sofa", "desk", "tv"},
        }
        imagined = {
            0: {"bed", "pillow", "lamp"},
            1: {"door", "pillow", "couch"},  # 'couch' canonicalizes to 'sofa'
            2: {"couch", "desk", "tv"},
        }
        aligner = AttributedGraphAligner(confidence_threshold=0.85)
        res = aligner.evaluate(perceived, imagined)

        # L1 normalization check on P and Q
        p_sum = res.P[0][0] + res.P[0][1] + res.P[1][0] + res.P[1][1]
        q_sum = res.Q[0][0] + res.Q[0][1] + res.Q[1][0] + res.Q[1][1]
        self.assertAlmostEqual(p_sum, 1.0, places=6)
        self.assertAlmostEqual(q_sum, 1.0, places=6)
        self.assertAlmostEqual(res.Q[0][1], 0.0, places=6)
        self.assertAlmostEqual(res.Q[1][0], 0.0, places=6)

        self.assertGreater(res.confidence, 0.90)
        self.assertFalse(res.should_trigger_slow)

    def test_disagreement_and_empty_plan_trigger_slow_planner(self) -> None:
        perceived = {
            0: {"toilet", "bathtub"},
            1: {"sink", "mirror"},
        }
        imagined = {
            0: {"bed", "nightstand", "lamp"},
            1: {"sofa", "tv", "table"},
        }
        aligner = AttributedGraphAligner(confidence_threshold=0.85)
        res_mismatch = aligner.evaluate(perceived, imagined)
        self.assertEqual(res_mismatch.confidence, 0.0)
        self.assertTrue(res_mismatch.should_trigger_slow)

        res_empty = aligner.evaluate(perceived, imagined, plan_is_empty=True)
        self.assertTrue(res_empty.should_trigger_slow)
        self.assertEqual(res_empty.reason, "empty_imagined_plan")

    def test_confidence_grows_with_observations(self) -> None:
        """Verify Fig. 5 behavior: sparse mismatch -> low C_t, rich agreement -> high C_t."""
        aligner = AttributedGraphAligner(confidence_threshold=0.85)
        # Early sparse partial match with many imagined unseen objects
        p_early = {0: {"pillow"}}
        i_early = {
            0: {"pillow", "bed", "lamp", "window", "nightstand"},
            1: {"door", "sofa", "table", "tv"},
        }
        r_early = aligner.evaluate(p_early, i_early)

        # Rich multi-step aligned observations
        p_rich = {
            0: {"pillow", "bed", "lamp", "window", "nightstand"},
            1: {"door", "sofa", "table", "tv", "pillow"},
            2: {"table", "chair", "tv", "desk"},
        }
        i_rich = {
            0: {"pillow", "bed", "lamp", "window", "nightstand"},
            1: {"door", "sofa", "table", "tv", "pillow"},
            2: {"table", "chair", "tv", "desk"},
        }
        r_rich = aligner.evaluate(p_rich, i_rich)
        self.assertLess(r_early.confidence, r_rich.confidence)
        self.assertTrue(r_early.should_trigger_slow)
        self.assertFalse(r_rich.should_trigger_slow)


class TestProjectionAndPerceivedObjectGraph(unittest.TestCase):
    def test_3d_projection_and_world_transform_roundtrip(self) -> None:
        # Center pixel (160, 120) on 320x240 image at depth 2.5m -> dead ahead (0, 0, 2.5)
        rel, dist, bearing, elev = project_bbox_to_3d(
            bbox_xyxy=(140.0, 100.0, 180.0, 140.0),
            depth_m=2.5,
            image_width=320,
            image_height=240,
            hfov_deg=90.0,
        )
        self.assertAlmostEqual(rel[0], 0.0, places=5)
        self.assertAlmostEqual(rel[1], 0.0, places=5)
        self.assertAlmostEqual(rel[2], 2.5, places=5)
        self.assertAlmostEqual(dist, 2.5, places=5)
        self.assertAlmostEqual(bearing, 0.0, places=5)
        self.assertAlmostEqual(elev, 0.0, places=5)

        # Left-of-center object -> negative bearing (turn_left)
        _, _, left_bearing, _ = project_bbox_to_3d((20.0, 100.0, 60.0, 140.0), 2.0, 320, 240, 90.0)
        self.assertLess(left_bearing, -0.3)

        # World <-> Agent transform roundtrip
        agent_pos = (1.5, 0.2, -3.0)
        yaw = 0.65
        rel_in = (-0.8, 0.3, 2.2)
        world_pt = agent_to_world_3d(rel_in, agent_pos, yaw)
        rel_out, _, bearing_out, _ = world_to_agent_relative(world_pt, agent_pos, yaw)
        for a, b in zip(rel_in, rel_out):
            self.assertAlmostEqual(a, b, places=5)
        self.assertAlmostEqual(bearing_out, math.atan2(rel_in[0], rel_in[2]), places=5)

    def test_perceived_object_graph_deduplication_and_prompt(self) -> None:
        depth_grid = [[2.0 for _ in range(320)] for _ in range(240)]
        d_med = extract_robust_bbox_depth(depth_grid, (100, 80, 220, 160))
        self.assertAlmostEqual(d_med or 0.0, 2.0, places=5)

        graph = PerceivedObjectGraph()
        dets_t1 = [
            RawDetection("bed", 0.92, (120, 80, 200, 160)),
            RawDetection("lamp", 0.85, (220, 80, 260, 140)),
        ]
        slice1 = graph.update_from_detections(
            timestep=1,
            detections=dets_t1,
            depth_image=depth_grid,
            agent_position=(0.0, 0.0, 0.0),
            agent_heading_rad=0.0,
        )
        self.assertIn("bed_1", slice1.objects)
        self.assertIn("lamp_1", slice1.objects)
        self.assertEqual(len(slice1.star_edges), 2)

        # Re-observing the same bed from the same pose merges into `bed_1` rather than `bed_2`
        slice2 = graph.update_from_detections(
            timestep=2,
            detections=[RawDetection("bed", 0.95, (122, 82, 202, 162))],
            depth_image=depth_grid,
            agent_position=(0.0, 0.0, 0.0),
            agent_heading_rad=0.0,
        )
        self.assertIn("bed_1", slice2.objects)
        self.assertNotIn("bed_2", graph.persistent_nodes)

        adj_txt = graph.to_adjacency_prompt()
        self.assertIn("'bed_1': [lamp]", adj_txt)


class TestSlowPlannerAndParsers(unittest.TestCase):
    def test_parsers_handle_think_tags_and_fenced_json(self) -> None:
        canon = LabelCanonicalizer()
        raw_goal_out = (
            "<think>Let me analyze the instruction...</think>\n"
            "```json\n"
            '{"thought": "Ends in laundry room at sink", "candidates": ["stairs", "door", "sink"], "final_choice": "sink",}\n'
            "```"
        )
        choice, cands, _ = parse_final_object_response(raw_goal_out, "stop at the sink", canon)
        self.assertEqual(choice, "sink")
        self.assertEqual(len(cands), 3)

        raw_policy = 'Thought: Moving down.\nNew Planning: Go down stairs then door.\nAction: A. stairs_1\nSkill: down'
        plan, act_obj, sk, _ = parse_policy_response(raw_policy, "sink", enable_object_skill=True)
        self.assertEqual(act_obj, "stairs_1")
        self.assertEqual(sk, SkillType.DOWN)
        self.assertIn("stairs", plan)

        raw_chain = (
            '{"thought": "priors", "action_chain": ["stairs", "door", "sink"], '
            '"skill_chain": ["down", "through", "stop"], '
            '"graph_chain": {"Action1": ["stairs", "railing"], "Action2": ["door", "washing machine"], "Action3": ["sink", "mirror"]}}'
        )
        chain = parse_subgoal_chain_response(
            raw_text=raw_chain,
            immediate_target="stairs",
            immediate_skill=SkillType.DOWN,
            final_goal="sink",
            reasoning_trace=plan,
            current_t=1,
            canonicalizer=canon,
        )
        self.assertEqual(len(chain.subgoals), 3)
        self.assertEqual(chain.subgoals[0].skill, SkillType.DOWN)
        self.assertEqual(chain.subgoals[1].skill, SkillType.THROUGH)
        self.assertEqual(chain.subgoals[2].skill, SkillType.STOP)

    def test_slow_planner_ablation_flags(self) -> None:
        mock_llm = MockScriptedLLMClient()
        graph = PerceivedObjectGraph()
        stats = TokenTimingStats()

        # When enable_chain_decision=False (Table IV ablation), generate_plan makes 1 LLM call (f_policy) instead of 2
        planner_no_chain = SlowLLMPlanner(
            llm_client=mock_llm,
            enable_chain_decision=False,
            enable_object_skill=False,
        )
        chain = planner_no_chain.generate_plan(
            instruction="Walk through the door and stop at the bed.",
            reached_history=[],
            perceived_graph=graph,
            final_goal="bed",
            current_t=1,
            stats=stats,
        )
        self.assertEqual(stats.llm_api_calls, 1)
        self.assertEqual(len(chain.subgoals), 1)
        self.assertEqual(chain.subgoals[0].skill, SkillType.APPROACH)


class TestFastReactiveNavigatorSkills(unittest.TestCase):
    def test_continuous_approach_through_and_stop(self) -> None:
        graph = PerceivedObjectGraph()
        nav = FastReactiveNavigator(
            stop_distance_m=3.0,
            approach_reach_m=1.2,
            through_clearance_m=0.5,
            forward_step_m=0.25,
        )
        open_depth = [[3.5 for _ in range(320)] for _ in range(240)]

        # Door visible to the right at 2.0m -> turn_right first
        graph.update_from_detections(
            timestep=1,
            detections=[RawDetection("door", 0.9, (250, 80, 300, 180))],
            depth_image=[[2.0 for _ in range(320)] for _ in range(240)],
        )
        sg_door = ImaginedSubgoal("door", "door", SkillType.THROUGH, {"door"})
        dec1 = nav.select_action(graph, sg_door, "table", {"depth": open_depth})
        self.assertEqual(dec1.action, ACT_TURN_RIGHT)
        self.assertFalse(dec1.subgoal_completed)

        # Door now centered at 0.9m -> enters portal crossing mode and finishes after clearance steps
        graph.reset()
        graph.update_from_detections(
            timestep=2,
            detections=[RawDetection("door", 0.9, (140, 80, 180, 180))],
            depth_image=[[0.9 for _ in range(320)] for _ in range(240)],
        )
        dec2 = nav.select_action(graph, sg_door, "table", {"depth": open_depth})
        self.assertEqual(dec2.action, ACT_MOVE_FORWARD)
        self.assertFalse(dec2.subgoal_completed)
        dec3 = nav.select_action(graph, sg_door, "table", {"depth": open_depth})
        self.assertEqual(dec3.action, ACT_MOVE_FORWARD)
        self.assertTrue(dec3.subgoal_completed)

        # Final goal visible within stop distance -> emits ACT_STOP
        nav.on_subgoal_changed()
        graph.reset()
        graph.update_from_detections(
            timestep=3,
            detections=[RawDetection("round table", 0.95, (140, 80, 180, 180))],
            depth_image=[[1.5 for _ in range(320)] for _ in range(240)],
        )
        sg_stop = ImaginedSubgoal("round table", "table", SkillType.STOP, {"table", "chair"})
        dec_stop = nav.select_action(graph, sg_stop, "table", {"depth": open_depth}, is_last_subgoal=True)
        self.assertEqual(dec_stop.action, ACT_STOP)
        self.assertTrue(dec_stop.subgoal_completed)


class TestEndToEndSFCoNavVsSFNav(unittest.TestCase):
    """Verify full Algorithm 2 rollout: SFCo-Nav achieves 100% SR on the suite while cutting LLM tokens vs SF-Nav."""

    def test_sfco_nav_cuts_tokens_and_triggers_while_preserving_success(self) -> None:
        cfg_sfco = load_sfco_config(
            overrides=[
                "perception.detector=mock",
                "llm.provider=rule_based",
                "bridge.enabled=true",
                "bridge.confidence_threshold=0.80",
            ]
        )
        cfg_sfnav = load_sfco_config(
            overrides=[
                "perception.detector=mock",
                "llm.provider=rule_based",
                "bridge.enabled=false",
            ]
        )

        with DiscreteVLNEnv.from_synthetic_suite() as env1:
            agent_sfco = SFCoNavAgent(
                cfg=cfg_sfco,
                llm_client=RuleBasedFreeLLMClient(simulated_latency_s=0.01),
                detector=MockObjectDetector(),
            )
            sum_sfco = run_episodes(agent_sfco, env1, method_name="SFCo-Nav")

        with DiscreteVLNEnv.from_synthetic_suite() as env2:
            agent_sfnav = SFCoNavAgent(
                cfg=cfg_sfnav,
                llm_client=RuleBasedFreeLLMClient(simulated_latency_s=0.01),
                detector=MockObjectDetector(),
            )
            sum_sfnav = run_episodes(agent_sfnav, env2, method_name="SF-Nav")

        self.assertEqual(sum_sfco.num_episodes, 3)
        self.assertEqual(sum_sfco.sr_pct, 100.0)
        self.assertEqual(sum_sfnav.sr_pct, 100.0)
        self.assertGreater(sum_sfco.spl_pct, 80.0)

        # Core SFCo-Nav guarantee: asynchronous bridge saves LLM triggers, L-Tok, U-Tok, and T-Time
        self.assertLess(sum_sfco.avg_llm_triggers, sum_sfnav.avg_llm_triggers)
        self.assertGreater(sum_sfco.avg_fast_steps, 0.0)
        self.assertLess(sum_sfco.l_tok, sum_sfnav.l_tok)
        self.assertLess(sum_sfco.u_tok, sum_sfnav.u_tok)
        self.assertEqual(compute_vision_tokens(320, 240, "paper_fixed"), 150)

    def test_live_preview_and_video_recording(self) -> None:
        import shutil
        import tempfile
        from PIL import Image

        tmp_dir = Path(tempfile.mkdtemp(prefix="sfco_vis_test_"))
        try:
            live_jpg = tmp_dir / "live_preview.jpg"
            vid_dir = tmp_dir / "videos"
            cfg = load_sfco_config(
                overrides=[
                    "perception.detector=mock",
                    "llm.provider=rule_based",
                    "bridge.enabled=true",
                    "bridge.confidence_threshold=0.80",
                ]
            )
            with DiscreteVLNEnv.from_synthetic_suite() as env:
                agent = SFCoNavAgent(
                    cfg=cfg,
                    llm_client=RuleBasedFreeLLMClient(),
                    detector=MockObjectDetector(),
                )
                summary = run_episodes(
                    agent=agent,
                    env=env,
                    num_episodes=1,
                    method_name="SFCo-Nav",
                    video_dir=vid_dir,
                    video_fps=4,
                    live_preview_path=live_jpg,
                )

            # Live preview JPEG must exist, be valid RGB, and have even H.264 dimensions (864x520)
            self.assertTrue(live_jpg.is_file())
            with Image.open(live_jpg) as im:
                self.assertEqual(im.size, (864, 520))

            # Recorded video file (.mp4 when ffmpeg is present, else .gif fallback) must exist & be non-empty
            ep0 = summary.episodes[0]
            self.assertIsNotNone(ep0["video_path"])
            vpath = Path(ep0["video_path"])
            self.assertTrue(vpath.is_file())
            self.assertGreater(vpath.stat().st_size, 1000)
            if resolve_ffmpeg_binary() is not None:
                self.assertEqual(vpath.suffix, ".mp4")
            else:
                self.assertIn(vpath.suffix, (".mp4", ".gif"))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


    def test_hm3d_basis_glb_scene_discovery(self) -> None:
        """Ensure HM3D `*.basis.glb` meshes are discovered while `*.semantic.glb` meshes are excluded."""
        import shutil
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp(prefix="sfco_hm3d_disc_"))
        try:
            scene_folder = tmp_dir / "scene_datasets" / "hm3d" / "val" / "00800-TEEsavR23oF"
            scene_folder.mkdir(parents=True, exist_ok=True)
            basis_glb = scene_folder / "TEEsavR23oF.basis.glb"
            sem_glb = scene_folder / "TEEsavR23oF.semantic.glb"
            plain_glb = scene_folder / "mp3d_room.glb"
            basis_glb.write_bytes(b"glb")
            sem_glb.write_bytes(b"sem")
            plain_glb.write_bytes(b"glb")

            discovered = HabitatVLNEnv._discover_scenes(None, tmp_dir)
            self.assertEqual(
                discovered,
                sorted([str(basis_glb.resolve()), str(plain_glb.resolve())]),
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
