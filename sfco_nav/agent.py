"""Main SFCo-Nav Slow-Fast Collaborative Agent implementing Algorithm 2 (Page 6)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from sfco_nav.bridge.graph_alignment import AttributedGraphAligner
from sfco_nav.config import ConfigNode
from sfco_nav.llm.client import BaseLLMClient, build_llm_client
from sfco_nav.llm.planner import SlowLLMPlanner
from sfco_nav.navigator.fast_navigator import FastReactiveNavigator
from sfco_nav.navigator.skills import ACT_STOP
from sfco_nav.perception.canonicalizer import LabelCanonicalizer
from sfco_nav.perception.detector import BaseObjectDetector, RawDetection, build_detector
from sfco_nav.perception.object_graph import PerceivedObjectGraph
from sfco_nav.types import (
    AlignmentResult,
    ImaginedSubgoal,
    SkillType,
    StepRecord,
    SubgoalChain,
    TokenTimingStats,
)


class SFCoNavAgent:
    """SFCo-Nav zero-shot VLN agent coupling SlowLLMPlanner, FastReactiveNavigator, and AttributedGraphAligner."""

    def __init__(
        self,
        cfg: ConfigNode,
        llm_client: Optional[BaseLLMClient] = None,
        detector: Optional[BaseObjectDetector] = None,
        canonicalizer: Optional[LabelCanonicalizer] = None,
    ) -> None:
        self.cfg = cfg
        self.canonicalizer = canonicalizer or LabelCanonicalizer()

        env_cfg = cfg.get("env", {})
        perc_cfg = cfg.get("perception", {})
        plan_cfg = cfg.get("planner", {})
        bridge_cfg = cfg.get("bridge", {})
        nav_cfg = cfg.get("navigator", {})
        llm_cfg = cfg.get("llm", {})

        self.detector = detector or build_detector(perc_cfg)
        self.llm_client = llm_client or build_llm_client(llm_cfg, canonicalizer=self.canonicalizer)

        self.perceived_graph = PerceivedObjectGraph(
            canonicalizer=self.canonicalizer,
            hfov_deg=float(env_cfg.get("hfov_deg", 90.0)),
            min_depth_m=float(perc_cfg.get("min_depth_m", 0.15)),
            max_depth_m=float(perc_cfg.get("max_depth_m", 10.0)),
            merge_radius_m=float(perc_cfg.get("merge_radius_m", 0.85)),
            adjacency_radius_m=float(perc_cfg.get("adjacency_radius_m", 3.0)),
        )

        self.slow_planner = SlowLLMPlanner(
            llm_client=self.llm_client,
            canonicalizer=self.canonicalizer,
            enable_chain_decision=bool(plan_cfg.get("enable_chain_decision", True)),
            enable_object_skill=bool(plan_cfg.get("enable_object_skill", True)),
            max_chain_length=int(plan_cfg.get("max_chain_length", 6)),
            max_graph_objects_in_prompt=int(plan_cfg.get("max_graph_objects_in_prompt", 20)),
            temperature=float(llm_cfg.get("temperature", 0.1)),
            max_tokens=int(llm_cfg.get("max_tokens", 512)),
        )

        self.bridge_enabled = bool(bridge_cfg.get("enabled", True))
        self.bridge = AttributedGraphAligner(
            confidence_threshold=float(bridge_cfg.get("confidence_threshold", 0.85)),
            struct_term=str(bridge_cfg.get("struct_term", "p11")),
            formula_mode=str(bridge_cfg.get("formula_mode", "corrected_tit2024")),
            min_time_nodes_for_fast=int(bridge_cfg.get("min_time_nodes_for_fast", 1)),
            min_shared_objects=int(bridge_cfg.get("min_shared_objects", 1)),
            canonicalizer=self.canonicalizer,
        )

        self.fast_navigator = FastReactiveNavigator(
            canonicalizer=self.canonicalizer,
            stop_distance_m=float(nav_cfg.get("stop_distance_m", 3.0)),
            approach_reach_m=float(nav_cfg.get("approach_reach_m", 1.25)),
            through_clearance_m=float(nav_cfg.get("through_clearance_m", 1.25)),
            elevation_change_m=float(nav_cfg.get("elevation_change_m", 0.65)),
            turn_threshold_deg=float(nav_cfg.get("turn_threshold_deg", 18.0)),
            obstacle_clearance_m=float(nav_cfg.get("obstacle_clearance_m", 0.45)),
            forward_step_m=float(env_cfg.get("forward_step_m", 0.25)),
            max_steps_per_subgoal=int(nav_cfg.get("max_steps_per_subgoal", 25)),
            scan_steps_on_missing=int(nav_cfg.get("scan_steps_on_missing", 12)),
        )

        # Episode state (Algorithm 2)
        self.instruction: str = ""
        self.raw_final_goal: str = ""
        self.final_goal: str = ""
        self.reached_history: List[str] = []
        self.active_chain: SubgoalChain = SubgoalChain()
        self._chain_imagined_history: List[Set[str]] = []
        self._alignment_anchor_t: int = 1
        self._pending_replan_from_nav: bool = False
        self.timestep: int = 0
        self.stats: TokenTimingStats = TokenTimingStats()
        self.trace: List[StepRecord] = []
        self.last_alignment: Optional[AlignmentResult] = None
        self.last_detections: List[RawDetection] = []

    def reset(self, instruction: str) -> None:
        """Algorithm 2 Lines 1-3: Initialize G_0^p, H_0, identify o_goal, and generate initial plan P_0."""
        self.instruction = instruction
        self.perceived_graph.reset()
        self.slow_planner.reset()
        self.fast_navigator.reset_episode()

        self.reached_history = []
        self.stats = TokenTimingStats()
        self.trace = []
        self.timestep = 0
        self._alignment_anchor_t = 1
        self._pending_replan_from_nav = False
        self.last_alignment = None
        self.last_detections = []

        # Line 2: Call Pi_slow to identify final target o_goal via Eq. (1)
        self.raw_final_goal, self.final_goal = self.slow_planner.identify_final_goal(
            instruction=self.instruction,
            stats=self.stats,
        )

        # Line 3: Generate initial plan P_0 <- f_chain(f_policy(I, H_0, G_0^p))
        self.active_chain = self.slow_planner.generate_plan(
            instruction=self.instruction,
            reached_history=self.reached_history,
            perceived_graph=self.perceived_graph,
            final_goal=self.final_goal,
            current_t=0,
            stats=self.stats,
        )
        self._snapshot_chain_imagined_graphs()

    def _snapshot_chain_imagined_graphs(self) -> None:
        """Record the full ordered list of imagined object sets G_{0:N-1}^i for the current plan window."""
        self._chain_imagined_history = [
            set(sg.imagined_objects) for sg in self.active_chain.subgoals
        ]

    def _build_imagined_window(self, num_perceived_slices: int) -> Dict[int, Set[str]]:
        """Align imagined subgoal graphs G_{0:k}^i with the perceived slices since the last replan."""
        if not self._chain_imagined_history:
            return {}
        out: Dict[int, Set[str]] = {}
        total_imag = len(self._chain_imagined_history)
        window_len = max(1, min(max(num_perceived_slices, 1), total_imag))
        # In continuous control where one subgoal spans several timesteps, map excess perceived slices
        # onto the currently active subgoal's imagined scene prior as well.
        for idx in range(max(window_len, num_perceived_slices)):
            chain_idx = min(idx, total_imag - 1)
            out[idx] = set(self._chain_imagined_history[chain_idx])
        return out

    def _active_detection_prompts(self) -> List[str]:
        extra: List[str] = []
        if self.raw_final_goal:
            extra.append(self.raw_final_goal)
        if self.final_goal:
            extra.append(self.final_goal)
        for sg in self.active_chain.subgoals:
            extra.append(sg.target_object)
            extra.append(sg.canonical_target)
            extra.extend(sg.imagined_objects)
        return self.canonicalizer.build_detection_prompt_list(extra_targets=extra)

    def step(self, obs: Dict[str, Any]) -> Any:
        """Execute one perception -> alignment -> (optional slow trigger) -> fast action step (Algorithm 2 Lines 5-22)."""
        self.timestep += 1
        t = self.timestep

        # 1. Perception & Local Graph Update (Lines 5-6)
        prompt_labels = self._active_detection_prompts()
        det_context = dict(obs)
        det_context["timestep"] = t
        det_out = self.detector.detect(
            rgb_image=obs.get("rgb"),
            candidate_labels=prompt_labels,
            context=det_context,
        )
        self.last_detections = list(det_out.detections)
        self.stats.vision_tokens += det_out.vision_tokens
        self.stats.vision_time_s += det_out.elapsed_s
        self.stats.vision_frames += 1

        rgb = obs.get("rgb")
        img_h, img_w = 240, 320
        if hasattr(rgb, "shape") and len(rgb.shape) >= 2:
            img_h, img_w = int(rgb.shape[0]), int(rgb.shape[1])

        cur_slice = self.perceived_graph.update_from_detections(
            timestep=t,
            detections=det_out.detections,
            depth_image=obs.get("depth"),
            image_width=img_w,
            image_height=img_h,
            agent_position=obs.get("agent_position"),
            agent_heading_rad=obs.get("agent_heading_rad"),
            precomputed_nodes=obs.get("precomputed_nodes"),
        )

        # 2. Confidence Evaluation via Slow-Fast Bridge (Lines 7-9)
        p_window = self.perceived_graph.get_perceived_by_time(
            start_t=self._alignment_anchor_t,
            end_t=t,
        )
        i_window = self._build_imagined_window(num_perceived_slices=len(p_window))

        force_slow = (not self.bridge_enabled) or self._pending_replan_from_nav
        align_res = self.bridge.evaluate(
            perceived_by_time=p_window,
            imagined_by_time=i_window,
            plan_is_empty=self.active_chain.is_empty,
            force_trigger=force_slow,
        )
        if self._pending_replan_from_nav and self.bridge_enabled:
            align_res.reason = "subgoal_timeout_replan"
        self._pending_replan_from_nav = False
        self.last_alignment = align_res

        # 3a. Slow LLM Trigger if C_t <= tau_C (Lines 10-14)
        triggered_slow = align_res.should_trigger_slow
        if triggered_slow:
            visible_hints: Optional[List[str]] = None
            if "candidates" in obs and obs["candidates"]:
                cand_union: Set[str] = set()
                for c in obs["candidates"]:
                    cand_union.update(self.canonicalizer.canonicalize_set(c.get("objects", [])))
                if cand_union:
                    visible_hints = sorted(cand_union)

            self.active_chain = self.slow_planner.generate_plan(
                instruction=self.instruction,
                reached_history=self.reached_history,
                perceived_graph=self.perceived_graph,
                final_goal=self.final_goal,
                current_t=t,
                stats=self.stats,
                visible_candidates=visible_hints,
            )
            self._alignment_anchor_t = t
            self._snapshot_chain_imagined_graphs()
            self.fast_navigator.on_subgoal_changed()
        else:
            # 3b. Fast Navigator Execution without invoking LLM (Lines 15-17)
            self.stats.fast_steps += 1

        # 4. Reactive Navigation (Lines 18-22)
        cur_subgoal = self.active_chain.current()
        if cur_subgoal is None:
            cur_subgoal = ImaginedSubgoal(
                target_object=self.final_goal or "goal",
                canonical_target=self.final_goal or "goal",
                skill=SkillType.STOP,
                imagined_objects={self.final_goal} if self.final_goal else set(),
                step_index=0,
            )

        is_last = len(self.active_chain.subgoals) <= 1
        decision = self.fast_navigator.select_action(
            perceived_graph=self.perceived_graph,
            subgoal=cur_subgoal,
            final_goal=self.final_goal,
            obs=obs,
            is_last_subgoal=is_last,
        )

        if decision.subgoal_completed:
            popped = self.active_chain.pop_current()
            if popped is not None:
                self.reached_history.append(popped.canonical_target)
            self.fast_navigator.on_subgoal_changed()
        elif decision.request_replan:
            self._pending_replan_from_nav = True

        self.trace.append(
            StepRecord(
                timestep=t,
                observed_objects=sorted(cur_slice.canonical_labels),
                active_target=cur_subgoal.canonical_target,
                active_skill=cur_subgoal.skill.value,
                imagined_objects=sorted(cur_subgoal.imagined_objects),
                confidence=align_res.confidence,
                triggered_slow=triggered_slow,
                trigger_reason=align_res.reason,
                action=decision.action,
                subgoal_completed=decision.subgoal_completed,
            )
        )
        return decision.action

    @staticmethod
    def is_stop_action(action: Any) -> bool:
        return action == ACT_STOP or str(action).upper() == "STOP"
