"""Fast Reactive Navigator pi_fast (Section IV-C.2).

Executes the current Slow Planner subgoal (o_t, sk_t, G_t^i) in real time using:
  - Continuous mode (Habitat RGB-D / legged robot): approach, through, up, down, stop
    primitives + 360-deg visual scan and greedy imagined-graph alignment exploration.
  - Discrete mode (R2R / REVERIE viewpoint connectivity graph): viewpoint scoring combining
    target object grounding, imagined graph alignment G_t^i, skill elevation/portal bias,
    and revisit suppression.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

from sfco_nav.navigator.skills import (
    ACT_MOVE_FORWARD,
    ACT_STOP,
    ACT_TURN_LEFT,
    ACT_TURN_RIGHT,
    NavDecision,
    jaccard_overlap,
    measure_sector_depths,
    steer_toward_bearing,
)
from sfco_nav.perception.canonicalizer import LabelCanonicalizer
from sfco_nav.perception.object_graph import PerceivedObjectGraph
from sfco_nav.types import ImaginedSubgoal, SkillType


class FastReactiveNavigator:
    """Low-latency reactive policy pi_fast mapping (G_t^p, o_t, sk_t, G_t^i) -> action a_t."""

    def __init__(
        self,
        canonicalizer: Optional[LabelCanonicalizer] = None,
        stop_distance_m: float = 3.0,
        approach_reach_m: float = 1.25,
        through_clearance_m: float = 1.25,
        elevation_change_m: float = 0.65,
        turn_threshold_deg: float = 18.0,
        obstacle_clearance_m: float = 0.45,
        forward_step_m: float = 0.25,
        max_steps_per_subgoal: int = 25,
        scan_steps_on_missing: int = 12,
    ) -> None:
        self.canonicalizer = canonicalizer or LabelCanonicalizer()
        self.stop_distance_m = float(stop_distance_m)
        self.approach_reach_m = float(approach_reach_m)
        self.through_clearance_m = float(through_clearance_m)
        self.elevation_change_m = float(elevation_change_m)
        self.turn_threshold_rad = math.radians(float(turn_threshold_deg))
        self.obstacle_clearance_m = float(obstacle_clearance_m)
        self.forward_step_m = max(0.05, float(forward_step_m))
        self.max_steps_per_subgoal = max(2, int(max_steps_per_subgoal))
        self.scan_steps_on_missing = max(1, int(scan_steps_on_missing))

        self._subgoal_steps: int = 0
        self._crossing_steps_remaining: int = 0
        self._stair_anchor_y: Optional[float] = None
        self._stair_forward_steps: int = 0
        self._scan_steps_taken: int = 0
        self._best_scan_score: float = -1.0
        self._best_scan_steps_ago: int = 0
        self._align_turn_Backtrack: int = 0
        self._visited_viewpoints: Dict[str, int] = {}

    def reset_episode(self) -> None:
        self.on_subgoal_changed()
        self._visited_viewpoints.clear()

    def on_subgoal_changed(self) -> None:
        self._subgoal_steps = 0
        self._crossing_steps_remaining = 0
        self._stair_anchor_y = None
        self._stair_forward_steps = 0
        self._scan_steps_taken = 0
        self._best_scan_score = -1.0
        self._best_scan_steps_ago = 0
        self._align_turn_Backtrack = 0

    def select_action(
        self,
        perceived_graph: PerceivedObjectGraph,
        subgoal: ImaginedSubgoal,
        final_goal: str,
        obs: Dict[str, Any],
        is_last_subgoal: bool = False,
    ) -> NavDecision:
        """Select low-level control action or discrete viewpoint hop for `subgoal`."""
        if "candidates" in obs and obs["candidates"] is not None:
            return self._select_discrete_action(
                perceived_graph=perceived_graph,
                subgoal=subgoal,
                final_goal=final_goal,
                obs=obs,
                is_last_subgoal=is_last_subgoal,
            )
        return self._select_continuous_action(
            perceived_graph=perceived_graph,
            subgoal=subgoal,
            final_goal=final_goal,
            obs=obs,
            is_last_subgoal=is_last_subgoal,
        )

    # ------------------------------------------------------------------
    # Continuous control mode (Habitat RGB-D / physical robot)
    # ------------------------------------------------------------------
    def _select_continuous_action(
        self,
        perceived_graph: PerceivedObjectGraph,
        subgoal: ImaginedSubgoal,
        final_goal: str,
        obs: Dict[str, Any],
        is_last_subgoal: bool,
    ) -> NavDecision:
        self._subgoal_steps += 1
        depth = obs.get("depth")
        collided = bool(obs.get("collided", False))
        agent_pos: Optional[Tuple[float, float, float]] = obs.get("agent_position")
        agent_yaw: Optional[float] = obs.get("agent_heading_rad")

        # 0. Active portal-crossing continuation ('through' stage 2)
        if self._crossing_steps_remaining > 0:
            self._crossing_steps_remaining -= 1
            act = steer_toward_bearing(
                0.0,
                self.turn_threshold_rad,
                depth,
                obstacle_clearance_m=self.obstacle_clearance_m,
                collided_last_step=collided,
            )
            done_cross = self._crossing_steps_remaining == 0
            return NavDecision(
                action=act,
                subgoal_completed=done_cross,
                note="through_portal_crossing",
            )

        # 1. Global final-goal stop check when on final subgoal or skill == STOP
        if subgoal.skill == SkillType.STOP or (
            is_last_subgoal and self.canonicalizer.matches(subgoal.canonical_target, final_goal)
        ):
            goal_hit = perceived_graph.find_target_node(
                final_goal,
                allow_memory=True,
                agent_position=agent_pos,
                agent_heading_rad=agent_yaw,
            )
            if goal_hit is not None:
                _, dist_m, bearing_rad, visible_now = goal_hit
                # Step slightly well inside stop_distance_m (e.g. 0.75 * d_stop) to account for bbox-to-goal-center offset
                safe_stop_m = max(self.approach_reach_m, 0.75 * self.stop_distance_m)
                if dist_m <= safe_stop_m and (visible_now or dist_m <= self.approach_reach_m):
                    return NavDecision(
                        action=ACT_STOP,
                        subgoal_completed=True,
                        note=f"reached_final_goal({dist_m:.2f}m)",
                    )
                act = steer_toward_bearing(
                    bearing_rad,
                    self.turn_threshold_rad,
                    depth,
                    obstacle_clearance_m=self.obstacle_clearance_m,
                    collided_last_step=collided,
                )
                return NavDecision(action=act, subgoal_completed=False, note="approaching_final_goal")

        # 2. Locate current subgoal target o_t in G_t^p / G_{1:t}^p
        target_hit = perceived_graph.find_target_node(
            subgoal.target_object,
            allow_memory=True,
            agent_position=agent_pos,
            agent_heading_rad=agent_yaw,
        )

        if target_hit is not None:
            self._scan_steps_taken = 0
            _, dist_m, bearing_rad, _ = target_hit

            # Skill: THROUGH (e.g. door / archway)
            if subgoal.skill == SkillType.THROUGH:
                if dist_m <= max(1.0, self.approach_reach_m) and abs(bearing_rad) <= self.turn_threshold_rad:
                    self._crossing_steps_remaining = max(
                        1, int(math.ceil(self.through_clearance_m / self.forward_step_m)) - 1
                    )
                    act = steer_toward_bearing(
                        0.0,
                        self.turn_threshold_rad,
                        depth,
                        obstacle_clearance_m=self.obstacle_clearance_m,
                        collided_last_step=collided,
                    )
                    return NavDecision(
                        action=act,
                        subgoal_completed=(self._crossing_steps_remaining == 0),
                        note="entering_portal",
                    )
                act = steer_toward_bearing(
                    bearing_rad,
                    self.turn_threshold_rad,
                    depth,
                    obstacle_clearance_m=self.obstacle_clearance_m,
                    collided_last_step=collided,
                )
                return NavDecision(action=act, subgoal_completed=False, note="approaching_portal")

            # Skill: UP / DOWN (stairs)
            if subgoal.skill in (SkillType.UP, SkillType.DOWN):
                if self._stair_anchor_y is None and agent_pos is not None:
                    self._stair_anchor_y = float(agent_pos[1])

                elev_done = False
                if self._stair_anchor_y is not None and agent_pos is not None:
                    dy = float(agent_pos[1]) - self._stair_anchor_y
                    if subgoal.skill == SkillType.UP and dy >= self.elevation_change_m:
                        elev_done = True
                    elif subgoal.skill == SkillType.DOWN and (-dy) >= self.elevation_change_m:
                        elev_done = True

                if dist_m <= self.approach_reach_m:
                    self._stair_forward_steps += 1
                    fallback_steps = max(3, int(math.ceil(1.5 / self.forward_step_m)))
                    if elev_done or self._stair_forward_steps >= fallback_steps:
                        return NavDecision(
                            action=ACT_MOVE_FORWARD,
                            subgoal_completed=True,
                            note=f"completed_stairs_{subgoal.skill.value}",
                        )

                act = steer_toward_bearing(
                    bearing_rad,
                    self.turn_threshold_rad,
                    depth,
                    obstacle_clearance_m=self.obstacle_clearance_m,
                    collided_last_step=collided,
                )
                return NavDecision(
                    action=act,
                    subgoal_completed=elev_done,
                    note=f"traversing_stairs_{subgoal.skill.value}",
                )

            # Default Skill: APPROACH
            if dist_m <= self.approach_reach_m:
                if is_last_subgoal and self.canonicalizer.matches(subgoal.canonical_target, final_goal):
                    return NavDecision(
                        action=ACT_STOP,
                        subgoal_completed=True,
                        note="approached_final_goal_stop",
                    )
                return NavDecision(
                    action=ACT_MOVE_FORWARD if abs(bearing_rad) > self.turn_threshold_rad else ACT_TURN_LEFT,
                    subgoal_completed=True,
                    note=f"approached_{subgoal.canonical_target}",
                )

            act = steer_toward_bearing(
                bearing_rad,
                self.turn_threshold_rad,
                depth,
                obstacle_clearance_m=self.obstacle_clearance_m,
                collided_last_step=collided,
            )
            timed_out = self._subgoal_steps >= self.max_steps_per_subgoal
            return NavDecision(
                action=act,
                subgoal_completed=False,
                request_replan=timed_out,
                note=f"approaching_{subgoal.canonical_target}",
            )

        # 3. Target not yet observed: 360-deg visual scan + greedy imagined-graph alignment (Section IV-A)
        cur_slice = perceived_graph.current_slice()
        cur_labels = cur_slice.canonical_labels if cur_slice else set()
        _, center_d, _ = measure_sector_depths(depth)
        align_score = jaccard_overlap(cur_labels, subgoal.imagined_objects) + 0.05 * min(center_d, 5.0)

        if self._scan_steps_taken < self.scan_steps_on_missing:
            if align_score > self._best_scan_score:
                self._best_scan_score = align_score
                self._best_scan_steps_ago = 0
            else:
                self._best_scan_steps_ago += 1
            self._scan_steps_taken += 1
            if self._scan_steps_taken == self.scan_steps_on_missing and self._best_scan_steps_ago > 0:
                self._align_turn_Backtrack = self._best_scan_steps_ago
            return NavDecision(
                action=ACT_TURN_LEFT,
                subgoal_completed=False,
                note="scanning_for_target",
            )

        if self._align_turn_Backtrack > 0:
            self._align_turn_Backtrack -= 1
            return NavDecision(
                action=ACT_TURN_RIGHT,
                subgoal_completed=False,
                note="orienting_to_best_imagined_alignment",
            )

        timed_out = self._subgoal_steps >= self.max_steps_per_subgoal
        if timed_out and subgoal.skill == SkillType.STOP and is_last_subgoal:
            return NavDecision(
                action=ACT_STOP,
                subgoal_completed=True,
                note="stop_fallback_on_timeout",
            )

        act = steer_toward_bearing(
            0.0,
            self.turn_threshold_rad,
            depth,
            obstacle_clearance_m=self.obstacle_clearance_m,
            collided_last_step=collided,
        )
        return NavDecision(
            action=act,
            subgoal_completed=False,
            request_replan=timed_out,
            note="exploring_max_alignment_frontier",
        )

    # ------------------------------------------------------------------
    # Discrete viewpoint graph mode (R2R & REVERIE benchmarks)
    # ------------------------------------------------------------------
    def _select_discrete_action(
        self,
        perceived_graph: PerceivedObjectGraph,
        subgoal: ImaginedSubgoal,
        final_goal: str,
        obs: Dict[str, Any],
        is_last_subgoal: bool,
    ) -> NavDecision:
        cur_vp = str(obs.get("viewpoint_id", ""))
        if cur_vp:
            self._visited_viewpoints[cur_vp] = self._visited_viewpoints.get(cur_vp, 0) + 1

        candidates: List[Dict[str, Any]] = list(obs.get("candidates") or [])
        cur_slice = perceived_graph.current_slice()
        cur_objs = cur_slice.canonical_labels if cur_slice else set()
        canon_goal = self.canonicalizer.canonicalize(final_goal)
        canon_target = subgoal.canonical_target

        # Check stopping condition at current viewpoint
        goal_here = any(self.canonicalizer.matches(o, canon_goal) for o in cur_objs)
        if subgoal.skill == SkillType.STOP and (goal_here or not candidates):
            return NavDecision(action="STOP", subgoal_completed=True, note="discrete_stop_at_goal")
        if is_last_subgoal and goal_here:
            # Stop if goal is right here and within d_stop (if distance info provided)
            goal_node = perceived_graph.find_target_node(final_goal, allow_memory=False)
            if goal_node is None or goal_node[1] <= self.stop_distance_m:
                return NavDecision(action="STOP", subgoal_completed=True, note="discrete_goal_detected_stop")

        if not candidates:
            return NavDecision(action="STOP", subgoal_completed=True, note="no_navigable_candidates")

        best_vp_id: Optional[str] = None
        best_score = -1e9
        best_has_target = False

        for cand in candidates:
            vp_id = str(cand["viewpoint_id"])
            cand_raw_objs = cand.get("objects", [])
            cand_objs: Set[str] = self.canonicalizer.canonicalize_set(cand_raw_objs)
            dist_m = float(cand.get("distance_m", 2.0))
            delta_y = float(cand.get("delta_y", 0.0))
            elev_rad = float(cand.get("rel_elevation_rad", 0.0))
            visits = self._visited_viewpoints.get(vp_id, 0)

            score = 0.0
            has_target = any(self.canonicalizer.matches(o, canon_target) for o in cand_objs)
            if has_target:
                score += 4.5 + (1.0 / (1.0 + max(0.0, dist_m)))

            # Greedy alignment between candidate viewpoint objects and subgoal imagined graph G_t^i
            score += 2.5 * jaccard_overlap(cand_objs, subgoal.imagined_objects)

            # Bonus if final goal is visible on the final leg
            if is_last_subgoal and any(self.canonicalizer.matches(o, canon_goal) for o in cand_objs):
                score += 3.0

            # Skill directional compatibility (penalize opposite vertical transition)
            if subgoal.skill == SkillType.UP:
                if delta_y > 0.20 or elev_rad > 0.08:
                    score += 3.0
                elif delta_y < -0.20 or elev_rad < -0.08:
                    score -= 4.0
            elif subgoal.skill == SkillType.DOWN:
                if delta_y < -0.20 or elev_rad < -0.08:
                    score += 3.0
                elif delta_y > 0.20 or elev_rad > 0.08:
                    score -= 4.0
            elif subgoal.skill == SkillType.THROUGH and ("door" in cand_objs or "hallway" in cand_objs):
                score += 1.5

            # Penalize revisiting previously traversed viewpoints to prevent cycles
            score -= 2.75 * float(visits)

            if score > best_score:
                best_score = score
                best_vp_id = vp_id
                best_has_target = has_target

        assert best_vp_id is not None
        # Never pop a STOP subgoal until the agent actually arrives at the goal viewpoint and emits STOP.
        # For UP/DOWN stair transitions, require an actual vertical transition or arrival at target.
        if subgoal.skill == SkillType.STOP:
            subgoal_done = False
        elif subgoal.skill in (SkillType.UP, SkillType.DOWN):
            chosen_cand = next(c for c in candidates if str(c["viewpoint_id"]) == best_vp_id)
            dy_chosen = float(chosen_cand.get("delta_y", 0.0))
            subgoal_done = (subgoal.skill == SkillType.UP and dy_chosen > 0.20) or (
                subgoal.skill == SkillType.DOWN and dy_chosen < -0.20
            )
        else:
            subgoal_done = True
        return NavDecision(
            action=best_vp_id,
            subgoal_completed=subgoal_done,
            note=f"hop_to_{best_vp_id}(score={best_score:.2f})",
        )
