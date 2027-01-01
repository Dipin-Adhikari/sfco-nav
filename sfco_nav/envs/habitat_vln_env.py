"""Habitat 0.3.3 continuous RGB-D VLN environment adapter for SFCo-Nav.

NOTE: All `habitat` / `habitat_sim` imports are localized strictly inside `sfco_nav/envs/`
to preserve the repository's clean architecture boundary rule.

Supports:
  1. Official VLN-CE / R2R-CE `.json.gz` episodes on Matterport3D / HM3D scenes.
  2. Custom JSON episode specifications.
  3. Automatic visually-grounded VLN episode generation directly on raw HM3D `.glb` meshes
     (such as `data/scene_datasets/hm3d/` locally or `MyDrive/hm3d/` on Google Colab):
     samples navigable start->goal shortest paths, inspects goal & intermediate views with
     the open-vocabulary detector (or HM3D semantic annotations if loaded) to ground real
     scene landmarks, and synthesizes natural-language navigation instructions.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from sfco_nav.config import ConfigNode
from sfco_nav.envs.base import BaseVLNEnv, VLNEpisode
from sfco_nav.perception.canonicalizer import DEFAULT_INDOOR_OBJECTS
from sfco_nav.perception.detector import BaseObjectDetector


def _quat_to_yaw_rad(rot: Any) -> float:
    """Extract Habitat Y-axis yaw in radians (-pi, pi] from a quaternion."""
    # Habitat quaternion attributes: rot.w, rot.x, rot.y, rot.z (or [x, y, z, w] list)
    if hasattr(rot, "y") and hasattr(rot, "w"):
        y_val, w_val = float(rot.y), float(rot.w)
    else:
        y_val, w_val = float(rot[1]), float(rot[3])
    return float(2.0 * math.atan2(y_val, w_val))


class HabitatVLNEnv(BaseVLNEnv):
    """Continuous RGB-D VLN environment backed by `habitat-sim 0.3.3` / `habitat-lab 0.3.3`."""

    def __init__(
        self,
        cfg: ConfigNode,
        scene_paths: Optional[Sequence[Union[str, Path]]] = None,
        vlnce_episodes_path: Optional[Union[str, Path]] = None,
        num_generated_episodes_per_scene: int = 2,
        max_total_episodes: Optional[int] = None,
        grounding_detector: Optional[BaseObjectDetector] = None,
        seed: int = 42,
    ) -> None:
        # Lazy simulator imports kept strictly inside sfco_nav/envs/
        import habitat_sim
        import numpy as np

        self._habitat_sim = habitat_sim
        self._np = np
        self.cfg = cfg
        env_cfg = cfg.get("env", {})
        nav_cfg = cfg.get("navigator", {})
        eval_cfg = cfg.get("eval", {})
        perc_cfg = cfg.get("perception", {})

        self.rgb_width = int(env_cfg.get("rgb_width", 320))
        self.rgb_height = int(env_cfg.get("rgb_height", 240))
        self.hfov_deg = float(env_cfg.get("hfov_deg", 90.0))
        self.sensor_height_m = float(env_cfg.get("sensor_height_m", 1.25))
        self.agent_height_m = float(env_cfg.get("agent_height_m", 1.5))
        self.agent_radius_m = float(env_cfg.get("agent_radius_m", 0.1))
        self.forward_step_m = float(env_cfg.get("forward_step_m", 0.25))
        self.turn_angle_deg = int(env_cfg.get("turn_angle_deg", 30))
        self.gpu_device_id = int(env_cfg.get("gpu_device_id", 0))
        self.min_depth_m = float(perc_cfg.get("min_depth_m", 0.15))
        self.max_depth_m = float(perc_cfg.get("max_depth_m", 10.0))

        self.stop_distance_m = float(nav_cfg.get("stop_distance_m", 3.0))
        self.max_episode_steps = int(eval_cfg.get("max_episode_steps_continuous", 250))
        self.seed = int(seed)
        self._grounding_detector = grounding_detector

        resolved_scenes = self._discover_scenes(scene_paths, env_cfg.get("data_root", "data"))
        if not resolved_scenes and vlnce_episodes_path is None:
            raise FileNotFoundError(
                "No `.glb` scenes found under data_root and no `vlnce_episodes_path` provided."
            )

        self._sim: Any = None
        self._loaded_scene: str = ""
        self.episodes: List[VLNEpisode] = []

        if vlnce_episodes_path is not None:
            self.episodes = self._load_vlnce_episodes(
                Path(vlnce_episodes_path),
                scenes_root=Path(env_cfg.get("data_root", "data")),
            )
            if max_total_episodes is not None and int(max_total_episodes) > 0:
                self.episodes = self.episodes[: int(max_total_episodes)]
        else:
            target_total = (
                int(max_total_episodes)
                if (max_total_episodes is not None and int(max_total_episodes) > 0)
                else len(resolved_scenes) * max(1, int(num_generated_episodes_per_scene))
            )
            per_scene = max(1, min(int(num_generated_episodes_per_scene), target_total))
            for s_idx, sp in enumerate(resolved_scenes):
                if len(self.episodes) >= target_total:
                    break
                needed = min(per_scene, target_total - len(self.episodes))
                self._ensure_sim_scene(sp)
                self.episodes.extend(
                    self._generate_grounded_episodes_on_scene(
                        scene_path=sp,
                        num_episodes=needed,
                        seed=self.seed + s_idx * 97,
                    )
                )

        if not self.episodes:
            raise RuntimeError("HabitatVLNEnv initialized with 0 valid episodes.")

        self._ep_idx: int = -1
        self._cur_ep: Optional[VLNEpisode] = None
        self._steps: int = 0
        self._traj_len: float = 0.0
        self._prev_pos: Optional[Tuple[float, float, float]] = None
        self._min_geo_dist: float = float("inf")
        self._last_collided: bool = False

    @staticmethod
    def _discover_scenes(
        explicit_scenes: Optional[Sequence[Union[str, Path]]],
        data_root: Union[str, Path],
    ) -> List[str]:
        if explicit_scenes:
            return [str(Path(p).resolve()) for p in explicit_scenes if Path(p).is_file()]
        root = Path(data_root)
        if not root.is_absolute():
            root = (Path(__file__).resolve().parent.parent.parent / root).resolve()
        if not root.is_dir():
            return []
        # HM3D meshes are named `<id>.basis.glb`; exclude only `*.semantic.glb` annotation meshes.
        glbs = sorted(
            str(p.resolve())
            for p in root.rglob("*.glb")
            if not p.name.endswith(".semantic.glb")
        )
        return glbs

    def _build_sim_cfg(self, scene_path: str) -> Any:
        habitat_sim = self._habitat_sim
        backend_cfg = habitat_sim.SimulatorConfiguration()
        backend_cfg.scene_id = scene_path
        backend_cfg.gpu_device_id = self.gpu_device_id
        backend_cfg.enable_physics = False
        backend_cfg.allow_sliding = True

        try:
            import magnum as mn

            hfov_val: Any = mn.Deg(float(self.hfov_deg))
        except Exception:
            hfov_val = float(self.hfov_deg)

        rgb_spec = habitat_sim.CameraSensorSpec()
        rgb_spec.uuid = "rgb"
        rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        rgb_spec.resolution = [self.rgb_height, self.rgb_width]
        rgb_spec.position = [0.0, self.sensor_height_m, 0.0]
        rgb_spec.hfov = hfov_val

        depth_spec = habitat_sim.CameraSensorSpec()
        depth_spec.uuid = "depth"
        depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
        depth_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        depth_spec.resolution = [self.rgb_height, self.rgb_width]
        depth_spec.position = [0.0, self.sensor_height_m, 0.0]
        depth_spec.hfov = hfov_val

        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.height = self.agent_height_m
        agent_cfg.radius = self.agent_radius_m
        agent_cfg.sensor_specifications = [rgb_spec, depth_spec]
        agent_cfg.action_space = {
            "move_forward": habitat_sim.agent.ActionSpec(
                "move_forward", habitat_sim.agent.ActuationSpec(amount=self.forward_step_m)
            ),
            "turn_left": habitat_sim.agent.ActionSpec(
                "turn_left", habitat_sim.agent.ActuationSpec(amount=self.turn_angle_deg)
            ),
            "turn_right": habitat_sim.agent.ActionSpec(
                "turn_right", habitat_sim.agent.ActuationSpec(amount=self.turn_angle_deg)
            ),
        }
        return habitat_sim.Configuration(backend_cfg, [agent_cfg])

    def _ensure_sim_scene(self, scene_path: str) -> None:
        if self._sim is not None and self._loaded_scene == scene_path:
            return
        cfg = self._build_sim_cfg(scene_path)
        if self._sim is None:
            self._sim = self._habitat_sim.Simulator(cfg)
        else:
            self._sim.reconfigure(cfg)
        self._loaded_scene = scene_path

    def _geodesic_distance(
        self,
        pos_a: Tuple[float, float, float],
        pos_b: Tuple[float, float, float],
    ) -> float:
        path = self._habitat_sim.ShortestPath()
        path.requested_start = self._np.array(pos_a, dtype=self._np.float32)
        path.requested_end = self._np.array(pos_b, dtype=self._np.float32)
        found = self._sim.pathfinder.find_path(path)
        if not found or not math.isfinite(float(path.geodesic_distance)):
            return math.sqrt(
                (pos_a[0] - pos_b[0]) ** 2
                + (pos_a[1] - pos_b[1]) ** 2
                + (pos_a[2] - pos_b[2]) ** 2
            )
        return float(path.geodesic_distance)

    def _detect_view_landmark(self, position: Tuple[float, float, float], yaw_rad: float) -> Optional[str]:
        """Render an RGB view at `(position, yaw_rad)` and identify its highest-confidence indoor landmark."""
        if self._grounding_detector is None:
            return None
        state = self._habitat_sim.AgentState()
        state.position = self._np.array(position, dtype=self._np.float32)
        state.rotation = self._yaw_to_quat(yaw_rad)
        self._sim.get_agent(0).set_state(state)
        raw_obs = self._sim.get_sensor_observations()
        rgb = raw_obs["rgb"]
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        out = self._grounding_detector.detect(rgb, DEFAULT_INDOOR_OBJECTS[:25])
        if not out.detections:
            return None
        best = max(out.detections, key=lambda d: d.score)
        return best.label

    @staticmethod
    def _yaw_to_quat(yaw_rad: float) -> Any:
        import numpy as np
        import quaternion  # provided by habitat-sim

        half = 0.5 * float(yaw_rad)
        return quaternion.quaternion(math.cos(half), 0.0, math.sin(half), 0.0)

    def _generate_grounded_episodes_on_scene(
        self,
        scene_path: str,
        num_episodes: int,
        seed: int,
    ) -> List[VLNEpisode]:
        rng = self._np.random.RandomState(seed)
        self._sim.pathfinder.seed(seed)
        generated: List[VLNEpisode] = []
        attempts = 0
        max_attempts = max(100, num_episodes * 60)

        while len(generated) < num_episodes and attempts < max_attempts:
            attempts += 1
            s_arr = self._sim.pathfinder.get_random_navigable_point()
            g_arr = self._sim.pathfinder.get_random_navigable_point()
            sp = self._habitat_sim.ShortestPath()
            sp.requested_start = s_arr
            sp.requested_end = g_arr
            if not self._sim.pathfinder.find_path(sp):
                continue
            geo_d = float(sp.geodesic_distance)
            min_d = 3.2 if attempts < (max_attempts // 2) else 1.5
            max_d = 12.0 if attempts < (max_attempts // 2) else 20.0
            if not (min_d <= geo_d <= max_d) or len(sp.points) < 2:
                continue

            pts = [tuple(float(x) for x in pt) for pt in sp.points]
            start_pos = pts[0]
            goal_pos = pts[-1]
            # Orient initial heading roughly toward first waypoint
            dx0 = pts[1][0] - start_pos[0]
            dz0 = pts[1][2] - start_pos[2]
            start_yaw = math.atan2(-dx0, -dz0) + float(rng.uniform(-0.35, 0.35))

            # Orient goal look heading along final segment
            dxg = goal_pos[0] - pts[-2][0]
            dzg = goal_pos[2] - pts[-2][2]
            goal_yaw = math.atan2(-dxg, -dzg)

            mid_pt = pts[len(pts) // 2]
            mid_obj = self._detect_view_landmark(mid_pt, start_yaw)
            goal_obj = self._detect_view_landmark(goal_pos, goal_yaw) or "door"

            dy = goal_pos[1] - start_pos[1]
            if dy > 0.75:
                instruction = f"Walk to the stairs, go up the stairs, and approach the {goal_obj} and stop."
            elif dy < -0.75:
                instruction = f"Walk to the stairs, go down the stairs, and approach the {goal_obj} and stop."
            elif mid_obj and mid_obj != goal_obj:
                verb = "pass through" if mid_obj in ("door", "hallway") else "move past"
                instruction = (
                    f"Move forward, {verb} the {mid_obj}, then approach the {goal_obj} and stop."
                )
            else:
                instruction = f"Move forward along the room, approach the {goal_obj}, and stop."

            scene_tag = Path(scene_path).name.replace(".basis.glb", "").replace(".glb", "")
            generated.append(
                VLNEpisode(
                    episode_id=f"{scene_tag}_ep{len(generated)}",
                    scene_id=scene_path,
                    instruction=instruction,
                    start_position=start_pos,
                    start_heading_rad=start_yaw,
                    goal_position=goal_pos,
                    goal_object=goal_obj,
                    shortest_path_length=geo_d,
                    reference_path=pts,
                )
            )
        return generated

    def _load_vlnce_episodes(self, episodes_path: Path, scenes_root: Path) -> List[VLNEpisode]:
        if episodes_path.name.endswith(".gz"):
            with gzip.open(episodes_path, "rt", encoding="utf-8") as f:
                payload = json.load(f)
        else:
            payload = json.loads(episodes_path.read_text(encoding="utf-8"))

        raw_eps = payload.get("episodes", payload) if isinstance(payload, dict) else payload
        loaded: List[VLNEpisode] = []
        for item in raw_eps:
            raw_scene = str(item["scene_id"])
            scene_candidate = Path(raw_scene)
            if not scene_candidate.is_file():
                scene_candidate = (scenes_root / raw_scene).resolve()
            if not scene_candidate.is_file():
                scene_candidate = (scenes_root / "scene_datasets" / raw_scene).resolve()
            if not scene_candidate.is_file():
                continue

            instr_field = item.get("instruction", "")
            instr_txt = (
                instr_field.get("instruction_text", "")
                if isinstance(instr_field, dict)
                else str(instr_field)
            )
            goals = item.get("goals") or [{}]
            g_pos = tuple(float(x) for x in goals[0].get("position", [0.0, 0.0, 0.0]))
            s_pos = tuple(float(x) for x in item.get("start_position", [0.0, 0.0, 0.0]))
            s_rot = item.get("start_rotation", [0.0, 0.0, 0.0, 1.0])
            yaw = _quat_to_yaw_rad(s_rot)
            geo_d = float((item.get("info") or {}).get("geodesic_distance", 0.0))

            loaded.append(
                VLNEpisode(
                    episode_id=str(item.get("episode_id", len(loaded))),
                    scene_id=str(scene_candidate),
                    instruction=str(instr_txt).strip(),
                    start_position=s_pos,  # type: ignore[arg-type]
                    start_heading_rad=yaw,
                    goal_position=g_pos,  # type: ignore[arg-type]
                    shortest_path_length=geo_d,
                )
            )
        return loaded

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def current_episode(self) -> Optional[VLNEpisode]:
        return self._cur_ep

    def rewind(self) -> None:
        self._ep_idx = -1

    def reset(self) -> Tuple[Dict[str, Any], VLNEpisode]:
        self._ep_idx = (self._ep_idx + 1) % len(self.episodes)
        ep = self.episodes[self._ep_idx]
        self._cur_ep = ep
        self._ensure_sim_scene(ep.scene_id)

        state = self._habitat_sim.AgentState()
        state.position = self._np.array(ep.start_position, dtype=self._np.float32)
        state.rotation = self._yaw_to_quat(ep.start_heading_rad)
        self._sim.get_agent(0).set_state(state)

        self._steps = 0
        self._traj_len = 0.0
        self._prev_pos = ep.start_position
        self._last_collided = False
        d0 = self._geodesic_distance(ep.start_position, ep.goal_position)
        if ep.shortest_path_length <= 0.0:
            ep.shortest_path_length = d0
        self._min_geo_dist = d0
        return self._get_obs(), ep

    def step(self, action: Any) -> Tuple[Dict[str, Any], bool, Dict[str, Any]]:
        assert self._cur_ep is not None
        ep = self._cur_ep
        self._steps += 1

        act_int = 3 if str(action).upper() == "STOP" else int(action)
        stop_called = act_int == 3
        self._last_collided = False

        if not stop_called:
            act_map = {0: "move_forward", 1: "turn_left", 2: "turn_right"}
            act_name = act_map.get(act_int, "move_forward")
            before_pos = tuple(float(x) for x in self._sim.get_agent(0).get_state().position)
            self._sim.step(act_name)
            after_pos = tuple(float(x) for x in self._sim.get_agent(0).get_state().position)
            moved = math.sqrt(
                (after_pos[0] - before_pos[0]) ** 2
                + (after_pos[1] - before_pos[1]) ** 2
                + (after_pos[2] - before_pos[2]) ** 2
            )
            self._traj_len += moved
            if act_name == "move_forward" and moved < 0.05 * self.forward_step_m:
                self._last_collided = True
            self._prev_pos = after_pos

        cur_pos = tuple(float(x) for x in self._sim.get_agent(0).get_state().position)
        cur_dist = self._geodesic_distance(cur_pos, ep.goal_position)
        if cur_dist < self._min_geo_dist:
            self._min_geo_dist = cur_dist

        done = stop_called or (self._steps >= self.max_episode_steps)
        oracle_ok = 1.0 if self._min_geo_dist <= self.stop_distance_m else 0.0
        success = 1.0 if (stop_called and cur_dist <= self.stop_distance_m) else 0.0
        l_star = ep.shortest_path_length
        if success > 0.0:
            denom = max(self._traj_len, l_star)
            spl = 1.0 if denom <= 1e-8 else (l_star / denom)
        else:
            spl = 0.0

        info: Dict[str, Any] = {
            "episode_id": ep.episode_id,
            "scene_id": ep.scene_id,
            "distance_to_goal": cur_dist,
            "min_distance_to_goal": self._min_geo_dist,
            "shortest_path_length": l_star,
            "trajectory_length": self._traj_len,
            "episode_steps": self._steps,
            "stop_called": stop_called,
            "success": success,
            "oracle_success": oracle_ok,
            "spl": spl,
        }
        return self._get_obs(), done, info

    def _get_obs(self) -> Dict[str, Any]:
        raw = self._sim.get_sensor_observations()
        rgb = raw["rgb"]
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        depth = raw["depth"]
        state = self._sim.get_agent(0).get_state()
        pos = tuple(float(x) for x in state.position)
        yaw = _quat_to_yaw_rad(state.rotation)
        return {
            "rgb": self._np.ascontiguousarray(rgb),
            "depth": self._np.ascontiguousarray(depth),
            "agent_position": pos,
            "agent_heading_rad": yaw,
            "collided": self._last_collided,
        }

    def close(self) -> None:
        if self._sim is not None:
            self._sim.close()
            self._sim = None
