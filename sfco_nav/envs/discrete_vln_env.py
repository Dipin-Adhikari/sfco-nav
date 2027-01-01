"""Discrete Matterport3D connectivity-graph VLN environment for R2R and REVERIE benchmarks.

Supports:
  1. Official R2R (`R2R_val_unseen.json`) and REVERIE (`REVERIE_val_unseen.json`) episode JSONs
     paired with Matterport3D `connectivity/<scan>_connectivity.json` graphs.
  2. Live viewpoint RGB(-D) image loading for Grounding-DINO perception OR precomputed per-viewpoint
     object detections JSON.
  3. Built-in synthetic indoor multi-room R2R/REVERIE benchmark generator (`from_synthetic_suite`)
     for fast offline verification and ablation testing without Matterport3D downloads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from sfco_nav.envs.base import BaseVLNEnv, VLNEpisode
from sfco_nav.perception.detector import RawDetection
from sfco_nav.types import ObjectNode


@dataclass
class ViewpointNode:
    """Single navigable panorama node in a discrete VLN connectivity graph."""

    viewpoint_id: str
    position: Tuple[float, float, float]  # (x, y_up, z) in meters
    neighbors: List[str] = field(default_factory=list)
    objects: List[str] = field(default_factory=list)
    object_distances: Dict[str, float] = field(default_factory=dict)
    image_path: Optional[str] = None


class ConnectivityGraph:
    """Weighted 3D topological navigation graph with exact Dijkstra geodesic distances."""

    def __init__(self, scan_id: str, nodes: Dict[str, ViewpointNode]) -> None:
        self.scan_id = scan_id
        self.nodes = nodes
        self._dist_cache: Dict[str, Dict[str, float]] = {}

    @staticmethod
    def euclidean_3d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    def shortest_distance(self, src_vp: str, dst_vp: str) -> float:
        if src_vp == dst_vp:
            return 0.0
        if src_vp not in self.nodes or dst_vp not in self.nodes:
            return float("inf")
        if src_vp not in self._dist_cache:
            self._dist_cache[src_vp] = self._dijkstra(src_vp)
        return self._dist_cache[src_vp].get(dst_vp, float("inf"))

    def _dijkstra(self, src_vp: str) -> Dict[str, float]:
        dists: Dict[str, float] = {src_vp: 0.0}
        pq: List[Tuple[float, str]] = [(0.0, src_vp)]
        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dists.get(u, float("inf")):
                continue
            pos_u = self.nodes[u].position
            for v in self.nodes[u].neighbors:
                if v not in self.nodes:
                    continue
                w = self.euclidean_3d(pos_u, self.nodes[v].position)
                nd = d_u + w
                if nd < dists.get(v, float("inf")):
                    dists[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dists

    @classmethod
    def from_mp3d_json(
        cls,
        scan_id: str,
        connectivity_json_path: Union[str, Path],
        viewpoint_objects: Optional[Dict[str, List[str]]] = None,
        images_dir: Optional[Union[str, Path]] = None,
    ) -> "ConnectivityGraph":
        """Load a standard Matterport3D `<scan>_connectivity.json` file."""
        raw = json.loads(Path(connectivity_json_path).read_text(encoding="utf-8"))
        included = [item for item in raw if item.get("included", True)]
        id_by_idx = [str(item["image_id"]) for item in raw]

        nodes: Dict[str, ViewpointNode] = {}
        for item in included:
            vp_id = str(item["image_id"])
            pose = item["pose"]
            # MP3D 4x4 row-major pose has Z-up: translation is (pose[3], pose[7], pose[11]).
            # Convert to (X, Y_up=Z_mp3d, Z=-Y_mp3d) so elevation delta_y is vertical height.
            pos = (float(pose[3]), float(pose[11]), -float(pose[7]))
            unobstructed = item.get("unobstructed", [])
            neighbors = [
                id_by_idx[idx]
                for idx, ok in enumerate(unobstructed)
                if ok and idx < len(id_by_idx) and id_by_idx[idx] != vp_id
            ]
            objs = list((viewpoint_objects or {}).get(vp_id, []))
            img_path: Optional[str] = None
            if images_dir is not None:
                cand_jpg = Path(images_dir) / scan_id / f"{vp_id}.jpg"
                if cand_jpg.is_file():
                    img_path = str(cand_jpg)
            nodes[vp_id] = ViewpointNode(
                viewpoint_id=vp_id,
                position=pos,
                neighbors=neighbors,
                objects=objs,
                image_path=img_path,
            )
        return cls(scan_id=scan_id, nodes=nodes)


class DiscreteVLNEnv(BaseVLNEnv):
    """Discrete viewpoint navigation environment for R2R and REVERIE evaluation."""

    def __init__(
        self,
        graphs: Dict[str, ConnectivityGraph],
        episodes: Sequence[VLNEpisode],
        stop_distance_m: float = 3.0,
        max_episode_steps: int = 15,
    ) -> None:
        self.graphs = graphs
        self.episodes: List[VLNEpisode] = list(episodes)
        self.stop_distance_m = float(stop_distance_m)
        self.max_episode_steps = int(max_episode_steps)

        self._ep_cursor: int = -1
        self._cur_ep: Optional[VLNEpisode] = None
        self._cur_vp: str = ""
        self._cur_heading_rad: float = 0.0
        self._steps: int = 0
        self._traj_len: float = 0.0
        self._min_geo_dist: float = float("inf")

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def current_episode(self) -> Optional[VLNEpisode]:
        return self._cur_ep

    def rewind(self) -> None:
        self._ep_cursor = -1

    def reset(self) -> Tuple[Dict[str, Any], VLNEpisode]:
        if not self.episodes:
            raise RuntimeError("DiscreteVLNEnv has 0 episodes.")
        self._ep_cursor = (self._ep_cursor + 1) % len(self.episodes)
        ep = self.episodes[self._ep_cursor]
        self._cur_ep = ep
        self._cur_vp = ep.start_viewpoint
        self._cur_heading_rad = ep.start_heading_rad
        self._steps = 0
        self._traj_len = 0.0

        graph = self.graphs[ep.scene_id]
        d0 = graph.shortest_distance(self._cur_vp, ep.goal_viewpoint)
        self._min_geo_dist = d0
        return self._build_obs(), ep

    def step(self, action: Any) -> Tuple[Dict[str, Any], bool, Dict[str, Any]]:
        assert self._cur_ep is not None
        ep = self._cur_ep
        graph = self.graphs[ep.scene_id]
        self._steps += 1

        act_str = str(action).strip()
        stop_called = act_str.upper() == "STOP" or action == 3

        if not stop_called and act_str in graph.nodes[self._cur_vp].neighbors:
            prev_pos = graph.nodes[self._cur_vp].position
            next_pos = graph.nodes[act_str].position
            step_dist = graph.euclidean_3d(prev_pos, next_pos)
            self._traj_len += step_dist
            dx = next_pos[0] - prev_pos[0]
            dz = next_pos[2] - prev_pos[2]
            if abs(dx) > 1e-6 or abs(dz) > 1e-6:
                self._cur_heading_rad = math.atan2(-dx, -dz)
            self._cur_vp = act_str

        cur_dist = graph.shortest_distance(self._cur_vp, ep.goal_viewpoint)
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
            "viewpoint_id": self._cur_vp,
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
        return self._build_obs(), done, info

    def _build_obs(self) -> Dict[str, Any]:
        assert self._cur_ep is not None
        graph = self.graphs[self._cur_ep.scene_id]
        vp_node = graph.nodes[self._cur_vp]

        rgb_img = None
        if vp_node.image_path is not None:
            try:
                from PIL import Image

                rgb_img = Image.open(vp_node.image_path).convert("RGB")
            except Exception:
                rgb_img = None

        pre_dets: List[RawDetection] = []
        pre_nodes: List[ObjectNode] = []
        for idx, lbl in enumerate(vp_node.objects):
            d_m = float(vp_node.object_distances.get(lbl, 1.8))
            bearing = 0.15 * float(idx - (len(vp_node.objects) // 2))
            x_r = d_m * math.sin(bearing)
            z_f = d_m * math.cos(bearing)
            pre_dets.append(RawDetection(label=lbl, score=0.90, bbox_xyxy=(80.0, 60.0, 240.0, 180.0)))
            pre_nodes.append(
                ObjectNode(
                    node_id="",
                    label=lbl,
                    canonical_label="",
                    rel_pos_3d=(x_r, 0.0, z_f),
                    distance=d_m,
                    bearing_rad=bearing,
                    confidence=0.90,
                    last_seen_t=self._steps,
                )
            )

        candidates: List[Dict[str, Any]] = []
        cur_pos = vp_node.position
        for nb_id in vp_node.neighbors:
            if nb_id not in graph.nodes:
                continue
            nb_node = graph.nodes[nb_id]
            nb_pos = nb_node.position
            dist_m = graph.euclidean_3d(cur_pos, nb_pos)
            dy = nb_pos[1] - cur_pos[1]
            horiz = max(1e-6, math.hypot(nb_pos[0] - cur_pos[0], nb_pos[2] - cur_pos[2]))
            elev_rad = math.atan2(dy, horiz)
            candidates.append(
                {
                    "viewpoint_id": nb_id,
                    "distance_m": dist_m,
                    "delta_y": dy,
                    "rel_elevation_rad": elev_rad,
                    "objects": list(nb_node.objects),
                }
            )

        obs: Dict[str, Any] = {
            "rgb": rgb_img,
            "depth": None,
            "viewpoint_id": self._cur_vp,
            "agent_position": cur_pos,
            "agent_heading_rad": self._cur_heading_rad,
            "candidates": candidates,
        }
        # When no raw RGB file exists on disk, expose viewpoint detections directly
        if rgb_img is None:
            obs["precomputed_detections"] = pre_dets
            obs["precomputed_nodes"] = pre_nodes
        return obs

    @classmethod
    def from_r2r_or_reverie_json(
        cls,
        dataset_json_path: Union[str, Path],
        connectivity_dir: Union[str, Path],
        viewpoint_objects_json: Optional[Union[str, Path]] = None,
        images_dir: Optional[Union[str, Path]] = None,
        max_episodes: Optional[int] = None,
        stop_distance_m: float = 3.0,
        max_episode_steps: int = 15,
    ) -> "DiscreteVLNEnv":
        """Load R2R or REVERIE JSON dataset + Matterport3D connectivity graphs."""
        raw_items = json.loads(Path(dataset_json_path).read_text(encoding="utf-8"))
        vp_objs_all: Dict[str, Dict[str, List[str]]] = {}
        if viewpoint_objects_json is not None and Path(viewpoint_objects_json).is_file():
            vp_objs_all = json.loads(Path(viewpoint_objects_json).read_text(encoding="utf-8"))

        graphs: Dict[str, ConnectivityGraph] = {}
        episodes: List[VLNEpisode] = []
        conn_dir = Path(connectivity_dir)

        for item in raw_items:
            scan_id = str(item["scan"])
            if scan_id not in graphs:
                conn_file = conn_dir / f"{scan_id}_connectivity.json"
                if not conn_file.is_file():
                    continue
                graphs[scan_id] = ConnectivityGraph.from_mp3d_json(
                    scan_id=scan_id,
                    connectivity_json_path=conn_file,
                    viewpoint_objects=vp_objs_all.get(scan_id),
                    images_dir=images_dir,
                )

            graph = graphs[scan_id]
            path = [str(vp) for vp in item.get("path", [])]
            if not path or path[0] not in graph.nodes or path[-1] not in graph.nodes:
                continue

            # Shortest geodesic distance along connectivity graph
            l_star = graph.shortest_distance(path[0], path[-1])
            instructions = item.get("instructions") or []
            if isinstance(instructions, str):
                instructions = [instructions]
            goal_obj = str(item.get("objId", item.get("object_name", "")))
            base_id = str(item.get("path_id", item.get("id", len(episodes))))

            for idx, instr_text in enumerate(instructions):
                episodes.append(
                    VLNEpisode(
                        episode_id=f"{base_id}_{idx}",
                        scene_id=scan_id,
                        instruction=str(instr_text).strip(),
                        start_position=graph.nodes[path[0]].position,
                        start_heading_rad=float(item.get("heading", 0.0)),
                        goal_position=graph.nodes[path[-1]].position,
                        goal_object=goal_obj,
                        shortest_path_length=l_star,
                        start_viewpoint=path[0],
                        goal_viewpoint=path[-1],
                        reference_path=path,
                    )
                )
                if max_episodes is not None and len(episodes) >= int(max_episodes):
                    break
            if max_episodes is not None and len(episodes) >= int(max_episodes):
                break

        return cls(
            graphs=graphs,
            episodes=episodes,
            stop_distance_m=stop_distance_m,
            max_episode_steps=max_episode_steps,
        )

    @classmethod
    def from_synthetic_suite(
        cls,
        stop_distance_m: float = 3.0,
        max_episode_steps: int = 12,
    ) -> "DiscreteVLNEnv":
        """Create a realistic multi-room indoor benchmark suite (modeled on Fig. 1, Fig. 3, and Fig. 5)."""
        nodes = {
            "vp_bedroom_start": ViewpointNode(
                viewpoint_id="vp_bedroom_start",
                position=(0.0, 0.0, 0.0),
                neighbors=["vp_bed_side", "vp_closet"],
                objects=["chair", "counter", "pillow"],
            ),
            "vp_closet": ViewpointNode(
                viewpoint_id="vp_closet",
                position=(-2.5, 0.0, 0.5),
                neighbors=["vp_bedroom_start"],
                objects=["wardrobe", "mirror"],
            ),
            "vp_bed_side": ViewpointNode(
                viewpoint_id="vp_bed_side",
                position=(0.0, 0.0, -2.5),
                neighbors=["vp_bedroom_start", "vp_bedroom_door"],
                objects=["bed", "pillow", "nightstand", "lamp", "window"],
            ),
            "vp_bedroom_door": ViewpointNode(
                viewpoint_id="vp_bedroom_door",
                position=(0.0, 0.0, -5.0),
                neighbors=["vp_bed_side", "vp_living_entry", "vp_stairs_top"],
                objects=["door", "pillow", "sofa", "lamp"],
            ),
            "vp_living_entry": ViewpointNode(
                viewpoint_id="vp_living_entry",
                position=(2.5, 0.0, -5.5),
                neighbors=["vp_bedroom_door", "vp_dining_table"],
                objects=["sofa", "pillow", "lamp", "desk", "tv"],
            ),
            "vp_dining_table": ViewpointNode(
                viewpoint_id="vp_dining_table",
                position=(5.0, 0.0, -6.0),
                neighbors=["vp_living_entry"],
                objects=["table", "chair", "armchair", "tv", "desk"],
                object_distances={"table": 1.2},
            ),
            "vp_stairs_top": ViewpointNode(
                viewpoint_id="vp_stairs_top",
                position=(-2.5, 0.0, -5.5),
                neighbors=["vp_bedroom_door", "vp_stairs_bottom"],
                objects=["stairs", "railing", "picture"],
            ),
            "vp_stairs_bottom": ViewpointNode(
                viewpoint_id="vp_stairs_bottom",
                position=(-2.5, -2.5, -8.0),
                neighbors=["vp_stairs_top", "vp_laundry_door"],
                objects=["stairs", "railing", "hallway", "door"],
            ),
            "vp_laundry_door": ViewpointNode(
                viewpoint_id="vp_laundry_door",
                position=(-2.5, -2.5, -10.5),
                neighbors=["vp_stairs_bottom", "vp_laundry_sink"],
                objects=["door", "hallway", "washing machine", "sink"],
            ),
            "vp_laundry_sink": ViewpointNode(
                viewpoint_id="vp_laundry_sink",
                position=(-2.5, -2.5, -12.5),
                neighbors=["vp_laundry_door"],
                objects=["sink", "washing machine", "cabinet", "mirror"],
                object_distances={"sink": 1.0},
            ),
        }
        graph = ConnectivityGraph(scan_id="hotel_suite_01", nodes=nodes)

        ep1_l = graph.shortest_distance("vp_bedroom_start", "vp_dining_table")
        ep2_l = graph.shortest_distance("vp_bedroom_door", "vp_laundry_sink")
        ep3_l = graph.shortest_distance("vp_laundry_sink", "vp_bed_side")

        episodes = [
            VLNEpisode(
                episode_id="suite_fig1",
                scene_id="hotel_suite_01",
                instruction="Move forward, pass the bed, and exit this room through the door. Reach the round table and stop.",
                start_position=nodes["vp_bedroom_start"].position,
                goal_position=nodes["vp_dining_table"].position,
                goal_object="round table",
                shortest_path_length=ep1_l,
                start_viewpoint="vp_bedroom_start",
                goal_viewpoint="vp_dining_table",
                reference_path=["vp_bedroom_start", "vp_bed_side", "vp_bedroom_door", "vp_living_entry", "vp_dining_table"],
            ),
            VLNEpisode(
                episode_id="laundry_fig3",
                scene_id="hotel_suite_01",
                instruction="Walk to the stairs and go down the stairs. Walk forward through the door and stop at the sink.",
                start_position=nodes["vp_bedroom_door"].position,
                goal_position=nodes["vp_laundry_sink"].position,
                goal_object="sink",
                shortest_path_length=ep2_l,
                start_viewpoint="vp_bedroom_door",
                goal_viewpoint="vp_laundry_sink",
                reference_path=["vp_bedroom_door", "vp_stairs_top", "vp_stairs_bottom", "vp_laundry_door", "vp_laundry_sink"],
            ),
            VLNEpisode(
                episode_id="upstairs_bedroom",
                scene_id="hotel_suite_01",
                instruction="Exit through the door, climb up the stairs, pass through the door and stop near the bed.",
                start_position=nodes["vp_laundry_sink"].position,
                goal_position=nodes["vp_bed_side"].position,
                goal_object="bed",
                shortest_path_length=ep3_l,
                start_viewpoint="vp_laundry_sink",
                goal_viewpoint="vp_bed_side",
                reference_path=["vp_laundry_sink", "vp_laundry_door", "vp_stairs_bottom", "vp_stairs_top", "vp_bedroom_door", "vp_bed_side"],
            ),
        ]
        return cls(
            graphs={"hotel_suite_01": graph},
            episodes=episodes,
            stop_distance_m=stop_distance_m,
            max_episode_steps=max_episode_steps,
        )
