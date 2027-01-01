"""Dynamic Perceived Object Graph G_t^p and cumulative G_{1:t}^p (Section IV-C.1 & Fig. 3-4).

Constructs:
  1. Per-step star-topology graph G_t^p = (V_t, E_t) connecting agent reference node
     v_timestep to each observed object node v_j with relative (distance, bearing).
  2. Persistent multi-step object memory with 3D spatial deduplication (e.g., 'stairs_1', 'door_2')
     and object-object spatial/co-occurrence adjacency formatted for Policy Analyzer prompts.
  3. Time-indexed canonical object sets G_{1:t}^p for Attributed Graph Alignment (Algorithm 1).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from sfco_nav.perception.canonicalizer import LabelCanonicalizer
from sfco_nav.perception.detector import RawDetection
from sfco_nav.perception.projection import (
    agent_to_world_3d,
    extract_robust_bbox_depth,
    project_bbox_to_3d,
    world_to_agent_relative,
)
from sfco_nav.types import ObjectNode, PerceivedTimeSlice


class PerceivedObjectGraph:
    """Real-time dynamic attributed object graph maintained by the Fast Reactive Navigator."""

    def __init__(
        self,
        canonicalizer: Optional[LabelCanonicalizer] = None,
        hfov_deg: float = 90.0,
        min_depth_m: float = 0.15,
        max_depth_m: float = 10.0,
        merge_radius_m: float = 0.85,
        adjacency_radius_m: float = 3.0,
    ) -> None:
        self.canonicalizer = canonicalizer or LabelCanonicalizer()
        self.hfov_deg = float(hfov_deg)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.merge_radius_m = float(merge_radius_m)
        self.adjacency_radius_m = float(adjacency_radius_m)

        self.slices: Dict[int, PerceivedTimeSlice] = {}
        self.persistent_nodes: Dict[str, ObjectNode] = {}
        self.co_occurrence_adj: Dict[str, Set[str]] = {}
        self._label_counters: Dict[str, int] = {}
        self.latest_timestep: int = 0

    def reset(self) -> None:
        self.slices.clear()
        self.persistent_nodes.clear()
        self.co_occurrence_adj.clear()
        self._label_counters.clear()
        self.latest_timestep = 0

    def update_from_detections(
        self,
        timestep: int,
        detections: Sequence[RawDetection],
        depth_image: Optional[Any] = None,
        image_width: int = 320,
        image_height: int = 240,
        agent_position: Optional[Tuple[float, float, float]] = None,
        agent_heading_rad: Optional[float] = None,
        precomputed_nodes: Optional[Sequence[ObjectNode]] = None,
    ) -> PerceivedTimeSlice:
        """Build G_t^p from current detections + RGB-D depth (or precomputed 3D nodes)."""
        self.latest_timestep = int(timestep)
        slice_objects: Dict[str, ObjectNode] = {}
        star_edges: Dict[str, Tuple[float, float]] = {}

        candidate_nodes: List[ObjectNode] = []
        if precomputed_nodes is not None:
            for node in precomputed_nodes:
                canon = node.canonical_label or self.canonicalizer.canonicalize(node.label)
                if not canon:
                    continue
                node.canonical_label = canon
                node.last_seen_t = int(timestep)
                if (
                    node.world_pos_3d is None
                    and agent_position is not None
                    and agent_heading_rad is not None
                ):
                    node.world_pos_3d = agent_to_world_3d(
                        node.rel_pos_3d, agent_position, agent_heading_rad
                    )
                candidate_nodes.append(node)
        else:
            for det in detections:
                canon = self.canonicalizer.canonicalize(det.label)
                if not canon:
                    continue

                depth_m: Optional[float] = None
                if depth_image is not None:
                    depth_m = extract_robust_bbox_depth(
                        depth_image,
                        det.bbox_xyxy,
                        min_depth_m=self.min_depth_m,
                        max_depth_m=self.max_depth_m,
                    )
                if depth_m is None:
                    # Fallback depth heuristic from vertical bbox size when depth is missing/occluded
                    bh = max(1.0, float(det.bbox_xyxy[3] - det.bbox_xyxy[1]))
                    depth_m = max(0.75, min(6.0, 0.65 * float(image_height) / bh))

                rel_pos, dist_m, bearing_rad, elev_rad = project_bbox_to_3d(
                    bbox_xyxy=det.bbox_xyxy,
                    depth_m=depth_m,
                    image_width=image_width,
                    image_height=image_height,
                    hfov_deg=self.hfov_deg,
                )
                world_pos: Optional[Tuple[float, float, float]] = None
                if agent_position is not None and agent_heading_rad is not None:
                    world_pos = agent_to_world_3d(rel_pos, agent_position, agent_heading_rad)

                candidate_nodes.append(
                    ObjectNode(
                        node_id="",
                        label=det.label,
                        canonical_label=canon,
                        rel_pos_3d=rel_pos,
                        distance=dist_m,
                        bearing_rad=bearing_rad,
                        confidence=det.score,
                        last_seen_t=int(timestep),
                        bbox_xyxy=det.bbox_xyxy,
                        world_pos_3d=world_pos,
                        elevation_rad=elev_rad,
                    )
                )

        # Deduplicate / merge into persistent instance IDs (e.g., 'stairs_1', 'door_1')
        for node in candidate_nodes:
            node_id = self._resolve_or_register_instance(node)
            # Keep closest / highest-confidence observation if same instance detected twice in one frame
            existing_in_slice = slice_objects.get(node_id)
            if existing_in_slice is None or node.confidence > existing_in_slice.confidence:
                slice_objects[node_id] = self.persistent_nodes[node_id]
                star_edges[node_id] = (node.distance, node.bearing_rad)

        # Update co-occurrence & 3D spatial adjacency for Policy Analyzer prompt formatting
        slice_ids = list(slice_objects.keys())
        for i_idx, nid_a in enumerate(slice_ids):
            self.co_occurrence_adj.setdefault(nid_a, set())
            for nid_b in slice_ids[i_idx + 1 :]:
                self.co_occurrence_adj.setdefault(nid_b, set())
                self.co_occurrence_adj[nid_a].add(nid_b)
                self.co_occurrence_adj[nid_b].add(nid_a)

        self._update_spatial_adjacency()

        time_slice = PerceivedTimeSlice(
            timestep=int(timestep),
            objects=slice_objects,
            star_edges=star_edges,
            agent_position=agent_position,
            agent_heading_rad=agent_heading_rad,
        )
        self.slices[int(timestep)] = time_slice
        return time_slice

    def _resolve_or_register_instance(self, node: ObjectNode) -> str:
        """Match a detection to an existing 3D persistent node or allocate `<label>_<k>`."""
        if node.node_id and node.node_id in self.persistent_nodes:
            existing = self.persistent_nodes[node.node_id]
            self._refresh_node(existing, node)
            return node.node_id

        best_id: Optional[str] = None
        best_dist = self.merge_radius_m

        if node.world_pos_3d is not None:
            wx, wy, wz = node.world_pos_3d
            for nid, pnode in self.persistent_nodes.items():
                if pnode.canonical_label != node.canonical_label or pnode.world_pos_3d is None:
                    continue
                px, py, pz = pnode.world_pos_3d
                d3 = math.sqrt((wx - px) ** 2 + (wy - py) ** 2 + (wz - pz) ** 2)
                if d3 <= best_dist:
                    best_dist = d3
                    best_id = nid
        else:
            # Pose-free fallback: merge same-step or immediately previous-step detections with similar ego coords
            rx, ry, rz = node.rel_pos_3d
            for nid, pnode in self.persistent_nodes.items():
                if pnode.canonical_label != node.canonical_label:
                    continue
                if abs(node.last_seen_t - pnode.last_seen_t) > 1:
                    continue
                px, py, pz = pnode.rel_pos_3d
                d3 = math.sqrt((rx - px) ** 2 + (ry - py) ** 2 + (rz - pz) ** 2)
                if d3 <= best_dist:
                    best_dist = d3
                    best_id = nid

        if best_id is not None:
            self._refresh_node(self.persistent_nodes[best_id], node)
            node.node_id = best_id
            return best_id

        base = node.canonical_label.replace(" ", "_")
        idx = self._label_counters.get(base, 0) + 1
        self._label_counters[base] = idx
        new_id = f"{base}_{idx}"
        node.node_id = new_id
        self.persistent_nodes[new_id] = node
        self.co_occurrence_adj.setdefault(new_id, set())
        return new_id

    @staticmethod
    def _refresh_node(target: ObjectNode, obs: ObjectNode) -> None:
        target.rel_pos_3d = obs.rel_pos_3d
        target.distance = obs.distance
        target.bearing_rad = obs.bearing_rad
        target.elevation_rad = obs.elevation_rad
        target.bbox_xyxy = obs.bbox_xyxy
        target.last_seen_t = obs.last_seen_t
        target.confidence = max(target.confidence, obs.confidence)
        if obs.world_pos_3d is not None:
            if target.world_pos_3d is None:
                target.world_pos_3d = obs.world_pos_3d
            else:
                # Exponential moving average stabilizes noisy single-frame depth projections
                alpha = 0.4
                tx, ty, tz = target.world_pos_3d
                ox, oy, oz = obs.world_pos_3d
                target.world_pos_3d = (
                    (1.0 - alpha) * tx + alpha * ox,
                    (1.0 - alpha) * ty + alpha * oy,
                    (1.0 - alpha) * tz + alpha * oz,
                )

    def _update_spatial_adjacency(self) -> None:
        ids = list(self.persistent_nodes.keys())
        for i_idx, nid_a in enumerate(ids):
            wa = self.persistent_nodes[nid_a].world_pos_3d
            if wa is None:
                continue
            for nid_b in ids[i_idx + 1 :]:
                wb = self.persistent_nodes[nid_b].world_pos_3d
                if wb is None:
                    continue
                d3 = math.sqrt(
                    (wa[0] - wb[0]) ** 2 + (wa[1] - wb[1]) ** 2 + (wa[2] - wb[2]) ** 2
                )
                if d3 <= self.adjacency_radius_m:
                    self.co_occurrence_adj.setdefault(nid_a, set()).add(nid_b)
                    self.co_occurrence_adj.setdefault(nid_b, set()).add(nid_a)

    def current_slice(self) -> Optional[PerceivedTimeSlice]:
        return self.slices.get(self.latest_timestep)

    def get_perceived_by_time(self, start_t: int = 1, end_t: Optional[int] = None) -> Dict[int, Set[str]]:
        """Return re-indexed time -> canonical object set mapping for Algorithm 1.

        Re-indexes [start_t .. end_t] to [0 .. k-1] so it aligns directly with
        the imagined subgoal chain indices [0 .. N-1] anchored at `start_t`.
        """
        max_t = self.latest_timestep if end_t is None else int(end_t)
        out: Dict[int, Set[str]] = {}
        ordered_ts = [t for t in sorted(self.slices.keys()) if int(start_t) <= t <= max_t]
        for rel_idx, t in enumerate(ordered_ts):
            out[rel_idx] = set(self.slices[t].canonical_labels)
        return out

    def to_adjacency_prompt(self, max_objects: int = 20) -> str:
        """Format G_{1:t}^p as the adjacency list shown in Fig. 3 for the Policy Analyzer.

        Example output:
            'stairs_1': [table, plant] (dist=1.8m, bearing=-12deg, seen=now)
            'door_1': [toilet, sink, vase] (dist=2.4m, bearing=+25deg, seen=t-1)
        """
        if not self.persistent_nodes:
            return "(empty - no objects observed yet)"

        cur_slice = self.current_slice()
        cur_pos = cur_slice.agent_position if cur_slice else None
        cur_yaw = cur_slice.agent_heading_rad if cur_slice else None

        # Prioritize most recently seen and closest objects
        ranked = sorted(
            self.persistent_nodes.values(),
            key=lambda n: (-n.last_seen_t, n.distance),
        )[: max(1, int(max_objects))]

        lines: List[str] = []
        for node in ranked:
            neighbors_ids = sorted(self.co_occurrence_adj.get(node.node_id, set()))
            neighbor_labels: List[str] = []
            for nb_id in neighbors_ids:
                nb_node = self.persistent_nodes.get(nb_id)
                if nb_node and nb_node.canonical_label not in neighbor_labels:
                    neighbor_labels.append(nb_node.canonical_label)

            dist_m = node.distance
            bearing_deg = math.degrees(node.bearing_rad)
            if (
                node.last_seen_t != self.latest_timestep
                and node.world_pos_3d is not None
                and cur_pos is not None
                and cur_yaw is not None
            ):
                _, dist_m, b_rad, _ = world_to_agent_relative(node.world_pos_3d, cur_pos, cur_yaw)
                bearing_deg = math.degrees(b_rad)

            recency = "now" if node.last_seen_t == self.latest_timestep else f"t-{self.latest_timestep - node.last_seen_t}"
            nb_str = ", ".join(neighbor_labels[:6])
            lines.append(
                f"'{node.node_id}': [{nb_str}] (dist={dist_m:.2f}m, bearing={bearing_deg:+.0f}deg, seen={recency})"
            )
        return "\n".join(lines)

    def find_target_node(
        self,
        target_label: str,
        allow_memory: bool = True,
        agent_position: Optional[Tuple[float, float, float]] = None,
        agent_heading_rad: Optional[float] = None,
    ) -> Optional[ Tuple[ObjectNode, float, float, bool] ]:
        """Locate best matching ObjectNode for `target_label`.

        Returns:
            (node, ego_distance_m, ego_bearing_rad, visible_now) or None if never seen.
        """
        canon_target = self.canonicalizer.canonicalize(target_label)
        if not canon_target:
            return None

        # Also support matching a specific instance ID like 'stairs_1'
        cleaned_id = target_label.strip().lower().strip("'\"")
        cur_slice = self.current_slice()

        # 1. Prefer objects visible in the current frame G_t^p
        if cur_slice is not None:
            if cleaned_id in cur_slice.objects:
                n = cur_slice.objects[cleaned_id]
                return (n, n.distance, n.bearing_rad, True)

            visible_matches = [
                n for n in cur_slice.objects.values()
                if self.canonicalizer.matches(n.canonical_label, canon_target)
            ]
            if visible_matches:
                best = min(visible_matches, key=lambda n: n.distance)
                return (best, best.distance, best.bearing_rad, True)

        if not allow_memory:
            return None

        # 2. Fall back to persistent 3D spatial memory G_{1:t}^p if world pose is tracked
        if agent_position is None and cur_slice is not None:
            agent_position = cur_slice.agent_position
            agent_heading_rad = cur_slice.agent_heading_rad

        if cleaned_id in self.persistent_nodes:
            pnode = self.persistent_nodes[cleaned_id]
            if pnode.world_pos_3d is not None and agent_position is not None and agent_heading_rad is not None:
                _, dist_m, b_rad, _ = world_to_agent_relative(pnode.world_pos_3d, agent_position, agent_heading_rad)
                return (pnode, dist_m, b_rad, False)

        mem_matches = [
            n for n in self.persistent_nodes.values()
            if self.canonicalizer.matches(n.canonical_label, canon_target)
        ]
        if not mem_matches:
            return None

        if agent_position is not None and agent_heading_rad is not None:
            scored: List[Tuple[float, float, ObjectNode]] = []
            for n in mem_matches:
                if n.world_pos_3d is not None:
                    _, dist_m, b_rad, _ = world_to_agent_relative(n.world_pos_3d, agent_position, agent_heading_rad)
                    scored.append((dist_m, b_rad, n))
            if scored:
                scored.sort(key=lambda item: item[0])
                dist_m, b_rad, best_n = scored[0]
                return (best_n, dist_m, b_rad, False)

        # Pose-free last-seen fallback
        best_recent = max(mem_matches, key=lambda n: n.last_seen_t)
        return (best_recent, best_recent.distance, best_recent.bearing_rad, False)
