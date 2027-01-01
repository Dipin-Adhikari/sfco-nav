"""Base VLN environment interface decoupling SFCo-Nav from underlying simulators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class VLNEpisode:
    """Unified VLN episode specification across R2R, REVERIE, VLN-CE, and HM3D."""

    episode_id: str
    scene_id: str
    instruction: str
    start_position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    start_heading_rad: float = 0.0
    goal_position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    goal_object: str = ""
    shortest_path_length: float = 0.0
    start_viewpoint: str = ""
    goal_viewpoint: str = ""
    reference_path: List[Any] = field(default_factory=list)


class BaseVLNEnv:
    """Abstract VLN environment supporting episode iteration and task metric reporting."""

    @property
    def num_episodes(self) -> int:
        raise NotImplementedError

    @property
    def current_episode(self) -> Optional[VLNEpisode]:
        raise NotImplementedError

    def reset(self) -> Tuple[Dict[str, Any], VLNEpisode]:
        raise NotImplementedError

    def rewind(self) -> None:
        """Reset episode iterator back to the first episode (for apple-to-apple baseline comparison)."""
        pass

    def step(self, action: Any) -> Tuple[Dict[str, Any], bool, Dict[str, Any]]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self) -> "BaseVLNEnv":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
