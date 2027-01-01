"""Open-vocabulary single-view object detectors for SFCo-Nav (Section IV-C.1).

Supports:
  1. GroundingDINODetector: HuggingFace `IDEA-Research/grounding-dino-tiny` (or `-base`),
     matching Footnote 3 of the paper while requiring zero custom CUDA compilation.
  2. PrecomputedOrMockDetector: Deterministic detector for unit tests or pre-extracted
     R2R/REVERIE viewpoint detections.
Also tracks exact per-frame Vision Time (V-Time) and Vision Tokens (V-Tok, Footnote 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class RawDetection:
    """Single 2D bounding-box detection from an open-vocabulary object detector."""

    label: str
    score: float
    bbox_xyxy: Tuple[float, float, float, float]


@dataclass
class DetectionOutput:
    """Single-frame detector output with V-Tok and V-Time measurements."""

    detections: List[RawDetection] = field(default_factory=list)
    vision_tokens: int = 0
    elapsed_s: float = 0.0


def compute_vision_tokens(
    width: int,
    height: int,
    mode: str = "paper_fixed",
) -> int:
    """Compute Vision Tokens (V-Tok) for one processed ego RGB frame.

    Modes:
      - 'paper_fixed': 150 vision tokens per processed Grounding-DINO frame
        (matches Table I & Table II: ~6 steps * 150 = 0.9k V-Tok per trajectory).
      - 'gpt4o_tiles': Official GPT-4o high-detail image tokenizer formula (Footnote 1 & 2):
        fit inside 2048x2048, scale shortest side to <= 768, count 512px tiles, 85 + 170*tiles.
      - 'gpt4o_low': GPT-4o low-detail fixed 85 tokens per image.
    """
    if mode == "paper_fixed":
        return 150
    if mode == "gpt4o_low":
        return 85
    if mode == "gpt4o_tiles":
        w = max(1, int(width))
        h = max(1, int(height))
        if max(w, h) > 2048:
            scale = 2048.0 / float(max(w, h))
            w = max(1, int(w * scale))
            h = max(1, int(h * scale))
        if min(w, h) > 768:
            scale = 768.0 / float(min(w, h))
            w = max(1, int(w * scale))
            h = max(1, int(h * scale))
        tiles = math.ceil(w / 512.0) * math.ceil(h / 512.0)
        return int(85 + 170 * tiles)
    raise ValueError(f"Unsupported vision_token_mode: '{mode}'")


class BaseObjectDetector:
    """Abstract single-view object detector interface."""

    def detect(
        self,
        rgb_image: Any,
        candidate_labels: Sequence[str],
        context: Optional[Dict[str, Any]] = None,
    ) -> DetectionOutput:
        raise NotImplementedError


class GroundingDINODetector(BaseObjectDetector):
    """Open-set object detector backed by HuggingFace Grounding-DINO (`IDEA-Research/grounding-dino-tiny`)."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        device: str = "auto",
        vision_token_mode: str = "paper_fixed",
    ) -> None:
        self.model_id = model_id
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.vision_token_mode = vision_token_mode
        self._device_spec = device
        self._processor: Any = None
        self._model: Any = None
        self._device: Any = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        if self._device_spec == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved = self._device_spec
        self._device = torch.device(resolved)
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(self._device)
        self._model.eval()

    def detect(
        self,
        rgb_image: Any,
        candidate_labels: Sequence[str],
        context: Optional[Dict[str, Any]] = None,
    ) -> DetectionOutput:
        self._lazy_load()
        import numpy as np
        from PIL import Image
        import torch

        if isinstance(rgb_image, Image.Image):
            pil_img = rgb_image.convert("RGB")
        else:
            arr = np.asarray(rgb_image, dtype=np.uint8)
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            pil_img = Image.fromarray(arr)

        width, height = pil_img.size
        v_tok = compute_vision_tokens(width, height, mode=self.vision_token_mode)

        cleaned_labels = [lbl.strip().lower() for lbl in candidate_labels if lbl and lbl.strip()]
        if not cleaned_labels:
            return DetectionOutput(detections=[], vision_tokens=v_tok, elapsed_s=0.0)

        # Grounding-DINO text prompt format: lowercase labels separated by '. '
        prompt_text = ". ".join(cleaned_labels) + "."

        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        t0 = time.perf_counter()

        inputs = self._processor(images=pil_img, text=prompt_text, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)

        post_fn = self._processor.post_process_grounded_object_detection
        try:
            results = post_fn(
                outputs,
                inputs.input_ids,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(height, width)],
            )[0]
        except TypeError:
            # Newer transformers versions renamed `box_threshold` -> `threshold`
            results = post_fn(
                outputs,
                inputs.input_ids,
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(height, width)],
            )[0]

        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        elapsed = time.perf_counter() - t0

        boxes = results["boxes"].detach().cpu().tolist()
        scores = results["scores"].detach().cpu().tolist()
        raw_labels = results.get("text_labels", results.get("labels", []))

        dets: List[RawDetection] = []
        for box, score, lbl in zip(boxes, scores, raw_labels):
            lbl_str = str(lbl).strip().lower().strip(".")
            if not lbl_str:
                continue
            dets.append(
                RawDetection(
                    label=lbl_str,
                    score=float(score),
                    bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                )
            )
        return DetectionOutput(detections=dets, vision_tokens=v_tok, elapsed_s=elapsed)


class MockObjectDetector(BaseObjectDetector):
    """Deterministic detector for unit tests and pre-extracted discrete VLN observations."""

    def __init__(
        self,
        scripted_by_step: Optional[Dict[int, List[RawDetection]]] = None,
        callback: Optional[Callable[[Any, Sequence[str], Optional[Dict[str, Any]]], List[RawDetection]]] = None,
        vision_token_mode: str = "paper_fixed",
        simulated_latency_s: float = 0.0,
    ) -> None:
        self.scripted_by_step = scripted_by_step or {}
        self.callback = callback
        self.vision_token_mode = vision_token_mode
        self.simulated_latency_s = float(simulated_latency_s)
        self._call_idx = 0

    def detect(
        self,
        rgb_image: Any,
        candidate_labels: Sequence[str],
        context: Optional[Dict[str, Any]] = None,
    ) -> DetectionOutput:
        self._call_idx += 1
        t0 = time.perf_counter()
        width, height = 320, 240
        if hasattr(rgb_image, "shape") and len(rgb_image.shape) >= 2:
            height, width = int(rgb_image.shape[0]), int(rgb_image.shape[1])

        dets: List[RawDetection] = []
        if context and "precomputed_detections" in context:
            dets = list(context["precomputed_detections"])
        elif self.callback is not None:
            dets = list(self.callback(rgb_image, candidate_labels, context))
        else:
            step_key = int(context.get("timestep", self._call_idx)) if context else self._call_idx
            dets = list(self.scripted_by_step.get(step_key, []))

        elapsed = (time.perf_counter() - t0) + self.simulated_latency_s
        v_tok = compute_vision_tokens(width, height, mode=self.vision_token_mode)
        return DetectionOutput(detections=dets, vision_tokens=v_tok, elapsed_s=elapsed)


def build_detector(perception_cfg: Any) -> BaseObjectDetector:
    """Factory creating an object detector from `cfg.perception`."""
    det_type = str(perception_cfg.get("detector", "grounding_dino")).lower()
    v_mode = str(perception_cfg.get("vision_token_mode", "paper_fixed"))
    if det_type == "grounding_dino":
        return GroundingDINODetector(
            model_id=str(perception_cfg.get("model_id", "IDEA-Research/grounding-dino-tiny")),
            box_threshold=float(perception_cfg.get("box_threshold", 0.30)),
            text_threshold=float(perception_cfg.get("text_threshold", 0.25)),
            device=str(perception_cfg.get("device", "auto")),
            vision_token_mode=v_mode,
        )
    if det_type in ("mock", "precomputed"):
        return MockObjectDetector(vision_token_mode=v_mode)
    raise ValueError(f"Unsupported detector type: '{det_type}'")
