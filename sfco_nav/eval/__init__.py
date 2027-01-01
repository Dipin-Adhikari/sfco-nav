"""Evaluation package for SFCo-Nav."""

from sfco_nav.eval.metrics import BenchmarkSummary, format_comparison_table, summarize_episodes
from sfco_nav.eval.runner import run_episodes
from sfco_nav.eval.visualizer import (
    EpisodeVideoRecorder,
    LivePreviewStreamer,
    render_navigation_frame,
    resolve_ffmpeg_binary,
)

__all__ = [
    "BenchmarkSummary",
    "EpisodeVideoRecorder",
    "LivePreviewStreamer",
    "format_comparison_table",
    "render_navigation_frame",
    "resolve_ffmpeg_binary",
    "run_episodes",
    "summarize_episodes",
]
