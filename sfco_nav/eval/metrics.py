"""SFCo-Nav evaluation metrics aggregator and paper-style table formatter (Section V-A.1, Tables I-IV).

Computes:
  - Task-Level Metrics  : TL (m), NE (m), OSR (%), SR (%), SPL (%)
  - Token-Level Metrics : V-Tok, L-Tok, U-Tok = L-Tok + lambda * V-Tok (lambda = 4, Eq. 11)
  - Timing-Level Metrics: V-Time (s), L-Time (s), T-Time = L-Time + V-Time (Eq. 12)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

from sfco_nav.types import EpisodeResult


@dataclass
class BenchmarkSummary:
    """Aggregated SFCo-Nav benchmark metrics across N episodes."""

    method_name: str
    num_episodes: int
    tl: float
    ne: float
    osr_pct: float
    sr_pct: float
    spl_pct: float
    v_tok: float
    l_tok: float
    u_tok: float
    v_time_s: float
    l_time_s: float
    t_time_s: float
    avg_llm_triggers: float
    avg_fast_steps: float
    episodes: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method_name,
            "num_episodes": self.num_episodes,
            "TL": round(self.tl, 3),
            "NE": round(self.ne, 3),
            "OSR(%)": round(self.osr_pct, 2),
            "SR(%)": round(self.sr_pct, 2),
            "SPL(%)": round(self.spl_pct, 2),
            "V-Tok": round(self.v_tok, 1),
            "L-Tok": round(self.l_tok, 1),
            "U-Tok": round(self.u_tok, 1),
            "V-Time(s)": round(self.v_time_s, 3),
            "L-Time(s)": round(self.l_time_s, 3),
            "T-Time(s)": round(self.t_time_s, 3),
            "avg_llm_triggers": round(self.avg_llm_triggers, 2),
            "avg_fast_steps": round(self.avg_fast_steps, 2),
        }


def summarize_episodes(
    results: Sequence[EpisodeResult],
    method_name: str = "SFCo-Nav",
    vision_weight: float = 4.0,
) -> BenchmarkSummary:
    """Aggregate per-episode results into paper Table I / Table II metrics."""
    n = len(results)
    if n == 0:
        return BenchmarkSummary(
            method_name=method_name,
            num_episodes=0,
            tl=0.0,
            ne=0.0,
            osr_pct=0.0,
            sr_pct=0.0,
            spl_pct=0.0,
            v_tok=0.0,
            l_tok=0.0,
            u_tok=0.0,
            v_time_s=0.0,
            l_time_s=0.0,
            t_time_s=0.0,
            avg_llm_triggers=0.0,
            avg_fast_steps=0.0,
        )

    inv = 1.0 / float(n)
    tl = sum(r.trajectory_length for r in results) * inv
    ne = sum(r.navigation_error for r in results) * inv
    osr_pct = 100.0 * sum(r.oracle_success for r in results) * inv
    sr_pct = 100.0 * sum(r.success for r in results) * inv
    spl_pct = 100.0 * sum(r.spl for r in results) * inv

    v_tok = sum(r.stats.v_tok for r in results) * inv
    l_tok = sum(r.stats.l_tok for r in results) * inv
    u_tok = sum(r.stats.u_tok(vision_weight) for r in results) * inv

    v_time = sum(r.stats.v_time for r in results) * inv
    l_time = sum(r.stats.l_time for r in results) * inv
    t_time = sum(r.stats.t_time for r in results) * inv

    triggers = sum(r.stats.llm_trigger_count for r in results) * inv
    fast_steps = sum(r.stats.fast_steps for r in results) * inv

    return BenchmarkSummary(
        method_name=method_name,
        num_episodes=n,
        tl=tl,
        ne=ne,
        osr_pct=osr_pct,
        sr_pct=sr_pct,
        spl_pct=spl_pct,
        v_tok=v_tok,
        l_tok=l_tok,
        u_tok=u_tok,
        v_time_s=v_time,
        l_time_s=l_time,
        t_time_s=t_time,
        avg_llm_triggers=triggers,
        avg_fast_steps=fast_steps,
        episodes=[r.to_dict() for r in results],
    )


def format_comparison_table(summaries: Sequence[BenchmarkSummary]) -> str:
    """Render a Markdown table matching Table I / Table II of the SFCo-Nav paper."""
    headers = [
        "Method",
        "Eps",
        "TL(m)",
        "NE(m)",
        "OSR(%)",
        "SR(%)",
        "SPL(%)",
        "V-Tok",
        "L-Tok",
        "U-Tok",
        "V-Time(s)",
        "L-Time(s)",
        "T-Time(s)",
        "Triggers",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for s in summaries:
        row = [
            s.method_name,
            str(s.num_episodes),
            f"{s.tl:.2f}",
            f"{s.ne:.2f}",
            f"{s.osr_pct:.2f}",
            f"{s.sr_pct:.2f}",
            f"{s.spl_pct:.2f}",
            f"{s.v_tok / 1000.0:.2f}k",
            f"{s.l_tok / 1000.0:.2f}k",
            f"{s.u_tok / 1000.0:.2f}k",
            f"{s.v_time_s:.2f}",
            f"{s.l_time_s:.2f}",
            f"{s.t_time_s:.2f}",
            f"{s.avg_llm_triggers:.2f}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
