"""Slow-Fast Bridge: Attributed Object Graph Alignment (Section IV-D, Algorithm 1, Eq. 5-10).

Implements:
  - Algorithm 1: Empirical P, Q 2x2 joint edge probability matrices between
    perceived attributed graph G_{1:t}^p and LLM-imagined graph chain G_{1:t}^i.
  - Equations (6)-(7): Correlation divergences psi_u and psi_a.
  - Equations (9)-(10): Upper bound on ambiguous alignment probability P(A) and
    navigator confidence score C_t = 1 - P(A), triggering the Slow LLM Planner
    only when C_t <= tau_C.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Set, Tuple

from sfco_nav.perception.canonicalizer import LabelCanonicalizer
from sfco_nav.types import AlignmentResult

Matrix2x2 = Tuple[Tuple[float, float], Tuple[float, float]]


def compute_pq_matrices(
    perceived_by_time: Mapping[int, Set[str]],
    imagined_by_time: Mapping[int, Set[str]],
) -> Tuple[Matrix2x2, Matrix2x2, Set[int], Set[str]]:
    """Exact implementation of Algorithm 1: P, Q Computation for Graph Alignment.

    Args:
        perceived_by_time: Mapping t -> set of canonicalized object labels observed at t (G_{1:t}^p).
        imagined_by_time: Mapping t -> set of canonicalized object labels imagined at t (G_{1:t}^i).

    Returns:
        (P, Q, T_union, O_union) where P and Q are L1-normalized 2x2 matrices:
          ((x00, x01),
           (x10, x11))
    """
    # Line 1: T <- time_node(G_{1:t}^p) U time_node(G_{1:t}^i)
    time_nodes = sorted(set(perceived_by_time.keys()) | set(imagined_by_time.keys()))
    t_set = set(time_nodes)

    # Line 2: O <- objects(G_{1:t}^p) U objects(G_{1:t}^i)
    obj_set: Set[str] = set()
    for objs in perceived_by_time.values():
        obj_set.update(o for o in objs if o)
    for objs in imagined_by_time.values():
        obj_set.update(o for o in objs if o)

    # Line 3: Q <- 0_{2x2}, P <- 0_{2x2}
    q_counts = [[0.0, 0.0], [0.0, 0.0]]
    p_counts = [[0.0, 0.0], [0.0, 0.0]]

    # Lines 4-7: Object-viewpoint vertex pairs (t, o) in T x O
    for t in time_nodes:
        p_objs = perceived_by_time.get(t)
        i_objs = imagined_by_time.get(t)
        t_in_p = p_objs is not None
        t_in_i = i_objs is not None
        for o in obj_set:
            i_bit = 1 if (t_in_p and o in p_objs) else 0  # type: ignore[operator]
            j_bit = 1 if (t_in_i and o in i_objs) else 0  # type: ignore[operator]
            q_counts[i_bit][j_bit] += 1.0

    # Lines 8-11: Pairs of time nodes t_m, t_n in T, m < n
    num_t = len(time_nodes)
    for m_idx in range(num_t):
        tm = time_nodes[m_idx]
        p_tm = perceived_by_time.get(tm, set())
        i_tm = imagined_by_time.get(tm, set())
        for n_idx in range(m_idx + 1, num_t):
            tn = time_nodes[n_idx]
            p_tn = perceived_by_time.get(tn, set())
            i_tn = imagined_by_time.get(tn, set())

            # exists o' in O : o' in G_{tm}^p ^ o' in G_{tn}^p
            i_bit = 1 if bool(p_tm & p_tn) else 0
            # exists o' in O : o' in G_{tm}^i ^ o' in G_{tn}^i
            j_bit = 1 if bool(i_tm & i_tn) else 0
            p_counts[i_bit][j_bit] += 1.0

    # Line 12: P <- Norm_1(P), Q <- Norm_1(Q)
    p_norm = _norm1_2x2(p_counts)
    q_norm = _norm1_2x2(q_counts)
    return p_norm, q_norm, t_set, obj_set


def _norm1_2x2(mat: list[list[float]]) -> Matrix2x2:
    total = mat[0][0] + mat[0][1] + mat[1][0] + mat[1][1]
    if total <= 0.0:
        return ((0.0, 0.0), (0.0, 0.0))
    return (
        (mat[0][0] / total, mat[0][1] / total),
        (mat[1][0] / total, mat[1][1] / total),
    )


def compute_psi(mat: Matrix2x2) -> float:
    """Compute correlation divergence (Eq. 6 & Eq. 7): (sqrt(x11*x00) - sqrt(x10*x01))^2."""
    x00, x01 = mat[0][0], mat[0][1]
    x10, x11 = mat[1][0], mat[1][1]
    term = math.sqrt(max(0.0, x11 * x00)) - math.sqrt(max(0.0, x10 * x01))
    return term * term


class AttributedGraphAligner:
    """Slow-Fast Bridge confidence evaluator based on Attributed Graph Alignment [17]."""

    def __init__(
        self,
        confidence_threshold: float = 0.85,
        struct_term: str = "p11",
        formula_mode: str = "corrected_tit2024",
        min_time_nodes_for_fast: int = 1,
        min_shared_objects: int = 1,
        canonicalizer: Optional[LabelCanonicalizer] = None,
    ) -> None:
        """Initialize the Slow-Fast Bridge.

        Args:
            confidence_threshold: tau_C in Algorithm 2. Triggers Slow LLM iff C_t <= tau_C.
            struct_term: 'p11' (Eq. 9-10 in paper) or 'psi_u' (strict Zhang et al. [17] bound).
            formula_mode:
                - 'corrected_tit2024' (default): exp(+2 log n - 2 m psi_a - 2 n struct_term),
                  matching Zhang et al. (IEEE TIT 2024) [17] and Fig. 5 / Table III behavior.
                - 'paper_literal': exp(-2 log n + 2 m psi_a + 2 n struct_term), provided only
                  for diagnostic inspection of the printed typo in Eq. (9)-(10).
            min_time_nodes_for_fast: Minimum perceived slices in current alignment window before
                trusting fast execution without replanning.
            min_shared_objects: Minimum canonical object overlap at current step to prevent
                high C_t from pure non-edge agreement (q00 -> 1, q11 = 0).
            canonicalizer: Optional LabelCanonicalizer for synonym alignment.
        """
        if struct_term not in ("p11", "psi_u"):
            raise ValueError(f"struct_term must be 'p11' or 'psi_u', got '{struct_term}'")
        if formula_mode not in ("corrected_tit2024", "paper_literal"):
            raise ValueError(
                f"formula_mode must be 'corrected_tit2024' or 'paper_literal', got '{formula_mode}'"
            )
        self.confidence_threshold = float(confidence_threshold)
        self.struct_term = struct_term
        self.formula_mode = formula_mode
        self.min_time_nodes_for_fast = int(min_time_nodes_for_fast)
        self.min_shared_objects = int(min_shared_objects)
        self.canonicalizer = canonicalizer or LabelCanonicalizer()

    def evaluate(
        self,
        perceived_by_time: Mapping[int, Set[str]],
        imagined_by_time: Mapping[int, Set[str]],
        plan_is_empty: bool = False,
        force_trigger: bool = False,
    ) -> AlignmentResult:
        """Compute alignment confidence C_t and slow-planner trigger decision."""
        canon_p: Dict[int, Set[str]] = {
            int(t): self.canonicalizer.canonicalize_set(objs)
            for t, objs in perceived_by_time.items()
        }
        canon_i: Dict[int, Set[str]] = {
            int(t): self.canonicalizer.canonicalize_set(objs)
            for t, objs in imagined_by_time.items()
        }

        P, Q, t_set, o_set = compute_pq_matrices(canon_p, canon_i)
        psi_u = compute_psi(P)
        psi_a = compute_psi(Q)
        n_time = len(t_set)
        m_obj = len(o_set)

        if force_trigger:
            return AlignmentResult(
                confidence=0.0,
                p_ambiguous_bound=1.0,
                P=P,
                Q=Q,
                psi_u=psi_u,
                psi_a=psi_a,
                num_time_nodes=n_time,
                num_object_nodes=m_obj,
                should_trigger_slow=True,
                reason="bridge_disabled_sf_nav",
            )

        if plan_is_empty or not canon_i:
            return AlignmentResult(
                confidence=0.0,
                p_ambiguous_bound=1.0,
                P=P,
                Q=Q,
                psi_u=psi_u,
                psi_a=psi_a,
                num_time_nodes=n_time,
                num_object_nodes=m_obj,
                should_trigger_slow=True,
                reason="empty_imagined_plan",
            )

        if len(canon_p) < self.min_time_nodes_for_fast or m_obj == 0:
            return AlignmentResult(
                confidence=0.0,
                p_ambiguous_bound=1.0,
                P=P,
                Q=Q,
                psi_u=psi_u,
                psi_a=psi_a,
                num_time_nodes=n_time,
                num_object_nodes=m_obj,
                should_trigger_slow=True,
                reason="insufficient_observations",
            )

        # Check positive agreement (q11 > 0) and minimum shared objects across window;
        # without shared positive detections (q11 == 0), matching is purely vacuous.
        shared_positive = 0
        for t in t_set:
            shared_positive += len(canon_p.get(t, set()) & canon_i.get(t, set()))
        if Q[1][1] <= 0.0 or shared_positive < self.min_shared_objects:
            return AlignmentResult(
                confidence=0.0,
                p_ambiguous_bound=1.0,
                P=P,
                Q=Q,
                psi_u=psi_u,
                psi_a=psi_a,
                num_time_nodes=n_time,
                num_object_nodes=m_obj,
                should_trigger_slow=True,
                reason="no_shared_positive_edges",
            )

        # Use effective permutation space size n_eff >= 2 so 2*log(n_eff) > 0 even on a 1-slice window
        n_eff = max(n_time, 2)
        s_val = P[1][1] if self.struct_term == "p11" else psi_u

        # Also guard against anti-correlated graphs where q11*q00 < q10*q01:
        # psi_a squares the difference, which would otherwise reward strong *negative* correlation!
        q00, q01 = Q[0][0], Q[0][1]
        q10, q11 = Q[1][0], Q[1][1]
        effective_psi_a = psi_a if (q11 * q00 >= q10 * q01) else 0.0

        if self.formula_mode == "corrected_tit2024":
            exponent = 2.0 * math.log(float(n_eff)) - 2.0 * float(m_obj) * effective_psi_a - 2.0 * float(n_eff) * s_val
        else:
            exponent = -2.0 * math.log(float(n_eff)) + 2.0 * float(m_obj) * effective_psi_a + 2.0 * float(n_eff) * s_val

        if exponent >= 0.0:
            p_bound = 1.0
        elif exponent < -60.0:
            p_bound = 0.0
        else:
            p_bound = math.exp(exponent)

        confidence = max(0.0, min(1.0, 1.0 - p_bound))
        should_trigger = confidence <= self.confidence_threshold
        reason = (
            f"low_confidence({confidence:.3f}<={self.confidence_threshold:.3f})"
            if should_trigger
            else f"high_confidence({confidence:.3f}>{self.confidence_threshold:.3f})"
        )

        return AlignmentResult(
            confidence=confidence,
            p_ambiguous_bound=p_bound,
            P=P,
            Q=Q,
            psi_u=psi_u,
            psi_a=effective_psi_a,
            num_time_nodes=n_time,
            num_object_nodes=m_obj,
            should_trigger_slow=should_trigger,
            reason=reason,
        )
