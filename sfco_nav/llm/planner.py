"""Slow LLM Planner Pi_slow (Section IV-B, Fig. 3, Equations 1-4).

Pipeline:
  1. Final Object Identifier: o_goal = f_goal(I)
  2. Policy Analyzer:         (R_t, (o_t, sk_t)) = f_policy(I, H_{t-1}, G_t^p)
  3. Subgoal Chain Generator: P_t = f_chain(R_t) = [(o_{t+j}, sk_{t+j}, G_{t+j}^i)]_{j=0}^{N-1}
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from sfco_nav.llm.client import BaseLLMClient, LLMResponse
from sfco_nav.llm.parsers import (
    default_scene_prior_for_object,
    parse_final_object_response,
    parse_policy_response,
    parse_subgoal_chain_response,
)
from sfco_nav.llm.prompts import (
    FinalObjectPromptManager,
    PolicyPromptManager,
    SubgoalChainPromptManager,
)
from sfco_nav.perception.canonicalizer import LabelCanonicalizer
from sfco_nav.perception.object_graph import PerceivedObjectGraph
from sfco_nav.types import ImaginedSubgoal, SubgoalChain, TokenTimingStats


class SlowLLMPlanner:
    """High-level strategic planner Pi_slow invoked asynchronously by the Slow-Fast Bridge."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        canonicalizer: Optional[LabelCanonicalizer] = None,
        enable_chain_decision: bool = True,
        enable_object_skill: bool = True,
        max_chain_length: int = 6,
        max_graph_objects_in_prompt: int = 20,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> None:
        self.llm_client = llm_client
        self.canonicalizer = canonicalizer or LabelCanonicalizer()
        self.enable_chain_decision = bool(enable_chain_decision)
        self.enable_object_skill = bool(enable_object_skill)
        self.max_chain_length = int(max_chain_length)
        self.max_graph_objects_in_prompt = int(max_graph_objects_in_prompt)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self._last_reasoning_trace: str = ""

    def reset(self) -> None:
        self._last_reasoning_trace = ""

    def _call_llm(self, messages: Sequence[dict], stats: TokenTimingStats) -> LLMResponse:
        resp = self.llm_client.complete(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        stats.prompt_tokens += resp.prompt_tokens
        stats.completion_tokens += resp.completion_tokens
        stats.llm_time_s += resp.latency_s
        stats.llm_api_calls += 1
        return resp

    def identify_final_goal(
        self,
        instruction: str,
        stats: TokenTimingStats,
    ) -> Tuple[str, str]:
        """Module 1: o_goal = f_goal(I) (Eq. 1). Returns `(raw_goal, canonical_goal)`."""
        msgs = FinalObjectPromptManager.build_messages(instruction)
        resp = self._call_llm(msgs, stats)
        raw_goal, _, _ = parse_final_object_response(resp.text, instruction, self.canonicalizer)
        canon_goal = self.canonicalizer.canonicalize(raw_goal) or raw_goal.strip().lower()
        return raw_goal, canon_goal

    def generate_plan(
        self,
        instruction: str,
        reached_history: Sequence[str],
        perceived_graph: PerceivedObjectGraph,
        final_goal: str,
        current_t: int,
        stats: TokenTimingStats,
        visible_candidates: Optional[Sequence[str]] = None,
    ) -> SubgoalChain:
        """Execute Module 2 (`f_policy`, Eq. 2) followed by Module 3 (`f_chain`, Eq. 3-4)."""
        stats.llm_trigger_count += 1

        graph_adj_str = perceived_graph.to_adjacency_prompt(
            max_objects=self.max_graph_objects_in_prompt
        )
        policy_msgs = PolicyPromptManager.build_messages(
            instruction=instruction,
            reached_history=reached_history,
            previous_plan_summary=self._last_reasoning_trace,
            observed_graph_adj=graph_adj_str,
            final_goal=final_goal,
            enable_object_skill=self.enable_object_skill,
            visible_candidates=visible_candidates,
        )
        policy_resp = self._call_llm(policy_msgs, stats)
        reasoning_trace, imm_obj, imm_skill, _ = parse_policy_response(
            raw_text=policy_resp.text,
            final_goal=final_goal,
            enable_object_skill=self.enable_object_skill,
        )
        self._last_reasoning_trace = reasoning_trace

        # Table IV ablation: when Chain Decision is disabled, skip f_chain and return single subgoal
        if not self.enable_chain_decision:
            canon_imm = self.canonicalizer.canonicalize(imm_obj) or self.canonicalizer.canonicalize(final_goal)
            single = ImaginedSubgoal(
                target_object=imm_obj,
                canonical_target=canon_imm,
                skill=imm_skill,
                imagined_objects=set(),  # Empty imagined graph forces replanning on next step
                step_index=0,
            )
            return SubgoalChain(
                subgoals=[single],
                reasoning_trace=reasoning_trace,
                created_at_t=int(current_t),
            )

        chain_msgs = SubgoalChainPromptManager.build_messages(
            instruction=instruction,
            reasoning_trace=reasoning_trace,
            immediate_subgoal=(imm_obj, imm_skill.value),
            final_goal=final_goal,
            max_chain_length=self.max_chain_length,
            enable_object_skill=self.enable_object_skill,
        )
        chain_resp = self._call_llm(chain_msgs, stats)
        chain = parse_subgoal_chain_response(
            raw_text=chain_resp.text,
            immediate_target=imm_obj,
            immediate_skill=imm_skill,
            final_goal=final_goal,
            reasoning_trace=reasoning_trace,
            current_t=current_t,
            canonicalizer=self.canonicalizer,
            max_chain_length=self.max_chain_length,
            enable_object_skill=self.enable_object_skill,
        )
        if chain.is_empty:
            canon_imm = self.canonicalizer.canonicalize(imm_obj) or "door"
            chain.subgoals.append(
                ImaginedSubgoal(
                    target_object=imm_obj,
                    canonical_target=canon_imm,
                    skill=imm_skill,
                    imagined_objects=default_scene_prior_for_object(canon_imm),
                    step_index=0,
                )
            )
        return chain
