"""Prompt managers for the Slow LLM Planner (Section IV-B & Fig. 3).

Implements the three sequential prompt templates:
  1. Final Object Prompt Manager (f_goal, Eq. 1)
  2. Policy Prompt Manager (f_policy, Eq. 2)
  3. Subgoal Chain Prompt Manager (f_chain, Eq. 3-4)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple


SYSTEM_PROMPT_SFCO_NAV = (
    "You are the Slow High-Level Planner of SFCo-Nav, an embodied zero-shot visual language "
    "navigation robot operating in an indoor multi-room building. Always reason concisely and "
    "respond with valid JSON matching the requested schema."
)


class FinalObjectPromptManager:
    """Builds prompts for Module 1: Final Object Identifier f_goal(I) -> o_goal (Eq. 1)."""

    @staticmethod
    def build_messages(instruction: str) -> List[Dict[str, str]]:
        user_content = (
            "Task: Parse the navigation instruction and identify the single final target object "
            "or landmark where the robot must stop at the end of the trajectory.\n\n"
            f"Navigation Instruction:\n\"{instruction}\"\n\n"
            "Return ONLY a JSON object with these keys:\n"
            "{\n"
            '  "thought": "Brief analysis of the route and where the instruction concludes",\n'
            '  "candidates": ["landmark_1", "landmark_2"],\n'
            '  "final_choice": "exact object noun where the agent stops (e.g. round table, sink, bed)"\n'
            "}"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT_SFCO_NAV},
            {"role": "user", "content": user_content},
        ]


class PolicyPromptManager:
    """Builds prompts for Module 2: Policy Analyzer f_policy(I, H_{t-1}, G_t^p) (Eq. 2)."""

    @staticmethod
    def build_messages(
        instruction: str,
        reached_history: Sequence[str],
        previous_plan_summary: str,
        observed_graph_adj: str,
        final_goal: str,
        enable_object_skill: bool = True,
        visible_candidates: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, str]]:
        hist_str = ", ".join(reached_history) if reached_history else "(none yet - start of episode)"
        prev_str = previous_plan_summary.strip() if previous_plan_summary else "(no prior plan)"
        vis_line = ""
        if visible_candidates:
            vis_line = f"\nCurrently Visible / Navigable Landmark Hints: {list(visible_candidates)}\n"

        if enable_object_skill:
            schema_block = (
                "Available Skills:\n"
                "- \"approach\": move close to a target object or landmark\n"
                "- \"through\": pass through a doorway, entrance, archway, or corridor\n"
                "- \"up\": climb / go up stairs\n"
                "- \"down\": descend / go down stairs\n"
                "- \"stop\": approach the final destination object and terminate navigation\n\n"
                "Return ONLY a JSON object with these keys:\n"
                "{\n"
                '  "thought": "Assess current progress from Observed Object Graph and History",\n'
                '  "new_planning": "Step-by-step natural language plan from the current state to final goal",\n'
                '  "action": "immediate next target object name (e.g. bed, door, stairs_1, round table)",\n'
                '  "skill": "one of [approach, through, up, down, stop]"\n'
                "}"
            )
        else:
            # Table IV ablation: Object-Skill Pair disabled (target object only)
            schema_block = (
                "Return ONLY a JSON object with these keys:\n"
                "{\n"
                '  "thought": "Assess current progress from Observed Object Graph and History",\n'
                '  "new_planning": "Step-by-step natural language plan from the current state to final goal",\n'
                '  "action": "immediate next target object name (e.g. bed, door, stairs_1, round table)"\n'
                "}"
            )

        user_content = (
            "Task: Determine the immediate next subgoal and updated multi-step navigation plan.\n\n"
            f"Navigation Instruction:\n\"{instruction}\"\n\n"
            f"Expected Final Goal Object: \"{final_goal}\"\n"
            f"Previously Reached Subgoal Objects (H_{{t-1}}): [{hist_str}]\n"
            f"Previous History Decision: {prev_str}\n\n"
            f"Observed Object Graph (G_t^p, adjacency list form):\n{observed_graph_adj}\n"
            f"{vis_line}\n"
            f"{schema_block}"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT_SFCO_NAV},
            {"role": "user", "content": user_content},
        ]


class SubgoalChainPromptManager:
    """Builds prompts for Module 3: Subgoal Chain Generator f_chain(R_t) -> P_t (Eq. 3-4)."""

    @staticmethod
    def build_messages(
        instruction: str,
        reasoning_trace: str,
        immediate_subgoal: Tuple[str, str],
        final_goal: str,
        max_chain_length: int = 6,
        enable_object_skill: bool = True,
    ) -> List[Dict[str, str]]:
        imm_obj, imm_skill = immediate_subgoal
        skill_note = (
            f'Start `action_chain` with "{imm_obj}" and `skill_chain` with "{imm_skill}". '
            "Each skill must be one of [approach, through, up, down, stop], ending with \"stop\" at the final goal."
            if enable_object_skill
            else f'Start `action_chain` with "{imm_obj}". Set every entry in `skill_chain` to "approach" except "stop" for the final goal.'
        )

        user_content = (
            "Task: Translate the high-level navigation plan into a structured subgoal chain P_t "
            f"of at most {int(max_chain_length)} remaining steps, and imagine the local object graph "
            "(3 to 6 indoor objects expected to be visible near each subgoal).\n\n"
            f"Navigation Instruction:\n\"{instruction}\"\n\n"
            f"High-Level Plan (R_t):\n\"{reasoning_trace}\"\n\n"
            f"Expected Final Goal Object: \"{final_goal}\"\n"
            f"Constraint: {skill_note}\n"
            "`action_chain`, `skill_chain`, and `graph_chain` MUST have the exact same length N.\n\n"
            "Return ONLY a JSON object with these keys:\n"
            "{\n"
            '  "thought": "Brief spatial prior reasoning for expected co-occurring objects at each step",\n'
            '  "action_chain": ["obj_1", "obj_2", "..."],\n'
            '  "skill_chain": ["approach", "through", "..."],\n'
            '  "graph_chain": {\n'
            '    "Action1": ["obj_1", "expected_neighbor_a", "expected_neighbor_b"],\n'
            '    "Action2": ["obj_2", "expected_neighbor_c", "expected_neighbor_d"]\n'
            "  }\n"
            "}"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT_SFCO_NAV},
            {"role": "user", "content": user_content},
        ]
