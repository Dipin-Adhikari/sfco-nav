"""Structured response parsers for the Slow LLM Planner (Fig. 3 outputs).

Handles clean JSON, markdown code fences, `<think>...</think>` blocks emitted by free
reasoning models (DeepSeek-R1, Qwen3), and Fig. 3 plain-text `Key: Value` fallbacks.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from sfco_nav.perception.canonicalizer import LabelCanonicalizer
from sfco_nav.types import ImaginedSubgoal, SkillType, SubgoalChain

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def strip_reasoning_wrappers(raw_text: str) -> str:
    """Strip `<think>...</think>` reasoning blocks and trim whitespace."""
    if not raw_text:
        return ""
    return _THINK_TAG_RE.sub("", raw_text).strip()


def extract_json_dict(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract and parse a JSON object from free-form LLM output."""
    cleaned = strip_reasoning_wrappers(raw_text)
    if not cleaned:
        return None

    candidates: List[str] = []
    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidates.append(match.group(1).strip())

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidates.append(cleaned[first_brace : last_brace + 1])
    candidates.append(cleaned)

    for cand in candidates:
        repaired = _TRAILING_COMMA_RE.sub(r"\1", cand)
        for attempt in (cand, repaired):
            try:
                parsed = json.loads(attempt)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
            try:
                parsed_lit = ast.literal_eval(attempt)
                if isinstance(parsed_lit, dict):
                    return parsed_lit
            except Exception:
                pass
    return None


def parse_final_object_response(
    raw_text: str,
    instruction: str,
    canonicalizer: LabelCanonicalizer,
) -> Tuple[str, List[str], str]:
    """Parse Module 1 (`f_goal`) response into `(final_object_raw, candidates, thought)`."""
    data = extract_json_dict(raw_text)
    if data is not None:
        thought = str(data.get("thought", data.get("Thought", "")))
        raw_cands = data.get("candidates", data.get("Candidates", []))
        cands = [str(c).strip() for c in raw_cands] if isinstance(raw_cands, list) else []
        choice = str(
            data.get("final_choice", data.get("Final Choice", data.get("goal", "")))
        ).strip()
        if not choice and cands:
            choice = cands[-1]
        if choice:
            return choice, cands, thought

    # Plain-text Fig. 3 fallback: `Final Choice: sink`
    cleaned = strip_reasoning_wrappers(raw_text)
    m = re.search(r"Final\s*Choice\s*:\s*([^\n\r]+)", cleaned, flags=re.IGNORECASE)
    if m:
        choice = m.group(1).strip().strip("\"'.,")
        if choice:
            return choice, [choice], cleaned

    # Heuristic fallback from instruction nouns
    fallback = heuristic_extract_goal_from_instruction(instruction, canonicalizer)
    return fallback, [fallback], cleaned


def parse_policy_response(
    raw_text: str,
    final_goal: str,
    enable_object_skill: bool = True,
) -> Tuple[str, str, SkillType, str]:
    """Parse Module 2 (`f_policy`) response into `(new_planning, target_object, skill, thought)`."""
    data = extract_json_dict(raw_text)
    if data is not None:
        thought = str(data.get("thought", data.get("Thought", "")))
        planning = str(
            data.get("new_planning", data.get("New Planning", data.get("planning", thought)))
        ).strip()
        action_obj = str(data.get("action", data.get("Action", final_goal))).strip()
        # Strip Fig. 3 style option prefixes like "A. stair" -> "stair"
        action_obj = re.sub(r"^[A-Za-z]\s*[\.\)]\s*", "", action_obj).strip()
        raw_skill = str(data.get("skill", data.get("Skill", "approach")))
        skill = SkillType.from_str(raw_skill) if enable_object_skill else SkillType.APPROACH
        if not action_obj:
            action_obj = final_goal
        if not planning:
            planning = f"Move toward {action_obj} and ultimately reach {final_goal}."
        return planning, action_obj, skill, thought

    cleaned = strip_reasoning_wrappers(raw_text)
    act_m = re.search(r"Action\s*:\s*([^\n\r]+)", cleaned, flags=re.IGNORECASE)
    sk_m = re.search(r"Skill\s*:\s*([^\n\r]+)", cleaned, flags=re.IGNORECASE)
    plan_m = re.search(
        r"New\s*Planning\s*:\s*(.+?)(?:\nAction\s*:|\Z)",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )

    action_obj = act_m.group(1).strip().strip("\"'") if act_m else final_goal
    action_obj = re.sub(r"^[A-Za-z]\s*[\.\)]\s*", "", action_obj).strip() or final_goal
    skill = (
        SkillType.from_str(sk_m.group(1))
        if (enable_object_skill and sk_m)
        else SkillType.APPROACH
    )
    planning = plan_m.group(1).strip() if plan_m else (cleaned or f"Approach {action_obj}")
    return planning, action_obj, skill, cleaned


def parse_subgoal_chain_response(
    raw_text: str,
    immediate_target: str,
    immediate_skill: SkillType,
    final_goal: str,
    reasoning_trace: str,
    current_t: int,
    canonicalizer: LabelCanonicalizer,
    max_chain_length: int = 6,
    enable_object_skill: bool = True,
) -> SubgoalChain:
    """Parse Module 3 (`f_chain`) response into a validated `SubgoalChain` (Eq. 4)."""
    data = extract_json_dict(raw_text)
    actions: List[str] = []
    skills: List[str] = []
    graph_lists: List[List[str]] = []

    if data is not None:
        raw_actions = data.get("action_chain", data.get("Action Chain", []))
        raw_skills = data.get("skill_chain", data.get("Skill Chain", []))
        raw_graphs = data.get("graph_chain", data.get("Graph Chain", {}))

        if isinstance(raw_actions, list):
            actions = [str(a).strip() for a in raw_actions if str(a).strip()]
        if isinstance(raw_skills, list):
            skills = [str(s).strip() for s in raw_skills if str(s).strip()]

        if isinstance(raw_graphs, dict):
            # Preserve insertion / Action1..ActionN order
            for _, val in raw_graphs.items():
                if isinstance(val, list):
                    graph_lists.append([str(x).strip() for x in val if str(x).strip()])
                elif isinstance(val, str):
                    graph_lists.append([s.strip() for s in val.split(",") if s.strip()])
        elif isinstance(raw_graphs, list):
            for val in raw_graphs:
                if isinstance(val, list):
                    graph_lists.append([str(x).strip() for x in val if str(x).strip()])

    if not actions:
        actions = [immediate_target]
        if not canonicalizer.matches(immediate_target, final_goal):
            actions.append(final_goal)

    # Guarantee immediate subgoal from Policy Analyzer leads the chain (Section IV-B.3)
    if not canonicalizer.matches(actions[0], immediate_target):
        actions.insert(0, immediate_target)
        skills.insert(0, immediate_skill.value)
        graph_lists.insert(0, [immediate_target])

    actions = actions[: max(1, int(max_chain_length))]
    n_steps = len(actions)

    subgoals: List[ImaginedSubgoal] = []
    for idx in range(n_steps):
        raw_obj = re.sub(r"^[A-Za-z]\s*[\.\)]\s*", "", actions[idx]).strip()
        canon_obj = canonicalizer.canonicalize(raw_obj) or canonicalizer.canonicalize(final_goal) or "goal"

        if not enable_object_skill:
            sk = SkillType.STOP if (idx == n_steps - 1 and canonicalizer.matches(canon_obj, final_goal)) else SkillType.APPROACH
        elif idx == 0:
            sk = immediate_skill
        elif idx < len(skills):
            sk = SkillType.from_str(skills[idx])
        elif idx == n_steps - 1 and canonicalizer.matches(canon_obj, final_goal):
            sk = SkillType.STOP
        else:
            sk = SkillType.APPROACH

        raw_imag = graph_lists[idx] if idx < len(graph_lists) else []
        imag_set: Set[str] = canonicalizer.canonicalize_set(raw_imag)
        # Every imagined scene graph G_{t+j}^i naturally includes its anchor subgoal object o_{t+j}
        imag_set.add(canon_obj)
        if len(imag_set) == 1:
            imag_set.update(default_scene_prior_for_object(canon_obj))

        subgoals.append(
            ImaginedSubgoal(
                target_object=raw_obj,
                canonical_target=canon_obj,
                skill=sk,
                imagined_objects=imag_set,
                step_index=idx,
            )
        )

    return SubgoalChain(
        subgoals=subgoals,
        reasoning_trace=reasoning_trace,
        created_at_t=int(current_t),
    )


# Spatial co-occurrence priors used both when an LLM omits neighbor objects and by the offline rule-based planner.
_INDOOR_PRIORS: Dict[str, List[str]] = {
    "bed": ["bed", "pillow", "nightstand", "lamp", "window"],
    "sofa": ["sofa", "pillow", "table", "lamp", "tv"],
    "chair": ["chair", "table", "desk", "lamp"],
    "armchair": ["armchair", "table", "sofa", "lamp"],
    "table": ["table", "chair", "sofa", "lamp"],
    "desk": ["desk", "chair", "lamp", "tv"],
    "door": ["door", "hallway", "wall", "lamp"],
    "stairs": ["stairs", "railing", "door", "hallway"],
    "sink": ["sink", "mirror", "cabinet", "toilet", "door"],
    "toilet": ["toilet", "sink", "mirror", "door"],
    "bathtub": ["bathtub", "shower", "sink", "toilet"],
    "counter": ["counter", "cabinet", "sink", "refrigerator", "stool"],
    "refrigerator": ["refrigerator", "counter", "cabinet", "stove"],
    "washing machine": ["washing machine", "sink", "cabinet", "door"],
    "tv": ["tv", "sofa", "table", "desk", "chair"],
    "hallway": ["hallway", "door", "picture", "lamp"],
}


def default_scene_prior_for_object(canonical_obj: str) -> Set[str]:
    """Return typical co-occurring indoor objects around `canonical_obj`."""
    if canonical_obj in _INDOOR_PRIORS:
        return set(_INDOOR_PRIORS[canonical_obj])
    return {canonical_obj, "door", "chair"}


def heuristic_extract_goal_from_instruction(
    instruction: str,
    canonicalizer: LabelCanonicalizer,
) -> str:
    """Extract the last mentioned indoor landmark from a natural-language instruction."""
    text = instruction.lower()
    matches: List[Tuple[int, str]] = []
    candidates = list(canonicalizer.base_vocabulary) + list(canonicalizer.synonyms.keys())
    for phrase in candidates:
        p_clean = phrase.strip().lower().replace("_", " ")
        if not p_clean:
            continue
        for m in re.finditer(r"\b" + re.escape(p_clean) + r"s?\b", text):
            matches.append((m.start(), canonicalizer.canonicalize(p_clean)))

    if matches:
        matches.sort(key=lambda item: item[0])
        return matches[-1][1]

    words = [w for w in re.findall(r"[a-z]+", text) if w not in {"stop", "wait", "turn", "left", "right", "walk", "move", "forward", "go", "and", "the", "to", "at", "in", "near", "by"}]
    return canonicalizer.canonicalize(words[-1]) if words else "door"
