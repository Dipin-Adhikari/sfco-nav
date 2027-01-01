"""Multi-backend LLM client for SFCo-Nav supporting FREE APIs and FREE local Colab GPU models.

Supported providers (`cfg.llm.provider`):
  - 'auto'        : Automatically picks the first available free API key or local GPU model:
                    GEMINI_API_KEY -> GROQ_API_KEY -> OPENROUTER_API_KEY -> DEEPSEEK_API_KEY
                    -> OPENAI_API_KEY -> HF_TOKEN -> hf_local (CUDA GPU) -> rule_based.
  - 'gemini'      : Google AI Studio Free Tier (`gemini-2.5-flash` / `gemini-2.0-flash`).
  - 'groq'        : Groq Free Tier LPU API (`llama-3.3-70b-versatile`).
  - 'openrouter'  : OpenRouter Free `:free` models (`deepseek/deepseek-chat-v3-0324:free`).
  - 'huggingface' : HuggingFace Inference Router (`Qwen/Qwen2.5-72B-Instruct`).
  - 'hf_local'    : 100% Free local HuggingFace `transformers` LLM on Colab GPU
                    (`Qwen/Qwen2.5-3B-Instruct`), requiring ZERO API keys.
  - 'ollama'      : Local Ollama server (`http://localhost:11434/v1/chat/completions`).
  - 'deepseek'    : DeepSeek API (`deepseek-chat` / DeepSeek-V3.1 from Table IV).
  - 'openai'      : OpenAI API (`gpt-4o` from Tables I-IV).
  - 'rule_based'  : Deterministic zero-API, zero-GPU instruction parser for offline testing.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

from sfco_nav.llm.parsers import (
    default_scene_prior_for_object,
    heuristic_extract_goal_from_instruction,
)
from sfco_nav.perception.canonicalizer import LabelCanonicalizer


@dataclass
class LLMResponse:
    """Single LLM completion with exact token usage and wall-clock latency."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str
    provider: str


PROVIDER_PRESETS: Dict[str, Dict[str, str]] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "default_model": "gemini-2.5-flash",
        "env_key": "GEMINI_API_KEY",
        "alt_env_key": "GOOGLE_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "default_model": "llama-3.3-70b-versatile",
        "env_key": "GROQ_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "default_model": "deepseek/deepseek-chat-v3-0324:free",
        "env_key": "OPENROUTER_API_KEY",
    },
    "huggingface": {
        "base_url": "https://router.huggingface.co/v1/chat/completions",
        "default_model": "Qwen/Qwen2.5-72B-Instruct",
        "env_key": "HF_TOKEN",
        "alt_env_key": "HUGGINGFACEHUB_API_TOKEN",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/chat/completions",
        "default_model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1/chat/completions",
        "default_model": "gpt-4o",
        "env_key": "OPENAI_API_KEY",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1/chat/completions",
        "default_model": "qwen2.5:7b",
        "env_key": "",
    },
}


def estimate_text_tokens(text: str) -> int:
    """Fallback token estimator (~4 chars/token) when an endpoint omits token counts."""
    if not text:
        return 0
    return max(1, int(round(len(text) / 4.0)))


class BaseLLMClient:
    """Abstract text-only LLM interface for the Slow Planner."""

    provider_name: str = "base"
    model_name: str = "unknown"

    def complete(
        self,
        messages: Sequence[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> LLMResponse:
        raise NotImplementedError


class OpenAICompatibleRESTClient(BaseLLMClient):
    """Dependency-free REST client for Gemini, Groq, OpenRouter, HuggingFace, Ollama, DeepSeek, and OpenAI."""

    def __init__(
        self,
        provider: str,
        model: str = "",
        base_url: str = "",
        api_key: Optional[str] = None,
        api_key_env: str = "",
        timeout_s: float = 45.0,
        max_retries: int = 3,
        cache_responses: bool = False,
    ) -> None:
        preset = PROVIDER_PRESETS.get(provider, {})
        self.provider_name = provider
        self.model_name = model or preset.get("default_model", "gpt-4o")
        self.base_url = base_url or preset.get("base_url", "https://api.openai.com/v1/chat/completions")
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self.cache_responses = bool(cache_responses)
        self._cache: Dict[str, LLMResponse] = {}

        resolved_key = api_key
        if not resolved_key:
            for env_name in (api_key_env, preset.get("env_key", ""), preset.get("alt_env_key", "")):
                if env_name and os.environ.get(env_name):
                    resolved_key = os.environ[env_name].strip()
                    break
        self.api_key = resolved_key or ""

    def complete(
        self,
        messages: Sequence[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> LLMResponse:
        cache_key = ""
        if self.cache_responses:
            raw_sig = json.dumps(
                {"m": self.model_name, "msgs": list(messages), "t": temperature},
                sort_keys=True,
            )
            cache_key = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()
            if cache_key in self._cache:
                cached = self._cache[cache_key]
                return LLMResponse(
                    text=cached.text,
                    prompt_tokens=cached.prompt_tokens,
                    completion_tokens=cached.completion_tokens,
                    latency_s=0.0,
                    model=cached.model,
                    provider=cached.provider,
                )

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": list(messages),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": "SFCo-Nav/1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider_name == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/Dipin-Adhikari/llm_policy"
            headers["X-Title"] = "SFCo-Nav"

        body_bytes = json.dumps(payload).encode("utf-8")
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            req = urllib.request.Request(
                self.base_url,
                data=body_bytes,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw_body = resp.read().decode("utf-8")
                latency = time.perf_counter() - t0
                parsed = json.loads(raw_body)
                choice0 = (parsed.get("choices") or [{}])[0]
                msg = choice0.get("message") or {}
                content = str(msg.get("content") or "")

                usage = parsed.get("usage") or {}
                p_tok = int(usage.get("prompt_tokens") or 0)
                c_tok = int(usage.get("completion_tokens") or 0)
                if p_tok == 0:
                    p_tok = sum(estimate_text_tokens(m.get("content", "")) for m in messages)
                if c_tok == 0:
                    c_tok = estimate_text_tokens(content)

                out = LLMResponse(
                    text=content,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    latency_s=latency,
                    model=str(parsed.get("model") or self.model_name),
                    provider=self.provider_name,
                )
                if self.cache_responses and cache_key:
                    self._cache[cache_key] = out
                return out
            except urllib.error.HTTPError as err:
                err_body = ""
                try:
                    err_body = err.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                # Automatic Gemini model fallback if 2.5-flash is unavailable on user's tier
                if (
                    self.provider_name == "gemini"
                    and err.code == 404
                    and self.model_name == "gemini-2.5-flash"
                ):
                    self.model_name = "gemini-2.0-flash"
                    payload["model"] = self.model_name
                    body_bytes = json.dumps(payload).encode("utf-8")
                    continue
                last_err = RuntimeError(
                    f"LLM HTTP {err.code} from {self.provider_name} ({self.model_name}): {err_body[:400]}"
                )
                if err.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                break
            except Exception as err:
                last_err = err
                if attempt + 1 < self.max_retries:
                    time.sleep(1.0 * (2 ** attempt))
                    continue
                break

        assert last_err is not None
        raise last_err


class LocalHuggingFaceLLMClient(BaseLLMClient):
    """100% Free local GPU instruction-tuned LLM using `transformers` (e.g. Qwen/Qwen2.5-3B-Instruct on Colab)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-3B-Instruct",
        load_in_4bit: bool = False,
        device: str = "auto",
    ) -> None:
        self.provider_name = "hf_local"
        self.model_name = model_id
        self.load_in_4bit = bool(load_in_4bit)
        self._device_spec = device
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: Any = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._device_spec == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved = self._device_spec
        self._device = torch.device(resolved)

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        kwargs: Dict[str, Any] = {}
        if self._device.type == "cuda":
            kwargs["torch_dtype"] = torch.float16
            if self.load_in_4bit:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                kwargs["device_map"] = "auto"

        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        if "device_map" not in kwargs:
            self._model = self._model.to(self._device)
        self._model.eval()

    def complete(
        self,
        messages: Sequence[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> LLMResponse:
        self._lazy_load()
        import torch

        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt_str = self._tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_str = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"

        model_device = next(self._model.parameters()).device
        inputs = self._tokenizer(prompt_str, return_tensors="pt").to(model_device)
        p_tok = int(inputs.input_ids.shape[-1])

        if model_device.type == "cuda":
            torch.cuda.synchronize(model_device)
        t0 = time.perf_counter()

        do_sample = float(temperature) > 1e-3
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "do_sample": do_sample,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)

        with torch.no_grad():
            out_ids = self._model.generate(**inputs, **gen_kwargs)

        if model_device.type == "cuda":
            torch.cuda.synchronize(model_device)
        latency = time.perf_counter() - t0

        new_tokens = out_ids[0, p_tok:]
        c_tok = int(new_tokens.shape[-1])
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        return LLMResponse(
            text=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_s=latency,
            model=self.model_name,
            provider=self.provider_name,
        )


class RuleBasedFreeLLMClient(BaseLLMClient):
    """Zero-API, zero-GPU natural-language VLN parser that produces exact Fig. 3 JSON schemas.

    Extracts ordered landmarks and spatial skills ('up', 'down', 'through', 'approach', 'stop')
    directly from the instruction clauses + observed graph history, enabling instant offline
    verification and zero-cost smoke testing when neither an API key nor a GPU is present.
    """

    def __init__(
        self,
        canonicalizer: Optional[LabelCanonicalizer] = None,
        simulated_latency_s: float = 0.0,
    ) -> None:
        self.provider_name = "rule_based"
        self.model_name = "sfco-rule-planner-v1"
        self.canonicalizer = canonicalizer or LabelCanonicalizer()
        self.simulated_latency_s = float(simulated_latency_s)

    def _extract_ordered_steps(self, instruction: str) -> List[Tuple[str, str]]:
        clauses = [
            c.strip()
            for c in re.split(r"[,.;]|(?:\band\s+then\b)|(?:\bthen\b)|(?:\band\b)", instruction.lower())
            if c.strip()
        ]
        vocab = list(self.canonicalizer.base_vocabulary) + list(self.canonicalizer.synonyms.keys())
        steps: List[Tuple[str, str]] = []

        for clause in clauses:
            found: List[Tuple[int, str]] = []
            for phrase in vocab:
                p_clean = phrase.strip().lower().replace("_", " ")
                if not p_clean:
                    continue
                for m in re.finditer(r"\b" + re.escape(p_clean) + r"s?\b", clause):
                    found.append((m.start(), self.canonicalizer.canonicalize(p_clean)))
            if not found:
                continue
            found.sort(key=lambda x: x[0])
            target = found[-1][1]

            if any(w in clause for w in ("down", "descend", "downstairs")) and target == "stairs":
                skill = "down"
            elif any(w in clause for w in ("up", "climb", "ascend", "upstairs")) and target == "stairs":
                skill = "up"
            elif any(w in clause for w in ("through", "enter", "exit", "into", "out of")) or target == "door":
                skill = "through" if target in ("door", "hallway") else "approach"
            elif any(w in clause for w in ("stop", "wait", "halt")):
                skill = "stop"
            else:
                skill = "approach"

            if not steps or steps[-1] != (target, skill):
                steps.append((target, skill))

        if not steps:
            goal = heuristic_extract_goal_from_instruction(instruction, self.canonicalizer)
            steps = [(goal, "stop")]
        else:
            last_obj, _ = steps[-1]
            steps[-1] = (last_obj, "stop")
        return steps

    def complete(
        self,
        messages: Sequence[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        user_msg = messages[-1]["content"] if messages else ""
        instr_m = re.search(r'Navigation Instruction:\s*"([^"]+)"', user_msg)
        instruction = instr_m.group(1) if instr_m else user_msg
        steps = self._extract_ordered_steps(instruction)
        cands = [obj for obj, _ in steps]
        final_obj = cands[-1]

        if "final_choice" in user_msg:
            payload: Dict[str, Any] = {
                "thought": f"Instruction traverses {cands} and concludes at {final_obj}.",
                "candidates": list(dict.fromkeys(cands)),
                "final_choice": final_obj,
            }
        elif "new_planning" in user_msg:
            hist_m = re.search(r"Previously Reached Subgoal Objects \(H_\{t-1\}\):\s*\[([^\]]*)\]", user_msg)
            reached_raw = hist_m.group(1) if hist_m else ""
            reached = [
                self.canonicalizer.canonicalize(x)
                for x in reached_raw.split(",")
                if x.strip() and "none yet" not in x.lower()
            ]
            rem = list(steps)
            for r_obj in reached:
                if rem and self.canonicalizer.matches(rem[0][0], r_obj) and len(rem) > 1:
                    rem.pop(0)
            next_obj, next_sk = rem[0]
            plan_txt = " -> ".join(f"{sk}({obj})" for obj, sk in rem)
            payload = {
                "thought": f"Completed {reached}; remaining route is {plan_txt}.",
                "new_planning": f"Execute sequence: {plan_txt}",
                "action": next_obj,
                "skill": next_sk,
            }
        else:
            # Subgoal Chain Generator: strip already-reached prefix from `steps`
            hist_in_rt = re.findall(r"([a-z_]+)\(([a-z_ ]+)\)", user_msg.lower())
            if hist_in_rt:
                rem = [(self.canonicalizer.canonicalize(obj), sk) for sk, obj in hist_in_rt]
            else:
                imm_m = re.search(r'Start `action_chain` with "([^"]+)"', user_msg)
                imm_obj = self.canonicalizer.canonicalize(imm_m.group(1)) if imm_m else steps[0][0]
                start_idx = 0
                for idx, (o_name, _) in enumerate(steps):
                    if self.canonicalizer.matches(o_name, imm_obj):
                        start_idx = idx
                        break
                rem = steps[start_idx:] or [(final_obj, "stop")]
            a_chain = [o for o, _ in rem]
            s_chain = [s for _, s in rem]
            g_chain = {
                f"Action{i + 1}": sorted(default_scene_prior_for_object(o))
                for i, o in enumerate(a_chain)
            }
            payload = {
                "thought": "Constructed imagined object graph priors for each remaining subgoal.",
                "action_chain": a_chain,
                "skill_chain": s_chain,
                "graph_chain": g_chain,
            }

        out_text = json.dumps(payload)
        p_tok = sum(estimate_text_tokens(m.get("content", "")) for m in messages)
        c_tok = estimate_text_tokens(out_text)
        latency = (time.perf_counter() - t0) + self.simulated_latency_s
        return LLMResponse(
            text=out_text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_s=latency,
            model=self.model_name,
            provider=self.provider_name,
        )


class MockScriptedLLMClient(BaseLLMClient):
    """Deterministic scripted LLM client for unit tests verifying exact call counts and edge cases."""

    def __init__(
        self,
        responder: Optional[Callable[[Sequence[Dict[str, str]], int], Dict[str, Any]]] = None,
        prompt_tokens_per_call: int = 250,
        completion_tokens_per_call: int = 80,
        simulated_latency_s: float = 0.05,
    ) -> None:
        self.provider_name = "mock"
        self.model_name = "mock-gpt-4o"
        self.responder = responder
        self.prompt_tokens_per_call = int(prompt_tokens_per_call)
        self.completion_tokens_per_call = int(completion_tokens_per_call)
        self.simulated_latency_s = float(simulated_latency_s)
        self.call_history: List[List[Dict[str, str]]] = []
        self._fallback = RuleBasedFreeLLMClient()

    def complete(
        self,
        messages: Sequence[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> LLMResponse:
        self.call_history.append([dict(m) for m in messages])
        if self.responder is not None:
            data = self.responder(messages, len(self.call_history))
            text = data if isinstance(data, str) else json.dumps(data)
        else:
            text = self._fallback.complete(messages, temperature=temperature, max_tokens=max_tokens).text

        return LLMResponse(
            text=text,
            prompt_tokens=self.prompt_tokens_per_call,
            completion_tokens=self.completion_tokens_per_call,
            latency_s=self.simulated_latency_s,
            model=self.model_name,
            provider=self.provider_name,
        )


def resolve_auto_provider() -> str:
    """Auto-detect the best freely available LLM backend in the current runtime."""
    env_priority = [
        ("GEMINI_API_KEY", "gemini"),
        ("GOOGLE_API_KEY", "gemini"),
        ("GROQ_API_KEY", "groq"),
        ("OPENROUTER_API_KEY", "openrouter"),
        ("DEEPSEEK_API_KEY", "deepseek"),
        ("OPENAI_API_KEY", "openai"),
        ("HF_TOKEN", "huggingface"),
        ("HUGGINGFACEHUB_API_TOKEN", "huggingface"),
    ]
    for env_var, prov in env_priority:
        if os.environ.get(env_var, "").strip():
            return prov

    try:
        import torch
        import transformers  # noqa: F401

        if torch.cuda.is_available():
            return "hf_local"
    except Exception:
        pass

    return "rule_based"


def build_llm_client(llm_cfg: Any, canonicalizer: Optional[LabelCanonicalizer] = None) -> BaseLLMClient:
    """Factory creating an LLM client from `cfg.llm`."""
    provider = str(llm_cfg.get("provider", "auto")).strip().lower()
    if provider == "auto":
        provider = resolve_auto_provider()

    if provider == "hf_local":
        hf_cfg = llm_cfg.get("hf_local", {})
        model_id = str(llm_cfg.get("model") or hf_cfg.get("model_id", "Qwen/Qwen2.5-3B-Instruct"))
        return LocalHuggingFaceLLMClient(
            model_id=model_id,
            load_in_4bit=bool(hf_cfg.get("load_in_4bit", False)),
            device=str(hf_cfg.get("device", "auto")),
        )

    if provider == "rule_based":
        return RuleBasedFreeLLMClient(canonicalizer=canonicalizer)

    if provider == "mock":
        return MockScriptedLLMClient()

    if provider in PROVIDER_PRESETS or provider == "openai_compat":
        eff_prov = "openai" if provider == "openai_compat" else provider
        return OpenAICompatibleRESTClient(
            provider=eff_prov,
            model=str(llm_cfg.get("model", "")),
            base_url=str(llm_cfg.get("base_url", "")),
            api_key_env=str(llm_cfg.get("api_key_env", "")),
            timeout_s=float(llm_cfg.get("timeout_s", 45.0)),
            max_retries=int(llm_cfg.get("max_retries", 3)),
            cache_responses=bool(llm_cfg.get("cache_responses", False)),
        )

    raise ValueError(f"Unsupported LLM provider: '{provider}'")
