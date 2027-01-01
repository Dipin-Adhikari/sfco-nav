# SFCo-Nav (`llm_policy`)

Exact implementation of **SFCo-Nav: Efficient Zero-Shot Visual Language Navigation via Collaboration of Slow LLM and Fast Attributed Graph Alignment** (*Xiong et al., arXiv:2603.01477v1*).

## Architecture

1. **Slow LLM Planner (`sfco_nav/llm/`)**:
   - **Final Object Identifier ($f_{\text{goal}}$)**: Extracts the global destination object $o_{\text{goal}}$ from instruction $I$.
   - **Policy Analyzer ($f_{\text{policy}}$)**: Reasons over $(I, H_{t-1}, G_t^p)$ to produce high-level plan $R_t$ and immediate $(o_t, sk_t)$.
   - **Subgoal Chain Generator ($f_{\text{chain}}$)**: Generates $\mathcal{P}_t = [(o_{t+j}, sk_{t+j}, G_{t+j}^i)]_{j=0}^{N-1}$ with imagined object graphs.
2. **Fast Reactive Navigator (`sfco_nav/perception/` & `sfco_nav/navigator/`)**:
   - Single-view open-vocabulary detection (**Grounding-DINO**, `IDEA-Research/grounding-dino-tiny`) + RGB-D pinhole 3D projection into dynamic star-topology graph $G_t^p$ and persistent 3D spatial memory $G_{1:t}^p$.
   - Skill primitives (`approach`, `through`, `up`, `down`, `stop`) + greedy imagined-graph alignment exploration for both continuous Habitat 0.3.3 RGB-D and discrete R2R / REVERIE connectivity graphs.
3. **Slow–Fast Bridge (`sfco_nav/bridge/graph_alignment.py`)**:
   - Implements **Algorithm 1** ($P, Q$ $2\times 2$ probability matrices) and **Equations (5)–(10)** ($C_t = 1 - P(A)$), waking up the Slow LLM asynchronously only when $C_t \le \tau_C$.

## Free & Local LLM Backends (`llm.provider=auto`)

- **Zero-API Local Colab GPU (`llm.provider=hf_local`)**: Runs `Qwen/Qwen2.5-3B-Instruct` directly on Colab GPU alongside `IDEA-Research/grounding-dino-tiny` (no API key required).
- **Free Cloud APIs**: Export any one of:
  - `GEMINI_API_KEY` (Google AI Studio free tier -> `gemini-2.5-flash`)
  - `GROQ_API_KEY` (Groq free tier -> `llama-3.3-70b-versatile`)
  - `OPENROUTER_API_KEY` (OpenRouter free tier -> `deepseek/deepseek-chat-v3-0324:free`)
  - `HF_TOKEN` (HuggingFace Inference Router -> `Qwen/Qwen2.5-72B-Instruct`)
- **Local Ollama**: `llm.provider=ollama` (`http://localhost:11434/v1/chat/completions`)
- **Offline CPU Smoke-Test**: `llm.provider=rule_based`

## Quick Start

### 1. Run Unit & Integration Tests
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Offline Multi-Room Verification & `SF-Nav` Token Comparison
```bash
python3 scripts/run_sfco_nav.py --mode synthetic --compare-sf-nav
```

### 3. Reproduce Paper Ablations (Table III $\tau_C$ Sweep & Table IV Module Matrix)
```bash
python3 scripts/run_sfco_nav_ablations.py --mode synthetic --study all
```

### 4. Continuous Habitat 0.3.3 RGB-D Evaluation + Saved `.mp4` Videos
```bash
python scripts/run_sfco_nav.py \
  --profile configs/colab_hm3d.yaml \
  --mode habitat \
  --data-root /path/to/data \
  --num-episodes 10 \
  --save-video-dir results/videos \
  --live-preview-path /tmp/sfco_live_preview.jpg \
  --compare-sf-nav
```

### 5. Discrete R2R / REVERIE Benchmark Evaluation
```bash
python scripts/run_sfco_nav.py \
  --mode discrete \
  --dataset-json /path/to/R2R_val_unseen.json \
  --connectivity-dir /path/to/connectivity \
  --save-video-dir results/videos \
  --compare-sf-nav
```

### 6. Google Colab GPU Notebook (Live Inline Preview + `.mp4` Playback)
Open `notebooks/sfco_nav_colab.ipynb` in Google Colab (T4 / L4 / A100):
- **Cell 5** streams a **live inline camera + HUD monitor** (ego RGB + Grounding-DINO 2D boxes, depth map, top-down trajectory minimap, Slow/Fast trigger badge, and confidence $C_t$ bar) at every step while recording `.mp4` videos to `MyDrive/llm_policy/sfco_nav_results/videos/`.
- **Cell 6** embeds an inline HTML5 `<video>` player to replay saved `.mp4` episodes directly inside the notebook.
