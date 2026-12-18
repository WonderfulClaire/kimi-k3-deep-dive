<h1 align="center">Kimi K3 · Deep Dive &amp; Lab</h1>
<p align="center"><strong>From foundation-model computational mechanisms to runnable post-training experiments.</strong></p>
<p align="center">
  <a href="README.md">简体中文</a> · <strong>English</strong>
</p>
<p align="center">
  <a href="docs/foundation-models/README.md">Learning Route</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="reports/mechanisms/REPORT.md">Numerical Report</a> ·
  <a href="docs/experiments.md">Agent Lab</a> ·
  <a href="docs/foundation-models/sources.md">Primary Sources</a>
</p>

![Kimi K3 Lab: mechanisms, training, systems](docs/assets/foundation-lab.svg)

[![CI](https://github.com/WonderfulClaire/kimi-k3-deep-dive/actions/workflows/k3lab-ci.yml/badge.svg)](https://github.com/WonderfulClaire/kimi-k3-deep-dive/actions/workflows/k3lab-ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-00b7c7.svg)](LICENSE)

An independent technical study and executable learning lab for foundation-model research and engineering. Tracing the full path **token → memory state → depth aggregation → expert routing → training objective → system cost**, this repository breaks down Kimi K3 from primary sources into small-scale reference implementations, numerical equivalence checks, controlled interventions, and saved reports.

> Note: Detailed study notes and mechanism reports under `docs/` and `reports/` are written in Chinese; code, tests, CLI interfaces, and experiment manifests are in English.

## Where to Start

| Mechanisms & Derivations | Training & Systems |
| :--- | :--- |
| **[KDA: from Delta Rule to Chunked Solve](docs/foundation-models/01-kda.md)**<br>2D hand-worked examples, decay/write gating, lower-triangular solve, cross-chunk state carry | **[Pre-training & Systems](docs/foundation-models/04-pretraining-systems.md)**<br>Data & scaling, Per-Head Muon, parallel communication, mixed precision, numerical diagnostics |
| **[AttnRes: Selection Across Depth](docs/foundation-models/02-attnres.md)**<br>Pseudo-query, key RMSNorm, Full vs. Block aggregation, gradient paths | **[Post-training & Policy Distillation](docs/foundation-models/05-posttraining.md)**<br>SFT loss masking, policy ratios, KL, MOPD, and long-trajectory versioning |
| **[MoE: Routing & Load Balancing](docs/foundation-models/03-moe.md)**<br>Top-k, selection bias, Quantile Balancing thresholds, dispatch/combine, latent cost | **[Interview Walkthrough & Exercises](docs/foundation-models/06-interview-walkthrough.md)**<br>Connecting math, code, experiments, and systems trade-offs end to end |

Full index: [Foundation-Model Learning Route](docs/foundation-models/README.md) · [K3 Architecture Overview](docs/architecture.md) · [Source-by-Section Attribution](docs/foundation-models/sources.md).

## Run the First Mechanism Report on CPU

No API key or model weights required:

```bash
git clone https://github.com/WonderfulClaire/kimi-k3-deep-dive.git
cd kimi-k3-deep-dive
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,mechanisms]"
PYTHONPATH=src python scripts/run_mechanism_lab.py --out reports/mechanisms
pytest -q
```

The checked-in [mechanism report](reports/mechanisms/REPORT.md) and [raw JSON](reports/mechanisms/results.json) preserve inputs, seeds, configs, and exact outputs. Predict an outcome first, perturb one condition, and re-run:

- **KDA**: Does token-by-token recurrence match the chunked lower-triangular solve in **both forward outputs and analytic BPTT backward gradients**? Does perturbing future inputs leak into past outputs? What happens under `beta=0`, `beta=1`, and per-channel decay `alpha`?
- **AttnRes**: Why does a zero pseudo-query yield uniform averaging? How does `depth_attention_backward` split gradients across raw values vs. RMSNorm keys? How do Full and Block source sets diverge?
- **MoE**: Why does balancing bias enter expert selection only (not combine weights)? After balancing one batch, what happens on a shifted next batch? Does expert-major dispatch/combine match scalar per-token reference?
- **Per-Head Muon (`src/k3lab/mechanisms/muon.py`)**: How closely does 5-step quintic Newton-Schulz approximate the SVD polar factor? Under `100:10:1:0.1` cross-head gradient imbalance, why does full-matrix Muon starve small heads (`~19x` update norm ratio) while Per-Head Muon restores `~1.005x` balance?
- **MOPD & Policy Staleness (`src/k3lab/mechanisms/mopd.py`)**: On a bimodal target, how much invalid bridge mass does Forward KL hallucinate vs. Reverse KL (`~0.198` vs. `~1.6e-5`)? How does routed MOPD avoid single-teacher forgetting, and how does per-token policy drift collapse sequence-level ESS?
- **Systems cost ledger**: How do active parameters, resident weights, and logical communication payload separate? With fixed recurrent state, how does hybrid global-attention KV cache grow with sequence length?

Scope boundary: this track verifies small-dimension mechanisms and numerical equivalence. Parameter, cache, and payload formulas state their assumptions explicitly; GPU kernel speed and large-scale training gains require measurement on actual workloads.

## What K3 Addresses

| Dimension | Reported Design | Covered in This Repo |
| --- | --- | --- |
| Sequence | Hybrid KDA + Gated MLA | Memory capacity, causal chunking, prefill vs. decode cost |
| Depth | Attention Residuals | Depth softmax, source aggregation, Full / Block storage trade-offs |
| Width | Stable LatentMoE + Quantile Balancing | Routing scores, load balance, latent projection, expert parallelism |
| Training & Serving | Per-Head Muon, native multimodality, post-training QAT | Optimizer numerics, token weighting, precision formats, runtime state accounting |

The K3 v1 architecture table specifies **2.78T total parameters, 104.2B active parameters, 93 layers, 69 KDA + 24 MLA**. [Specs and versions](docs/foundation-models/sources.md) anchor directly to primary publications; standalone Kimi Linear efficiency results are attributed separately.

## Agentic Post-Training Lab

Runnable pipeline: **Model endpoint → harness → tool environment → trajectory → verifier → reward → SFT / GRPO → held-out evaluation**.

| Entry Point | Capabilities |
| --- | --- |
| [Experiment Protocol](docs/experiments.md) | Same-harness evaluation, history & tool-schema ablations, trajectories & manifests |
| [Training Guide](docs/training.md) | Verified trajectories → LoRA SFT → environment-owned GRPO |
| [Bounded AutoResearch](docs/autoresearch.md) | Dev allowlist search, config selection, single held-out harness evaluation |
| [Reward & Environment](src/k3lab/envs/minirepo.py) | Separates public-test signal, original tests, held-out tests, and file integrity |

```bash
export K3LAB_API_KEY="..."
export K3LAB_BASE_URL="https://your-openai-compatible-endpoint/v1"
export K3LAB_MODEL="your-model"
k3lab-eval --tasks experiments/tasks/repo_patch.jsonl --out runs/your-model.jsonl
k3lab-export-sft runs/your-model.jsonl --out data/verified_sft.jsonl
```

Endpoint evaluations use your configured model and server; training requirements are documented in the linked guides. CPU mechanism reports and model training/capability evaluations are recorded separately.

## Further Reading

- [Getting Started (API)](docs/getting-started.md) · [Self-Hosting](docs/self-hosting.md) · [Benchmarks Guide](docs/benchmarks.md) · [Limitations & Pitfalls](docs/limitations.md)
- [Source Code](src/k3lab/) · [Tests](tests/) · [Contributing](CONTRIBUTING.md) · [MIT License](LICENSE)
