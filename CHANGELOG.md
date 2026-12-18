# Changelog

## v1.3.0 — 2026-12-18

- Added `src/k3lab/mechanisms/muon.py`: 5-step quintic Newton-Schulz orthogonalization, exact SVD polar reference, full-matrix vs. Per-Head Muon cross-head starvation diagnostics, and multi-head ill-conditioned quadratic benchmark.
- Added `src/k3lab/mechanisms/mopd.py`: Forward KL vs. Reverse KL mode-covering/mode-seeking comparison on bimodal targets, routed Multi-Teacher On-Policy Distillation (MOPD), and long-trajectory policy staleness ESS / asymmetric clipping sweep.
- Added exact float64 reverse-mode VJPs `kda_recurrent_backward` and `depth_attention_backward`, verified against central finite differences on both recurrent and chunkwise KDA (`< 1e-7`).
- Regenerated `reports/mechanisms/REPORT.md` and `results.json` (`schema_version 1.1.0`) and expanded test suite to 111 passing pytest checks.

## v1.2.0 — 2026-12-18

- Added English `README_EN.md` with bilingual switcher.
- Added `Makefile` (`make setup`, `make test`, `make report`) and GitHub Codespaces `.devcontainer`.
- Added `CITATION.cff`, `SECURITY.md`, and Dependabot configuration.

## v1.1.0 — 2026-07-29

- Updated Kimi K3 technical-report specifications and source attributions.
- Published CPU NumPy mechanism verification suite (KDA, AttnRes, MoE, systems cost ledger) and Agentic Post-Training Lab (`k3lab`).

## v1.0.0 — 2026-07-28

- Initial release of Kimi K3 architectural deep dive and derivations.
