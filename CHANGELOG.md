# Changelog

## 2026-11-20 — Coverage expansion (second review)

Prompted by a coverage review asking for pattern recognition and probabilistic inference, statistical learning theory, classical AI, and deeper GenAI/LLM material, plus a coverage matrix, a real-data capstone and diagnosis exercises.

### Added — 15 notebooks (all executed, all in the slow test suite)
| Part | Notebooks |
|---|---|
| **6 · AI foundations** | 23 Bayesian decision theory · 24 probabilistic graphical models · 25 statistical learning theory · 26 few labels, distribution shift, uncertainty (active/semi-supervised learning, importance weighting, CORAL, ensembles, conformal prediction, OOD) · 27 search and games (A\*, alpha–beta, MCTS) · 28 constraints, logic and planning (AC-3, DPLL, Prolog-style unification, STRIPS) |
| **7 · Modern GenAI** | 29 normalizing flows and flow matching (with reflow) · 30 conditional generation: CFG, latent diffusion, DiT, FD/precision/recall, editing · 31 LLM post-training: SFT, reward models and reward hacking, DPO, GRPO, pass@k, distillation · 32 agents: tool schemas, an MCP-style server, permission gates, prompt injection, context management, pass^k · 33 LLM serving: TTFT/TPOT, KV cache, continuous batching, paged attention, quantisation, speculative decoding · 34 self-supervised and multimodal: SimCLR, collapse, MAE, CLIP, a tiny VLM, hallucination · 35 distributed training: ring all-reduce, real DDP on CPU, mixed precision, ZeRO, tensor/pipeline parallelism |
| **Labs** | 36 diagnosis lab (11 cases + 3 mysteries) · 37 capstone on a real dataset (RAND Health Insurance Experiment) |

Every claim in these notebooks was checked against the code's actual output; where an experiment did not show the expected effect (e.g. plain self-training *lowering* accuracy, a DiT losing to an MLP at tiny scale, MAE probes below raw pixels), the text reports what happened and why rather than the textbook expectation.

### Added — notes and navigation
- **`AI_Foundations_Notes.md`** and **`GenAI_Engineering_Notes.md`**: interview-track notes for Parts 6–7, with cheat sheets, conditions for every claim, and rapid-fire questions. The GenAI notes end with a **dated review log** for fast-moving topics.
- **`COVERAGE.md`**: a coverage matrix scoring every topic on six dimensions (explained, derived, implemented, evaluated, practised, maintained) with depth labels (introduced / developed / advanced) and an explicit list of gaps.
- **Rendered key-equation tables** at the top of the ML, DL, NLP and RL notes. The plain-text cheat sheets are kept as they are (they are designed to be scanned in a terminal).
- Root and notebook READMEs describe Parts 6–7 and the labs.

### Tooling
- `tools/check_references.py` also checks `COVERAGE.md` (whose file names are abbreviated) and now only treats `*_Notes.md` files as reference targets.
- New test: every notebook source has a built notebook, and every notebook is listed in the notebook README and in `COVERAGE.md`.
- `notebooks/_src/build.py` saves partial outputs when a cell fails, to make debugging easier.

### Known limitations
- No internet or GPU in the build environment: LLM post-training uses a tiny GPT on two-digit addition, and the agents notebook uses a *simulated* LLM with controlled failure rates (an adapter for a real API is shown but not executed). Their mechanics are real; their numbers are illustrative.
- Serving measurements are CPU timings of a 3M-parameter model; the curve shapes carry over to GPUs, the absolute numbers don't.

## 2026-11-20 — Accuracy and reliability review

Prompted by an external review of the notes and code. Every item below was verified against the
code or a reference library before changing anything.

### Corrected statements in the notes
| Where | Was | Now |
|---|---|---|
| `ML_Interview_Notes.md` §2.2 (feature scaling) | a feature in millimetres gets a 1000× *larger* coefficient | values 1000× larger → coefficient 1000× **smaller**, so its L2 penalty shrinks a millionfold and it escapes regularization |
| `ML_Interview_Notes.md` §1.2, `DL_Interview_Notes.md` Part 3 (Adam) | without bias correction the first steps are "far too small" | they are too **large**: the uncorrected ratio is inflated by (1−β₁ᵗ)/√(1−β₂ᵗ) — 3.2× at step 1, ~6.5× near step 10. Explained as removing initialization bias in the moment estimates. ML notes are now the single authoritative explanation |
| `ML_Interview_Notes.md` §6.x (variational inference) | ELBO = E_q[log p(x,z)] − KL(q‖p), mixing two forms | E_q[log p(x,z)] − E_q[log q(z)], equivalently E_q[log p(x\|z)] − KL(q(z)‖p(z)) |
| `ML_Interview_Notes.md` §2.4 (calibration) | logistic regression is "well-calibrated by construction" | tends to be reasonably calibrated (proper scoring rule) but not guaranteed: misspecification, regularization, re-weighting and small samples distort it — check empirically |
| `ML_Interview_Notes.md` Part 5, `DL_Interview_Notes.md` Part 7 and rapid-fire (attention) | attention is "permutation-invariant" | unmasked self-attention is permutation-**equivariant**; invariance needs order-independent pooling |
| `ML_Interview_Notes.md` §2.3 (nested CV) | "required whenever you tune" | one valid option; tuning by CV on training data then evaluating once on an untouched test set is equally valid. Selection scores ≠ performance estimates |
| `ML_Interview_Notes.md` §4.x (PCA vs t-SNE) | PCA is "invertible" | exactly invertible only with all components kept; with components discarded, reconstruction is approximate and the lost variance is gone |
| `ML_Interview_Notes.md` Part 1 (CLT) | applies "regardless of the original distribution" | needs i.i.d. samples with **finite variance**; fails for Cauchy, converges slowly for heavy tails |

### Bugs fixed in the from-scratch code
| File | Bug | Fix |
|---|---|---|
| `ml_from_scratch.py` `silhouette_score` | a singleton cluster scored s(i) = 1 (e.g. 0.936 instead of 0.603), rewarding splitting off single points | singleton → s(i) = 0, matching scikit-learn |
| `ml_from_scratch.py`, `ml_from_scratch_part2.py` `r2_score` | constant target returned ≈ −2×10¹² | returns 1.0 if perfect else 0.0, scikit-learn's convention |
| `stats_from_scratch.py` `mann_whitney_u` | variance ignored ties, making p-values too large with tied data (0.078 vs 0.065) | tie-corrected variance; matches SciPy (`use_continuity=False`) |

None of these changed any demo output or any number quoted in the notes (the demos contain no singleton clusters, constant targets or ties).

### Added
- **`mlsys_from_scratch.py`** — the companion code `ML_System_Design_Notes.md` referenced but was missing: 9 demos, 24 components, pure Python, ~12 s, deterministic. Every "measured" number in the notes was updated to the code's real output (some changed substantially, e.g. LSH recall, batching latencies, canary catch rates; the leakage and skew demos were redesigned so the lessons are visible).
- **`tests/`** — 91 tests: edge cases vs scikit-learn/SciPy/NumPy, all 9 DL gradient checks (failures fail the run), system-design lessons, numbers-in-notes ↔ code output, documentation links, and slow tests that run every script and all 23 notebooks.
- **`.github/workflows/tests.yml`** — runs the tests on every push.
- **`requirements-lock.txt`** — exact versions everything was verified with (Python 3.13.18).
- **`tools/check_references.py`** — resolves every `§x.y` / `Part N` cross-reference to its heading.
- **`tools/make_toc.py`** — clickable Contents lists at the top of every notes file.

### Navigation
- Root README said "two parts" but listed five; now lists the system-design code and the test suite.
- `ML_Interview_Notes.md` study guide pointed to "Part 9 rapid-fire" (it is Part 7) and recommended the wrong parts for DL roles.
- Notebook README now says the churn dataset is **synthetic**, not "real".
- `notebooks/requirements.txt`: matplotlib ≥ 3.10 (notebooks 08–10 need it).

### Known gaps at the time (addressed in the coverage expansion above; equations partly, via key-equation tables)
- Equations in the notes were mostly plain-text code blocks rather than rendered LaTeX.
- There was no independent real-data capstone.
- Coverage gaps listed in the second review (classical AI, probabilistic graphical models, statistical learning theory, LLM post-training, agents, modern multimodal generation) were not yet filled.
