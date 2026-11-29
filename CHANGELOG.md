# Changelog

## 2026-11-29 — Equations and prices render in Jupyter

### Fixed
- **Display equations showed as raw LaTeX in Jupyter.** The former notes used GitHub's ```` ```math ```` fences, which Jupyter shows as a code block. All 49 such blocks (19 interview-prep notebooks) are now `$$ … $$`, which Jupyter renders with MathJax. Checked in JupyterLab.
- **Prices were rendered as maths.** In Jupyter, `$3 / $15` is read as an equation. Prices in interview-prep notebooks 05.08 and 10.03 and in course notebooks 09, 10, 32 and 36 are now written `\\$3`, the only form JupyterLab displays as a literal dollar sign (checked against `\$`, `&#36;` and `<span>$</span>`, which all still became maths).
- Tests and tools now ignore Jupyter's `.ipynb_checkpoints` folders (opening a notebook in Jupyter creates them, and they were being counted as extra copies); added a `.gitignore`.
- The completeness test treats the two equation fences and the escaped dollar as the same content; the notes' fingerprints were re-taken in that form after the content had been verified against the originals.


## 2026-11-28 (later still) — Interview material moved into notebooks, organised by algorithm

### Changed
- All interview material is now in **`interview_prep/`: 118 Jupyter notebooks in 10 tracks** (linear algebra and calculus; probability and statistics; classical ML; deep learning; NLP, LLMs and GenAI engineering; RL; ML system design; AI foundations; specialised topics; AI system design), one per algorithm or topic, plus `00_START_HERE.ipynb`. Each notebook holds the relevant notes sections and the matching from-scratch code and demos.
- The 15 notes files (`*_Notes.md`, ≈ 9,000 lines) and 9 from-scratch scripts (`*_from_scratch*.py`, ≈ 17,500 lines) were moved **verbatim** and then removed. Every moved cell records its original file and line; `tests/test_interview_prep.py` rebuilds each original file from the cells and checks it against a fingerprint taken before removal (ignoring blank lines, trailing spaces and link targets), so nothing was lost or altered.
- Code that a notebook builds on is loaded from its sibling notebooks by a short setup cell (definition cells are tagged `defs`), so each notebook runs on its own; the scripts' shared utilities and cross-section dependencies were resolved automatically.
- Links inside the notes now point to the new notebooks; old-style references (`ML_Interview_Notes.md` §3.6, `Advanced_Topics_Notes.md` Part 8) resolve through `interview_prep/reference_map.json` and the table in `00_START_HERE.ipynb`, and `tools/check_references.py` checks them.
- Course notebooks' "Going deeper / interview prep" lines, the READMEs and COVERAGE's Notes column now link straight to the interview-prep notebooks.
- Tests load the from-scratch code from the notebooks (`tests/conftest.py: load_script`); the slow suite executes every interview-prep notebook with code instead of the scripts. `tools/make_toc.py` (Contents lists for the notes files) was removed; the CI timeout for the slow suite was raised to 5 hours.


## 2026-11-28 (later) — AI system design notes

### Added
- `AI_System_Design_Notes.md`: an answer framework for LLM system-design interviews; building blocks (AI gateway and routing, context assembly, prefix/exact/semantic/retrieval caches, agent memory, tools and MCP, loop control, durable execution, sandboxing and prompt-injection defence, guardrails, observability, eval-gated CI/CD, multi-tenancy); back-of-envelope cost, latency and KV-memory arithmetic; contextual retrieval, ColBERT, ColPali and query routing; tree of thought and DSPy; diffusion LLMs, on-device models and realtime voice agents; ten worked case studies; EU AI Act timeline after the 2026 digital omnibus, NIST AI RMF, ISO 42001; framework landscape; behavioural questions; rapid-fire questions. Written after comparing the course with the topics of the open-source *AI System Design Guide* (ombharatiya/ai-system-design-guide); no text was copied.


## 2026-11-28 — Part 13: modern attention and reasoning; RAG in production; GNN notes

### Added
- **54 · Modern attention and long context**: KV-cache sizing and GQA (= SDPA `enable_gqa`); multi-head latent attention with the absorption identity checked numerically and the RoPE conflict shown; a multi-query associative recall (MQAR) test bench; sliding-window and local/global hybrids; a DSA-style lightning indexer trained to imitate dense attention; Mamba-2 state-space duality (recurrence = masked attention); additive vs delta-rule memories; trained comparisons of full, sliding-window, scalar-decay, Gated DeltaNet and hybrid models at two state sizes and three lengths; Sinkhorn-constrained residual mixing (mHC); RoPE extrapolation with PI, NTK scaling and YaRN, with and without fine-tuning.
- **55 · Training reasoning (chain of thought)**: direct vs CoT SFT by problem length; GRPO on top of the CoT model with outcome vs process rewards; faithfulness by corrupting a step; self-consistency vs pass@k; a mixed-format model with length-penalised RL; exercises on depth, RL without KL and rejection-sampling distillation.
- `Advanced_Topics_Notes.md` §8.6a: QSA, CSA/HCA, CSA2 and CED (notes only, from the papers).
- **40 · RAG in production** (sections 10–11): incremental indexing keyed by content hashes; stale answers before re-indexing; new vocabulary invisible to a frozen embedder; golden sets from simulated logs (deduplication, stratification); paired-bootstrap regression gates with per-slice checks; versioning the golden set; exact-match routing for identifiers.
- `Graph_Neural_Networks_Notes.md` (closes the "GNN notes" gap); `Advanced_Topics_Notes.md` Parts 8–9 and rapid-fire questions; `GenAI_Engineering_Notes.md` §11.6a; COVERAGE section; README entries.

### Findings worth knowing (stated in the notebooks)
- A learned indexer let attention read one token per query at 0.990 recall — but only after it was given the same local context as the attention layer; a token-only indexer reached 0.264 at top-8.
- With a 2,048-number state Gated DeltaNet recalled 32 pairs at 4× the training length; with 512 numbers every recurrent model failed (0.32–0.60) while a hybrid with one attention layer was perfect.
- Scalar-decay (Mamba-2-style) layers solved recall at the trained length but forgot across filler (0.02 at length 256).
- On a frozen v1 golden set, dense-only retrieval looked like a significant win; on a versioned set it scored 0 on questions about content added later. RRF hybrid buried BM25's rank-1 hit for new error codes at rank 12.
- CoT took 4-term sums from 0.163 to 0.777 at the same depth, but GRPO did not improve the CoT model (0.757) and could not start from a ≈3%-accurate one; length-penalised RL switched reasoning off rather than learning when to use it; verified self-generated chains trained a fresh model from 0.010 to 0.463 on 4-term sums.
- Position interpolation and YaRN extended the toy model's context 4× without fine-tuning; the notes explain why that is easier than in language models.


## 2026-11-27 — Part 12: efficient architectures, speech and classical methods (batch 4 of the coverage plan)

### Added
- **51 · Efficient and modern architectures**: the online softmax and FlashAttention-style tiled attention (= standard attention; vs `scaled_dot_product_attention`); Mixture of Experts with top-k routing and the Switch load-balancing loss, compared with dense networks at equal active and equal total compute; state-space models (recurrence = FFT convolution, state vs KV-cache memory, selective Δ as in Mamba); unstructured, structured and gradual pruning and a sparse-matmul timing; knowledge distillation on the same data vs an unlabelled transfer set; SVD low-rank layers; depthwise-separable convolutions.
- **52 · Speech and audio**: source–filter vowel synthesis from Peterson–Barney formants; autocorrelation pitch (vs librosa's YIN) and octave errors; LPC by Levinson–Durbin (= a direct Toeplitz solve) and formant estimation; mel filterbank, log-mel and MFCCs (= librosa); vowel classification across pitch-only, tract-length-only and combined speaker shifts; noise augmentation and SpecAugment; a CNN + GRU CTC recogniser with phone error rate.
- **53 · Classical methods round-up**: Apriori (= mlxtend) with support, confidence and lift; Kaplan–Meier, log-rank and Cox regression (= statsmodels) with the C-index; a linear-chain CRF (forward algorithm checked by brute force, Viterbi, autograd training; vs python-crfsuite) with context and word-only features; EKF vs particle filter on the univariate growth model; a genetic algorithm for knapsack (vs dynamic programming and greedy), evolution strategies vs differential evolution vs gradient descent on Rastrigin; a Mamdani fuzzy controller (vs scikit-fuzzy).
- `Advanced_Topics_Notes.md` Parts 5–7, cheat-sheet rows and rapid-fire questions; COVERAGE section (CRFs now implemented; speech analysis covered); README entries; requirements (`librosa`, `mlxtend`, `python-crfsuite`, `scikit-fuzzy`).

### Findings worth knowing (stated in the notebooks)
- Distilling a 16-unit student on the same 150 labelled images made it *worse* (0.765 → 0.659); distilling on 1,257 unlabelled images helped both students. For the tiny student T = 1 beat T = 2 and 8.
- Gradual pruning made no difference at 95% sparsity with an equal fine-tuning budget, but helped at 98%. A 95%-sparse matrix in PyTorch's sparse format multiplied far slower than the dense one.
- Without load balancing, 3 of 8 experts received no inputs; the auxiliary loss spread the load evenly and slightly improved accuracy.
- MFCCs transferred best across a pitch shift but *worst* across a vocal-tract-length shift: they remove pitch, not formant scaling.
- SpecAugment cost clean accuracy on the small vowel CNN and made noise-augmented training worse; noise augmentation was the effective fix.
- The first synthetic glottal source (Hann-shaped pulses) had too little high-frequency energy for LPC to find F2/F3; an impulse train through a one-pole low-pass fixed it. `librosa.lpc` uses Burg's method, so it is not a reference for the autocorrelation method.
- With neighbouring-word features an independent tagger was already perfect; the CRF's advantage appeared only with current-word features (entity F1 0.710 → 0.911, 54 → 0 invalid tag pairs).
- On this knapsack instance the greedy value/weight heuristic was already optimal; the GA reached 98.5% of the optimum after 300 generations.
- A planted 80%-confidence rule on an item in < 1% of baskets was invisible at 5% minimum support.

## 2026-11-27 — Part 11: deep RL, Bayesian ML and trustworthy ML (batch 3 of the coverage plan)

### Added
- **48 · Deep reinforcement learning**: CartPole physics from scratch (= gymnasium); Baird's counterexample (off-policy divergence vs on-policy convergence); DQN with replay and target networks, each ablated over 3 seeds; the maximisation bias in isolation and Double DQN; A2C vs PPO vs unclipped multi-epoch updates with per-batch KL; behaviour cloning vs DAgger; offline DQN vs a CQL penalty on logged data.
- **49 · Bayesian machine learning**: conjugate Bayesian linear regression (= ridge); Gaussian processes from scratch (= scikit-learn), kernels, marginal likelihood, interval coverage and O(n³) cost; Metropolis–Hastings and HMC with ESS and R-hat (vs emcee); mean-field vs full-covariance VI and Laplace; deep ensembles and MC dropout; Bayesian optimisation with expected improvement vs random search and Optuna's TPE.
- **50 · Trustworthy ML**: FGSM and PGD attacks, adversarial training, transfer attacks; loss-threshold membership inference; Laplace mechanism; DP-SGD from scratch with Google's RDP accountant at two dataset sizes; FedAvg on IID vs non-IID clients and FedProx; group fairness metrics, proxies, biased labels, post-processing and the impossibility result on synthetic lending data; catastrophic forgetting, replay and EWC; ECE and temperature scaling.
- `Advanced_Topics_Notes.md` (cheat sheet, Parts 1–3, rapid-fire questions); COVERAGE section; README entries; requirements (`gymnasium`, `emcee`, `dp-accounting`).

### Findings worth knowing (stated in the notebooks)
- Removing DQN's target network made Q-values reach ~10⁹ and the policy worse than random on all three seeds.
- No consistent overestimation was measured for DQN on CartPole; the maximisation bias is shown in a controlled demo instead.
- A GP's 95% intervals covered only ~70% of new points: the noise was under-estimated from 24 points, and a zero-mean RBF kernel can't follow a linear trend.
- MC dropout's uncertainty barely changed away from the data in our 1-D example; the ensemble's rose but stayed far below the GP's.
- DP-SGD cost several accuracy points at ε ≈ 0.4 with 500 examples and under one point at ε ≈ 0.12 with 5,000.
- EWC didn't prevent forgetting in the class-incremental setting; a 200-image replay buffer did.
- Behaviour cloning recovered the expert from 70%-random data because the noise was unbiased.

## 2026-11-27 — Part 10: computer vision (batch 2 of the coverage plan)

### Added
- **45 · Vision architectures and transfer learning**: gradient flow through deep plain vs residual stacks; a 22-layer plain CNN that doesn't train vs the same depth with skips (99.7%); a miniature ResNet with stages; a Vision Transformer from scratch (patch projection verified as a strided conv); CNN vs ViT at 600 and 6,000 images; transfer to new classes with 5/20/100 labels per class (scratch, linear probe, fine-tune, discriminative learning rates); vanilla gradients, SmoothGrad and Grad-CAM catching a planted watermark shortcut; an Adebayo-style sanity check.
- **46 · Object detection and segmentation**: IoU and GIoU; greedy NMS (= OpenCV); AP, mAP@0.5 and COCO mAP from scratch (= pycocotools to 3 decimals); anchors and k-means anchors; a CenterNet-style detector (mAP@0.5 0.926); U-Net with and without skips; instance segmentation by centre-offset grouping vs connected components on touching objects (91.2% vs 62.5% recovered); mask AP.
- **47 · OCR, pose, tracking, depth, 3-D and video**: a CRNN with CTC (our forward algorithm = `F.ctc_loss`); pose heatmaps vs regression (equal on seen positions; 0.999 vs 0.055 PCK on unseen positions); SORT-style tracking with MOTA and ID switches in slow and fast scenarios; stereo block matching vs OpenCV (coverage and accuracy reported separately); monocular depth; triangulation (= `cv2.triangulatePoints`) and the Z² error growth; PointNet's permutation invariance; per-frame vs 3-D CNN vs optical-flow video classification.
- `Computer_Vision_Notes.md` (cheat sheet, Parts 1–3, rapid-fire questions); COVERAGE section (the "CV beyond classification" gap is closed); README entries; `pycocotools` requirement.

### Findings worth knowing (stated in the notebooks)
- Residual connections stop gradients vanishing but not growing — hence BatchNorm and near-zero initialisation of residual branches.
- Fine-tuning a pretrained backbone at the new head's learning rate did worse than a frozen linear probe with 5 labels per class.
- Removing duplicate suppression cost only 1.6 mAP points: AP is forgiving of low-scored duplicates, a fixed operating threshold is not.
- The Kalman motion model only helped tracking when objects moved fast relative to the matching gate.
- OpenCV's stereo matchers trade coverage for reliability; counting their "no estimate" pixels as errors would be unfair.

## 2026-11-27 — Part 9: signal and image processing (batch 1 of the coverage plan)

First of four batches closing the gaps found in a coverage audit (signal and image processing, computer vision beyond classification, deep RL, Bayesian and trustworthy ML, efficient architectures, speech, classical extras).

### Added
- **43 · Digital signal processing**: sampling, Nyquist and aliasing, quantisation (measured vs 6.02b + 1.76 dB), convolution and LTI systems, the convolution theorem, DFT and radix-2 FFT from scratch, frequency resolution, windowing and leakage, windowed-sinc FIR design (matches `firwin`), IIR filters and a from-scratch difference equation (matches `lfilter`), z-transform, poles, zeros and stability, zero-phase filtering, notch filters, STFT and spectrograms, matched filtering and autocorrelation, resampling, a Haar DWT (matches PyWavelets) and wavelet denoising, Wiener filtering and a constant-velocity Kalman filter.
- **44 · Digital image processing**: colour spaces and chroma subsampling, histogram equalisation and CLAHE, 2-D filtering from scratch (matches `scipy.ndimage`), separable Gaussian, median and bilateral filters, Sobel and a from-scratch Canny scored against true boundaries, 2-D FFT and notch removal of periodic noise, Otsu (from scratch), morphology, connected-component labelling and marker watershed on the coins image, interpolation, rotation (matches skimage) and aliasing, Harris corners, HOG, SIFT matching with the ratio test and RANSAC, a Hough line transform (matches skimage), TV/non-local-means/wavelet denoising, Wiener and Richardson–Lucy deconvolution, the 8×8 DCT and a JPEG-style codec (matches Pillow's PSNR), Gaussian and Laplacian pyramids.
- `Signal_and_Image_Processing_Notes.md` (cheat sheet, Parts 1–2, rapid-fire questions); COVERAGE section; README entries; requirements (`PyWavelets`, `scikit-image`, `opencv-python-headless`, `Pillow`).

### Findings worth knowing (stated in the notebooks)
- A global Otsu threshold on the coins image gives the right count (24) from a wrong segmentation — one region is several coins merged with background; marker watershed gives 24 coin-sized regions.
- Repeated bilinear rotation blurs more than nearest neighbour by PSNR; bicubic is best.
- db4 wavelet shrinkage rings at jumps; Haar keeps steps best.
- Richardson–Lucy improves on the blurred input only with early stopping; Wiener deconvolution wins on this Gaussian-noise example.

## 2026-11-27 — Part 8: applied LLM engineering (the "50 most-asked GenAI concepts")

Prompted by a request to cover all current GenAI/LLM interview topics — including context engineering, loop engineering and agent harnesses, graphs and ontologies — checked against a list of 50 commonly asked concepts.

### Added — notebooks
- **38 · Prompting, decoding and structured outputs**: encoder vs decoder masks, the context window, temperature/top-k/top-p/min-p, streaming and TTFT, in-context learning measured against least squares (Garg et al.), chain-of-thought vs direct answers on the same model and budget, reasoning budgets, chat templates and the instruction hierarchy, JSON Schema validation, constrained decoding from scratch, tool-calling round trips.
- **39 · Context engineering and agent patterns**: a budgeted context builder, a lost-in-the-middle simulation, prompt caching with real KV reuse and cache-friendly prompt layouts, model routing vs cascades, workflows vs agents, ReAct, plan-then-execute, episodic memory, multi-agent hand-off loss, human-in-the-loop thresholds, and **loop engineering** (verifiers, hooks, progress files, fresh-context checkers, worktree isolation) measured on a simulated coding agent.
- **40 · Advanced RAG and evaluation**: chunking strategies, HNSW from scratch vs hnswlib vs FAISS (IVF and flat), BM25 + dense hybrid with RRF, a learned reranker, query rewriting (expansion, multi-query, HyDE), citation verification, agentic multi-hop RAG, and context precision/recall, faithfulness and answer relevancy.
- **41 · LLMOps**: fine-tuning vs RAG on trained, new and updated facts, hallucination measured, LoRA with merging, QLoRA with NF4 from scratch, eval sets with paired tests and a regression gate, LLM-as-judge biases and Cohen's κ, tracing from scratch and with the OpenTelemetry SDK (GenAI conventions), PII redaction, an injection classifier tested on unseen attack styles, the OWASP Top 10 for LLM applications (2025).
- **42 · Knowledge graphs and ontologies**: a triple store and pattern matching from scratch, RDF/SPARQL (rdflib), RDFS/OWL reasoning from scratch and with owlrl, inconsistency detection, SHACL validation (pyshacl), shortest paths, PageRank (checked against networkx), communities, TransE link prediction with filtered MRR/Hits@k, entity resolution, GraphRAG vs vector RAG on multi-hop and aggregate questions.

### Added — notes and indexes
- `GenAI_Engineering_Notes.md` Parts 9–12 (one per notebook topic) and **Part 13: the 50 most-asked GenAI interview concepts**, each with a one-line answer and pointers to the notebook section and notes.
- `AI_Foundations_Notes.md` §6.7: knowledge representation, ontologies, description logics, OWL 2 profiles, open-world semantics.
- Review-log entry for 2026-11-27 with primary links (OWASP 2025, OpenTelemetry GenAI conventions, Liu et al., Garg et al., ReAct, HNSW, RRF, HyDE, RAGAS, Zheng et al., QLoRA, GraphRAG, SHACL).
- COVERAGE rows for every new topic; the knowledge-representation gap is closed.
- Requirements: `jsonschema`, `hnswlib`, `faiss-cpu`, `opentelemetry-sdk`, `rdflib`, `owlrl`, `pyshacl` (versions in `requirements-lock.txt`).

### Limits
- No real LLM is available here (huggingface.co is blocked), so these notebooks use tiny transformers trained in the notebook or clearly labelled simulations (a long-context reader, an LLM judge, a coding agent). They demonstrate mechanisms and how to measure them; magnitudes will differ on real models.

## 2026-11-21 — Third review: R² scale bug, capstone rigour, notebook/source drift, review log

### Fixed
- **`r2_score` (both `ml_from_scratch.py` and `ml_from_scratch_part2.py`)** treated any target with variance below an absolute `EPS = 1e-12` as constant, so `y = [1e-7, 2e-7, 3e-7]`, `p = [0, 0, 0]` returned 1.0 (scikit-learn: −6.0). Constancy is now tested exactly (`all(a == y[0] for a in y)`), which is scale-free; the perfect-prediction case of a constant target is also tested exactly. New tests check the reported case and that R² is unchanged when targets and predictions are rescaled together (scales 1e−12 … 1e9), always matching scikit-learn. Demo outputs are unchanged.
- **Notebook 30** was saved before its source's interpretation of the DiT result was corrected (the rendered notebook said "same range"; the source and the numbers say the DiT is clearly behind the MLP). Rebuilt; the text now points at the Fréchet distances it relies on.
- **New test `test_notebook_matches_its_source`**: every saved notebook must contain exactly the cells (type and text) its `_src` file produces. Previously only matching file names were checked. This found notebook 30 and nothing else.

### Changed — capstone (notebook 37)
- **Real person IDs.** The person identifiers (`zper`) are now taken from the same 20,190-row extract distributed with the R package `sampleSelection` (`notebooks/data/rand_hie_ids.csv`, regenerated by `notebooks/data/fetch_rand_hie_ids.py`, which checks row alignment). The old "consecutive identical features" heuristic is kept only as an exercise in checking an inferred grouping against the truth: it merges two or more real people in 8.9% of its groups (19% of rows).
- **Families.** Neither source has family IDs, although families were the unit of randomisation. The notebook builds an *approximate* family (consecutive person IDs sharing plan, site, family size and income; it matches the recorded family size 72% of the time), splits and cross-validates by it, and labels it throughout as an illustrative, unverified grouping.
- **Causal uncertainty at the unit of assignment.** Standard errors are now reported clustered by person, by approximate family, and by plan × site cell (which contains whole families; conservative, 70 clusters), plus a bootstrap over approximate families. The interval widens at each coarser level; the text says the exact width depends on a family grouping that could only be approximated, and points to the original ICPSR 6439 files for a definitive analysis.
- Wording: "held-out people" → "held-out families"; grouped CV is described as removing the leaks you can identify (less optimistic), not as "honest".

### Changed — freshness
- **`GenAI_Engineering_Notes.md` Part 8** is now a dated log with primary-source links, the library versions looked up on the review date, what was checked for each topic, what changed as a result, and what was *not* re-checked.
- **MCP**: the current specification revision is 2026-07-28, which removed the `initialize` handshake. Notebook 32's server and harness now use the 2026-07-28 message shapes (`server/discover`, per-request `_meta` with the protocol version, `resultType`, list cache hints, protocol vs tool-execution errors); §3.2 of the notes was updated.

### Not done (needs network access this environment does not have)
- A project with a real pretrained LLM (baseline vs RAG vs fine-tuning, held-out evaluation, latency/cost, failure analysis). Downloads from huggingface.co are blocked here, and no model API is configured.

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
