# Coverage Matrix

What this repository teaches, and how thoroughly. A topic *appearing* somewhere isn't the same as being *taught*, so each topic gets a separate mark for six kinds of evidence:

| Dimension | Evidence required for ✅ |
|---|---|
| **Explained** | intuition, terminology and a worked example |
| **Derived** | the equations, their assumptions, and a derivation where one is appropriate |
| **Implemented** | runnable code: from scratch (🐍/🔢) and/or a library (📦) |
| **Evaluated** | appropriate metrics, a comparison with a baseline or library, and at least one failure case |
| **Practised** | exercises with worked solutions |
| **Maintained** | executed by the test suite (`pytest -m slow` runs every notebook and script), primary references named, last reviewed date |

✅ = meets the bar · ◐ = partial (e.g. explained but only sketched, or implemented without a failure case) · — = not covered.
**Depth:** **I** = introduced (know what it is), **D** = developed (can implement and evaluate it), **A** = advanced (can debug it and reason about its limits).

Where to find each topic: **NB** = notebook number in `notebooks/`; **Notes** = interview-track file and part/section; **Code** = companion `*_from_scratch.py`.

Last reviewed: **2026-11-28**, against the tested environment in `requirements-lock.txt` (Python 3.13).

---

## Foundations

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Python / NumPy / pandas primer | 00 | — | — | ✅ | — | ✅ | ◐ | ✅ | ✅ | I |
| Probability, distributions, LLN/CLT (with conditions) | 13 | Probability_Statistics Parts 1–2 | stats | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Estimation, MLE/MAP, confidence intervals, bootstrap | 13 | Probability_Statistics Parts 3–4 | stats | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Hypothesis tests, power, multiple testing, A/B tests | 13, 22 | Probability_Statistics Parts 5–6 | stats, mlsys | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Linear algebra (SVD, eigen, conditioning) | 14 | Linear_Algebra | linear_algebra | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Calculus, gradients, Hessians, optimisation | 14 | Calculus | calculus | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Information theory (entropy, KL) | 13, 02 | ML §1.5 | ml | ✅ | ✅ | ◐ | ◐ | ◐ | ✅ | D |

## Pattern recognition and probabilistic inference

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Bayes classifier, Bayes error, minimum-risk decisions | 23 | AI_Foundations Part 1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Reject option, error–reject curves | 23 | AI_Foundations §1.4 | — | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |
| LDA / QDA / Gaussian NB, generative vs discriminative | 04, 23 | AI_Foundations §1.5–1.6, ML §3.9 | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Prior shift correction (EM) | 23 | AI_Foundations §1.7 | — | ✅ | ✅ | ✅ | ✅ | — | ✅ | D |
| Bayesian networks, d-separation | 24 | AI_Foundations Part 2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Exact inference: enumeration, variable elimination | 24 | AI_Foundations §2.3 | — | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |
| Sampling: rejection, likelihood weighting, Gibbs | 24 | AI_Foundations §2.4 | — | ✅ | ◐ | ✅ | ✅ | — | ✅ | D |
| MRFs (Ising denoising), CRFs | 24, 53 | AI_Foundations §2.5, Adv §7.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| HMMs: forward–backward, Viterbi, Baum–Welch | 24 | AI_Foundations §2.6 | ml_part2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Variational inference, ELBO | 21 | ML §6.5, DL §8.2 | dl | ✅ | ✅ | ✅ (VAE) | ◐ | ◐ | ✅ | D |
| Causal inference: do-operator, confounding, Simpson | 24, 36, 37 | ML §6.6, Probability_Statistics Part 10 | stats | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |

## Statistical learning theory

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Bias–variance decomposition | 03, 25 | ML §2.1 | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Hoeffding, union bound, PAC sample complexity | 25 | AI_Foundations §3.2–3.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| VC dimension, shattering, Sauer's lemma | 25 | AI_Foundations §3.4 | — | ✅ | ◐ (proof sketches) | ✅ | ✅ | ✅ | ✅ | D |
| Rademacher complexity | 25 | AI_Foundations §3.5 | — | ✅ | ◐ | ✅ | ◐ | — | ✅ | I |
| Double descent, memorisation, implicit regularisation | 25 | AI_Foundations §3.6 | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| No free lunch | 25 | AI_Foundations §3.7 | — | ✅ | ◐ | ✅ | ✅ | — | ✅ | I |

## Classical machine learning

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Linear regression, GD variants, regularisation | 01 | ML §3.1–3.2 | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Logistic regression, softmax | 02 | ML §3.3 | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Evaluation, CV, leakage, metrics | 03, 36 | ML §2.3–2.5 | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| k-NN, Naive Bayes, SVM (kernels) | 04 | ML §3.4–3.6 | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Trees, random forests, boosting (XGBoost maths) | 05, 11 | ML §3.7–3.8 | ml, ml_part2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Clustering, GMM/EM, PCA, t-SNE, anomaly detection | 06 | ML Part 4 | ml, ml_part2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Data preparation, EDA, pipelines | 08 | ML §2.6 | — | ✅ | — | ✅ | ✅ | ✅ | ✅ | A |
| End-to-end project, calibration, cost-based thresholds | 09 | ML §2.4 | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | A |
| Interpretability (PDP, SHAP, LIME, counterfactuals) | 10 | ML §2.8 | — | ✅ | ✅ (Shapley) | ✅ | ✅ | ✅ | ✅ | A |
| Time series forecasting | 12 | ML §6.1 | ml_part2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Active learning | 26 | AI_Foundations §4.1 | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| Semi-supervised learning | 26 | AI_Foundations §4.2 | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| Distribution shift, importance weighting, domain adaptation | 22, 26 | AI_Foundations §4.3 | mlsys | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |
| Uncertainty: ensembles, MC dropout, conformal, OOD | 26 | AI_Foundations §4.4–4.6 | — | ✅ | ✅ (conformal) | ✅ | ✅ | ✅ | ✅ | D |
| Real-data capstone (GLMs, grouped CV, causal estimate) | 37 | — | — | ✅ | ◐ | ✅ | ✅ | ✅ (open extensions) | ✅ | A |
| Diagnosis and debugging exercises | 36 | ML Parts 2–3 | — | ✅ | — | ✅ | ✅ | ✅ | ✅ | A |

## Classical AI

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Uninformed search (BFS, DFS, IDS, UCS) | 27 | AI_Foundations §5.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| A\*, heuristics, admissibility, consistency | 27 | AI_Foundations §5.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Local search, simulated annealing | 27 | AI_Foundations §5.4 | — | ✅ | ◐ | ✅ | ✅ | — | ✅ | D |
| Minimax, alpha–beta | 27 | AI_Foundations §5.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Monte Carlo tree search | 27 | AI_Foundations §5.6 | — | ✅ | ◐ | ✅ | ✅ | — | ✅ | D |
| CSPs: backtracking, MRV/LCV, forward checking, AC-3 | 28 | AI_Foundations §6.1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Propositional logic, resolution, DPLL/SAT | 28 | AI_Foundations §6.2–6.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Horn clauses, forward/backward chaining | 28 | AI_Foundations §6.4 | — | ✅ | ✅ | ✅ | ◐ | — | ✅ | D |
| First-order logic, unification, Prolog | 28 | AI_Foundations §6.5 | — | ✅ | ◐ | ✅ | ◐ | ✅ | ✅ | I |
| STRIPS planning and heuristics | 28 | AI_Foundations §6.6 | — | ✅ | ◐ | ✅ | ✅ | — | ✅ | D |
| Knowledge representation: RDF, SPARQL, RDFS/OWL ontologies, reasoning, SHACL | 42 | AI_Foundations §6.7, GenAI §11.7 | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |

## Signal and image processing

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Sampling, Nyquist, aliasing, quantisation | 43 | Signal_Image §1.1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Convolution, LTI systems, convolution theorem | 43 | Signal_Image §1.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| DFT and FFT (from scratch), spectra, resolution | 43 | Signal_Image §1.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Windowing and spectral leakage | 43 | Signal_Image §1.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| FIR/IIR filters, z-transform, poles and zeros, zero-phase filtering | 43 | Signal_Image §1.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| STFT and spectrograms | 43 | Signal_Image §1.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Correlation, matched filters, autocorrelation | 43 | Signal_Image §1.7 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Resampling and anti-aliasing | 43 | Signal_Image §1.8 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Wavelets (Haar DWT from scratch) and wavelet denoising | 43 | Signal_Image §1.9 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Wiener and Kalman filtering | 43, 12 | Signal_Image §1.10 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Colour spaces, chroma subsampling | 44 | Signal_Image §2.1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Histograms, equalisation, CLAHE | 44 | Signal_Image §2.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Spatial filtering: Gaussian, median, bilateral | 44 | Signal_Image §2.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Edges: Sobel, LoG, Canny (from scratch) | 44 | Signal_Image §2.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| 2-D frequency domain, notch filtering | 44 | Signal_Image §2.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Otsu, morphology, connected components, watershed | 44 | Signal_Image §2.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Geometric transforms, interpolation, aliasing | 44 | Signal_Image §2.7 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Harris, HOG, SIFT matching with RANSAC | 44 | Signal_Image §2.8 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Hough transform | 44 | Signal_Image §2.9 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Denoising (TV, NLM, wavelets) and deblurring (Wiener, Richardson–Lucy) | 44 | Signal_Image §2.10 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| DCT and JPEG compression | 44 | Signal_Image §2.11 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Gaussian and Laplacian pyramids | 44 | Signal_Image §2.12 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |

## Deep learning

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| MLPs, backprop, autograd, gradient checking | 07 | DL Part 1 | dl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Initialisation, normalisation, optimisers | 07 | DL Parts 2–3 | dl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| CNNs, ResNets, augmentation | 15 | DL Part 5 | dl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| RNNs, LSTM/GRU, BPTT | 16 | DL Part 6 | dl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Attention, transformers | 16 | DL Part 7 | dl, nlp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Self-supervised learning (contrastive, MAE, collapse) | 34 | GenAI Part 5, DL §9.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Graph neural networks | 20 | — (notebook only) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Distributed training, mixed precision, ZeRO/FSDP | 35 | GenAI Part 6 | — | ✅ | ✅ | ✅ (real DDP on CPU) | ✅ | ✅ | ✅ | D |

## Computer vision

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Degradation problem, residual networks, BatchNorm | 45 | CV §1.1–1.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Vision Transformers from scratch; CNN vs ViT vs data size | 45 | CV §1.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Transfer learning: linear probe, fine-tuning, discriminative learning rates | 45 | CV §1.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Saliency, SmoothGrad, Grad-CAM, sanity checks, shortcut learning | 45 | CV §1.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| IoU, GIoU, NMS (checked against OpenCV) | 46 | CV §2.1–2.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Detection metrics: PR curves, AP, mAP@0.5, COCO mAP (checked against pycocotools) | 46 | CV §2.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Anchors and k-means anchors; anchor-free CenterNet-style detector | 46 | CV §2.4–2.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Semantic segmentation: U-Net, mIoU, Dice | 46 | CV §2.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Instance segmentation: centre-offset grouping vs connected components; mask AP | 46 | CV §2.7 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| OCR: CRNN and CTC (forward algorithm from scratch), CER | 47 | CV §3.1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Pose estimation: heatmaps vs regression, PCK | 47 | CV §3.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Multi-object tracking: Kalman + Hungarian (SORT), MOTA, ID switches | 47 | CV §3.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Stereo depth (block matching vs OpenCV) and monocular depth | 47 | CV §3.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Camera model, triangulation (vs OpenCV), PointNet | 47 | CV §3.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Video: per-frame vs 3-D CNN vs optical flow | 47 | CV §3.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |

## Generative AI

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Autoencoders, VAEs, GANs, DDPM | 21 | DL Part 8 | dl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Normalizing flows (RealNVP) | 29 | GenAI §1.1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Flow matching, rectified flow, reflow | 29 | GenAI §1.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Conditioning, classifier-free guidance | 30 | GenAI §1.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Latent diffusion, diffusion transformers (DiT) | 30 | GenAI §1.4 | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| Editing (SDEdit, inpainting) | 30 | GenAI §1.5 | — | ✅ | ◐ | ✅ | ◐ | — | ✅ | I |
| Generative evaluation (FD, precision/recall, memorisation) | 30 | GenAI §1.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Audio and video generation | — | GenAI §1.6, §5.7 | — | ◐ | — | — | — | — | — | I |

## NLP and LLMs

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Tokenisation (BPE), retrieval (TF-IDF, BM25), embeddings | 17 | NLP Parts 1–2, 5 | nlp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Language models, perplexity, tiny GPT, decoding | 17 | NLP Parts 3–4 | nlp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| LoRA, quantisation, KV cache | 17, 33 | NLP Part 8 | nlp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| RAG and its evaluation | 17 | NLP Part 9 | nlp | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| SFT, data curation | 31 | GenAI §2.2 | — | ✅ | ◐ | ✅ | ✅ | ◐ | ✅ | D |
| Reward models, reward hacking | 31 | GenAI §2.3–2.4 | — | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |
| DPO | 31 | GenAI §2.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| GRPO / RL with verifiable rewards | 31 | GenAI §2.6, RL §7.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Test-time compute, pass@k, distillation | 31 | GenAI §2.7–2.8 | — | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |
| Chain-of-thought / reasoning training | 31 | GenAI §2.6 | — | ✅ | — | ◐ (format only) | — | ◐ | ✅ | I |
| LLM evaluation and contamination | 17, 31 | NLP Part 10, GenAI §2.9 | nlp | ✅ | ◐ | ✅ | ✅ | ◐ | ✅ | D |

## Agents and applied GenAI

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Agent loop, tools, schemas, MCP | 32 | GenAI §3.1–3.2 | — | ✅ | — | ✅ (simulated model) | ✅ | ✅ | ✅ | D |
| Safety: permission gates, prompt injection, idempotency | 32 | GenAI §3.3 | — | ✅ | — | ✅ | ✅ | ✅ | ✅ | D |
| Context management and memory | 32 | GenAI §3.4 | — | ✅ | ◐ (cost model) | ✅ | ✅ | ✅ | ✅ | D |
| Agent evaluation: state checks, pass^k, cost | 32 | GenAI §3.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Agents with a real LLM | — | GenAI §3 | — | ◐ | — | ◐ (adapter sketch, not run) | — | — | — | I |
| Sampling (temperature, top-k/p, min-p), streaming, encoder vs decoder | 38 | GenAI §9.1–9.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| In-context learning, chain-of-thought, reasoning budgets | 38 | GenAI §9.4–9.5 | — | ✅ | ◐ | ✅ (tiny trained models) | ✅ | ✅ | ✅ | D |
| Chat templates, structured output, constrained decoding, tool calling | 38 | GenAI §9.6–9.8 | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| Context engineering, lost-in-the-middle, prompt caching | 39 | GenAI §10.1–10.2 | — | ✅ | ◐ | ✅ (simulated reader; real KV reuse) | ✅ | ✅ | ✅ | D |
| Model routing and cascades | 39 | GenAI §10.3 | — | ✅ | — | ✅ | ✅ | ✅ | ✅ | D |
| Workflows vs agents, ReAct, planning, memory, multi-agent, HITL | 39 | GenAI §10.4–10.5 | — | ✅ | — | ✅ (simulated model) | ✅ | ✅ | ✅ | D |
| Loop engineering: verifiers, hooks, progress files, sub-agents, worktrees | 39 | GenAI §10.6 | — | ✅ | — | ✅ (simulated coder) | ✅ | ✅ | ✅ | D |
| Chunking, ANN (HNSW from scratch, hnswlib, FAISS IVF), hybrid search, RRF | 40 | GenAI §11.1–11.4 | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| Reranking, query rewriting (multi-query, HyDE), citations, agentic RAG | 40 | GenAI §11.4–11.5 | — | ✅ | — | ✅ | ✅ | ✅ | ✅ | D |
| RAG metrics: context precision/recall, faithfulness, answer relevancy | 40 | GenAI §11.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Knowledge-graph embeddings (TransE), entity resolution, graph analytics | 42 | GenAI §11.7 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| GraphRAG vs vector RAG | 42 | GenAI §11.8 | — | ✅ | — | ✅ | ✅ | ◐ | ✅ | D |
| Fine-tuning vs RAG vs prompting; hallucination measured | 41 | GenAI §12.1–12.2 | — | ✅ | — | ✅ (tiny trained models) | ✅ | ✅ | ✅ | D |
| LoRA (merge) and QLoRA (NF4, double quantisation) | 17, 41 | GenAI §12.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Eval sets, paired tests, regression gates, LLM-as-judge biases and κ | 41 | GenAI §12.4 | — | ✅ | ✅ | ✅ (simulated judge) | ✅ | ✅ | ✅ | D |
| Observability: tracing, OpenTelemetry GenAI conventions | 41 | GenAI §12.5 | — | ✅ | — | ✅ | ◐ | — | ✅ | D |
| Guardrails, PII redaction, injection detection, OWASP LLM Top 10 (2025) | 41 | GenAI §12.6 | — | ✅ | — | ✅ | ✅ | ◐ | ✅ | D |

## Deep RL, Bayesian ML and trustworthy ML

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Deadly triad (Baird's counterexample) | 48 | Adv §1.1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| DQN: replay and target networks (ablated, 3 seeds) | 48 | Adv §1.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Double DQN and maximisation bias | 48 | Adv §1.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Actor-critic, GAE, PPO (vs A2C and unclipped) | 18, 48 | Adv §1.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Imitation learning: behaviour cloning, DAgger | 48 | Adv §1.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Offline RL: CQL vs naive offline DQN | 48 | Adv §1.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Bayesian linear regression (conjugate) | 49 | Adv §2.1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Gaussian processes: kernels, marginal likelihood, calibration (vs scikit-learn) | 49 | Adv §2.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| MCMC: Metropolis–Hastings, HMC, ESS, R-hat (vs emcee) | 24, 49 | Adv §2.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Variational inference (mean-field vs full) and Laplace | 21, 49 | Adv §2.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| NN uncertainty: deep ensembles, MC dropout | 49 | Adv §2.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Bayesian optimisation: GP + expected improvement (vs random, TPE) | 49 | Adv §2.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Adversarial examples (FGSM, PGD) and adversarial training | 50 | Adv §3.1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Membership inference; differential privacy; DP-SGD with RDP accounting | 50 | Adv §3.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Federated learning: FedAvg, non-IID drift, FedProx | 50 | Adv §3.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Fairness metrics, proxies, biased labels, post-processing, impossibility | 10, 50 | Adv §3.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Continual learning: forgetting, replay, EWC | 50 | Adv §3.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Calibration: ECE, temperature scaling | 09, 50 | Adv §3.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |

## Efficient architectures, speech and classical methods

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| FlashAttention-style tiled attention, online softmax (vs `scaled_dot_product_attention`) | 51 | Adv §5.1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Mixture of Experts: top-k routing, load-balancing loss, active vs total parameters | 51 | Adv §5.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| State-space models: recurrence = convolution, selectivity (Mamba), KV cache vs state | 51 | Adv §5.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Pruning: unstructured, structured, gradual; sparse-kernel caveat | 51 | Adv §5.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Knowledge distillation: temperature, transfer sets | 51 | Adv §5.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Low-rank factorisation; depthwise-separable convolutions | 45, 51 | Adv §5.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Source–filter model; pitch by autocorrelation (vs YIN) | 52 | Adv §6.1–6.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| LPC and formants (Levinson–Durbin) | 52 | Adv §6.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Mel filterbank, log-mel, MFCCs (vs librosa); cross-speaker generalisation | 52 | Adv §6.3–6.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Noise augmentation, SpecAugment | 52 | Adv §6.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Speech recognition with CTC; phone error rate | 47, 52 | Adv §6.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| ASR/TTS/speaker-recognition landscape (Whisper, wav2vec 2.0, RNN-T) | 52 | Adv §6.7 | — | ✅ | ◐ | — | — | — | ✅ | I |
| Association rules: Apriori, lift (vs mlxtend, FP-growth) | 53 | Adv §7.1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Survival analysis: Kaplan–Meier, log-rank, Cox, C-index (vs statsmodels) | 53 | Adv §7.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Linear-chain CRFs: forward algorithm, Viterbi, training (vs CRFsuite) | 24, 53 | Adv §7.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Extended Kalman and particle filters | 43, 53 | Adv §7.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Evolutionary algorithms: GA, evolution strategies, differential evolution | 53 | Adv §7.5 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Fuzzy logic: Mamdani inference (vs scikit-fuzzy) | 53 | Adv §7.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |

## Modern attention, long context and reasoning

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| KV-cache sizing; MQA/GQA (= SDPA `enable_gqa`) | 33, 54 | Adv §8.1 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Multi-head latent attention: absorption, decoupled RoPE | 54 | Adv §8.2 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Sliding-window attention and local/global hybrids | 54 | Adv §8.3 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Learned sparse attention (DSA-style lightning indexer) | 54 | Adv §8.4 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Linear attention, Mamba-2 state-space duality, DeltaNet, Gated DeltaNet, KDA | 51, 54 | Adv §8.5–8.6 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Gated attention, hyper-connections and mHC (Sinkhorn), looped transformers | 54 | Adv §8.7 | — | ✅ | ✅ | ◐ | — | ✅ | ✅ | I |
| RoPE scaling: PI, NTK-aware, YaRN; needle tests | 54 | Adv §8.8 | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| RAG in production: incremental indexing, freshness, golden sets, regression gates | 40 | GenAI §11.6a | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Chain of thought vs direct answers; depth and length generalisation | 55 | Adv §9.1 | — | ✅ | ✅ | ✅ | ◐ | ✅ | ✅ | D |
| RLVR with GRPO: outcome vs process rewards | 31, 55 | Adv §9.3–9.4 | — | ✅ | ✅ | ✅ | ◐ | ✅ | ✅ | D |
| CoT faithfulness interventions; self-consistency; adaptive thinking | 55 | Adv §9.5–9.7 | — | ✅ | ✅ | ✅ | ◐ | ✅ | ✅ | D |
| Graph neural networks (interview notes) | 20 | GNN notes | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |

## Production and systems

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| ML system design: features, skew, registry, rollouts, drift | 22 | ML_System_Design | mlsys | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| LLM serving: TTFT/TPOT, batching, paging, speculative decoding | 33 | GenAI Part 4 | — | ✅ | ✅ | ✅ | ✅ (CPU-scale) | ✅ | ✅ | D |
| Recommender systems | 19 | ML §6.2 | ml_part2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Reinforcement learning (bandits → PPO, RLHF) | 18 | RL | rl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Multimodal: CLIP, VLMs, hallucination | 34 | GenAI §5.5–5.6 | — | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |

---

## Known gaps (planned or out of scope)

- **Real-LLM experiments.** Everything runs offline on CPUs; agents use a simulated model and post-training uses a tiny GPT. Adapter code for real APIs is shown but not executed.
- **Audio/video generation** (TTS, music, video models) is introduced in the notes only; speech *analysis* and recognition are covered in notebook 52 on synthesised audio (no speech corpus can be downloaded here). Computer-vision notebooks 45–47 use generated images and models trained from scratch (no pretrained weights or COCO/ImageNet downloads are available here); the mechanisms and metrics are real, the scale is not.
- Description-logic reasoning beyond OWL 2 RL rules (tableau reasoners for full OWL DL) is described, not run.
- **GenAI notebooks 38–42 use tiny trained models or clearly labelled simulations** (a judge, a reader, a coding agent) because no real LLM can be downloaded in the test environment; the mechanisms and measurements carry over, the magnitudes do not.
- **Notebook 55 (chain-of-thought reasoning) is saved without outputs**: its code is complete and smoke-tested, but the full run (~30–45 min) is left to the reader; quoted results are labelled measured, reported or expected.
- Exercise solutions are in the notebooks themselves; there are no separate graded assessments.

Changes are recorded in [`CHANGELOG.md`](CHANGELOG.md).
