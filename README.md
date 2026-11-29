# ML Material

There are two ways to use this material. Use the one that fits where you are.

## 📘 New to ML? Start with the notebooks
**[`notebooks/`](notebooks/README.md)** teaches each concept from scratch:

- the intuition first, then plots and the maths one step at a time;
- every algorithm written in pure Python, then NumPy, then scikit-learn or PyTorch;
- exercises with worked solutions.

There are eleven parts and two labs:

- **Part 1 (00–07):** the core algorithms. Start at `00_start_here_ml_and_python_primer.ipynb`.
- **Part 2 (08–11):** practical ML on one messy, realistic dataset: cleaning it, building a full project, explaining the model, and using XGBoost, LightGBM and CatBoost.
- **Part 3 (12–14):** time-series forecasting, plus probability & statistics and linear algebra & calculus, taught visually and through simulation.
- **Part 4 (15–17):** deep learning: CNNs for images, RNNs/LSTMs/attention/transformers for sequences, and NLP & LLMs, ending with a tiny GPT trained from scratch, LoRA, quantisation and RAG.
- **Part 5 (18–22):** reinforcement learning, recommender systems, graph neural networks, generative models (VAEs, GANs, diffusion), and ML in production (serving, monitoring, drift, safe rollout, testing).
- **Part 6 (23–28) — AI foundations:** Bayesian decision theory, probabilistic graphical models, statistical learning theory, learning with few labels / shifted data / honest uncertainty, and classical AI (search, games, constraints, logic, planning).
- **Part 7 (29–35) — modern generative AI:** normalizing flows and flow matching, guidance / latent diffusion / diffusion transformers, LLM post-training (SFT, reward models, DPO, GRPO, test-time compute, distillation), agents and their evaluation, LLM serving measurements, self-supervised and multimodal learning, and distributed training.
- **Part 8 (38–42) — applied LLM engineering:** prompting, decoding and structured outputs; context engineering, prompt caching, routing, agent patterns and loop engineering; advanced RAG and its evaluation; LLMOps (fine-tuning vs RAG, LoRA/QLoRA, evals, LLM judges, tracing, guardrails, OWASP); knowledge graphs, ontologies and GraphRAG. Covers the "50 most-asked GenAI interview concepts" (indexed in [interview-prep notebook 05.14](interview_prep/05_nlp_and_llms/14_genai_engineering_overview_and_review.ipynb)).
- **Part 9 (43–44) — signal and image processing:** sampling and aliasing, the FFT, filters and the z-transform, spectrograms, matched filters, wavelets, Wiener and Kalman filters; colour, histograms, filtering, edges (Canny), morphology, features (Harris, HOG, SIFT + RANSAC), Hough, restoration and JPEG.
- **Part 10 (45–47) — computer vision:** ResNets and Vision Transformers from scratch, transfer learning, Grad-CAM and shortcut learning; IoU, NMS, mAP (checked against pycocotools), anchors, a CenterNet-style detector, U-Net and instance segmentation; OCR with CTC, pose heatmaps, Kalman/Hungarian tracking, stereo and monocular depth, triangulation and PointNet, video models.
- **Part 11 (48–50) — deep RL, Bayesian ML and trustworthy ML:** DQN (replay and target networks ablated), Double DQN, actor-critic and PPO, imitation and offline RL; Gaussian processes, MCMC (Metropolis, HMC) with diagnostics, variational inference, ensembles and MC dropout, Bayesian optimisation; adversarial attacks and training, membership inference and DP-SGD, federated learning, fairness, continual learning and calibration.
- **Part 12 (51–53) — efficient architectures, speech and classical methods:** FlashAttention-style tiled attention, Mixture of Experts with load balancing, state-space models and selectivity (Mamba), pruning, distillation and low-rank layers; the source–filter model, pitch, LPC formants, mel spectrograms and MFCCs (checked against librosa), noise augmentation and SpecAugment, CTC speech recognition; association rules, survival analysis, linear-chain CRFs, extended Kalman and particle filters, evolutionary algorithms and fuzzy logic.
- **Part 13 (54–55) — modern attention and reasoning:** GQA, multi-head latent attention, sliding-window hybrids, learned sparse attention, Mamba-2, Gated DeltaNet and KDA, gated attention and mHC, RoPE scaling (PI, NTK, YaRN); training chain-of-thought reasoning with GRPO, outcome vs process rewards, faithfulness, self-consistency, rejection-sampling distillation.
- **Labs (36–37):** a diagnosis lab of broken pipelines and misleading results, and an independent capstone on real data (the RAND Health Insurance Experiment).

## 🎯 Preparing for interviews? Use the interview-prep notebooks
**[`interview_prep/`](interview_prep/00_START_HERE.ipynb)** holds all the interview material as **118 Jupyter notebooks in 10 tracks**, one notebook per algorithm or topic. Each pairs the study notes (theory, derivations, cheat sheets, case studies, rapid-fire questions) with a pure-Python, library-free implementation and its demos. Start with **[`00_START_HERE.ipynb`](interview_prep/00_START_HERE.ipynb)**.

| Track | Topics |
|---|---|
| [01 · Linear algebra and calculus](interview_prep/01_linear_algebra_and_calculus/) | subspaces, LU/Cholesky, QR and least squares, eigenvalues, SVD/PCA, conditioning; gradients, autodiff, matrix calculus, Taylor, convexity, optimisation, integration, numerics |
| [02 · Probability and statistics](interview_prep/02_probability_and_statistics/) | conditioning and Bayes, distributions and limit theorems, estimation, intervals, testing, multiple testing, regression inference, Bayesian inference, experiment design, causal inference, puzzles |
| [03 · Classical ML](interview_prep/03_classical_ml/) | bias–variance, metrics, features; linear/logistic regression, SVMs, kNN, naive Bayes/LDA/QDA, trees, ensembles and XGBoost-style boosting, clustering, PCA/t-SNE, anomalies, association rules, optimisers, time series, recommenders |
| [04 · Deep learning](interview_prep/04_deep_learning/) | autograd and backprop, layers and normalisation, optimisation, regularisation, CNNs, RNNs, attention and transformers, generative and multimodal models, efficiency, modern attention and long context |
| [05 · NLP, LLMs and GenAI engineering](interview_prep/05_nlp_and_llms/) | text processing, tokenizers, language models and decoding, representations, LLM architecture and serving, post-training and reasoning, RAG, evaluation and LLMOps, agents |
| [06 · Reinforcement learning](interview_prep/06_reinforcement_learning/) | MDPs and dynamic programming, MC and TD, SARSA/Q-learning, bandits, DQN, policy gradients and PPO, advanced RL |
| [07 · ML system design](interview_prep/07_ml_system_design/) | framework, data layer, serving, retrieval and ranking, experimentation, monitoring, case studies, estimation |
| [08 · AI foundations](interview_prep/08_ai_foundations/) | decision theory, graphical models, learning theory, few labels and shift, search, logic and planning |
| [09 · Specialised topics](interview_prep/09_specialised_topics/) | computer vision, signal and image processing, graph neural networks, speech, Bayesian ML, trustworthy ML, classical methods |
| [10 · AI system design](interview_prep/10_ai_system_design/) | LLM-application design framework, building blocks, estimation, advanced retrieval, case studies, governance, behavioural questions |

Each notebook runs on its own (a setup cell loads the code it builds on from sibling notebooks), and each track ends with a review notebook: rapid-fire questions, a coverage index and a day-by-day plan. Every course notebook ends with links to the matching interview-prep notebooks.

**[`COVERAGE.md`](COVERAGE.md)** shows, topic by topic, how thoroughly each is taught: explained, derived, implemented, evaluated, practised and maintained.

## ✅ Tested
The code is checked automatically (`tests/`, run on every push by `.github/workflows/tests.yml`):

- **Edge cases vs scikit-learn / SciPy / NumPy:** singleton clusters, tied scores, constant features and targets, singular matrices, tied ranks in rank tests.
- **Gradient checks:** every hand-written backward pass in the deep-learning code (track 04); a failure fails the run.
- **System-design lessons:** the claims in the ML system-design notes (track 07) hold, and every number quoted there is printed by the code.
- **Nothing lost:** every former notes file and from-scratch script is rebuilt from the interview-prep notebook cells and checked against a fingerprint taken before conversion.
- **Everything runs:** all 56 course notebooks and every interview-prep notebook with code execute without errors (`slow` tests).

```bash
pip install -r requirements-lock.txt    # exact versions everything was verified with (Python 3.13)
pytest -m "not slow"                    # ~5 seconds
pytest -m slow                          # every course and interview-prep notebook, about 3–4 hours on 2 CPU cores
python tools/check_references.py --broken   # every "§2.3" / "Part 5" cross-reference resolves
```

What changed and why: see [`CHANGELOG.md`](CHANGELOG.md).

