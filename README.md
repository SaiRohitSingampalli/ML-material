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
- **Part 8 (38–42) — applied LLM engineering:** prompting, decoding and structured outputs; context engineering, prompt caching, routing, agent patterns and loop engineering; advanced RAG and its evaluation; LLMOps (fine-tuning vs RAG, LoRA/QLoRA, evals, LLM judges, tracing, guardrails, OWASP); knowledge graphs, ontologies and GraphRAG. Covers the "50 most-asked GenAI interview concepts" (indexed in `GenAI_Engineering_Notes.md` Part 13).
- **Part 9 (43–44) — signal and image processing:** sampling and aliasing, the FFT, filters and the z-transform, spectrograms, matched filters, wavelets, Wiener and Kalman filters; colour, histograms, filtering, edges (Canny), morphology, features (Harris, HOG, SIFT + RANSAC), Hough, restoration and JPEG.
- **Part 10 (45–47) — computer vision:** ResNets and Vision Transformers from scratch, transfer learning, Grad-CAM and shortcut learning; IoU, NMS, mAP (checked against pycocotools), anchors, a CenterNet-style detector, U-Net and instance segmentation; OCR with CTC, pose heatmaps, Kalman/Hungarian tracking, stereo and monocular depth, triangulation and PointNet, video models.
- **Part 11 (48–50) — deep RL, Bayesian ML and trustworthy ML:** DQN (replay and target networks ablated), Double DQN, actor-critic and PPO, imitation and offline RL; Gaussian processes, MCMC (Metropolis, HMC) with diagnostics, variational inference, ensembles and MC dropout, Bayesian optimisation; adversarial attacks and training, membership inference and DP-SGD, federated learning, fairness, continual learning and calibration.
- **Part 12 (51–53) — efficient architectures, speech and classical methods:** FlashAttention-style tiled attention, Mixture of Experts with load balancing, state-space models and selectivity (Mamba), pruning, distillation and low-rank layers; the source–filter model, pitch, LPC formants, mel spectrograms and MFCCs (checked against librosa), noise augmentation and SpecAugment, CTC speech recognition; association rules, survival analysis, linear-chain CRFs, extended Kalman and particle filters, evolutionary algorithms and fuzzy logic.
- **Part 13 (54–55) — modern attention and reasoning:** GQA, multi-head latent attention, sliding-window hybrids, learned sparse attention, Mamba-2, Gated DeltaNet and KDA, gated attention and mHC, RoPE scaling (PI, NTK, YaRN); training chain-of-thought reasoning with GRPO, outcome vs process rewards, faithfulness, self-consistency (notebook 55 is saved without outputs).
- **Labs (36–37):** a diagnosis lab of broken pipelines and misleading results, and an independent capstone on real data (the RAND Health Insurance Experiment).

## 🎯 Preparing for interviews? Use the notes and from-scratch code
| Topic | Notes | Code (pure Python, no libraries) |
|---|---|---|
| Machine learning | `ML_Interview_Notes.md` | `ml_from_scratch.py`, `ml_from_scratch_part2.py` |
| Deep learning | `DL_Interview_Notes.md` | `dl_from_scratch.py` |
| NLP & LLMs | `NLP_LLM_Interview_Notes.md` | `nlp_from_scratch.py` |
| Reinforcement learning | `RL_Interview_Notes.md` | `rl_from_scratch.py` |
| Probability & statistics | `Probability_Statistics_Notes.md` | `stats_from_scratch.py` |
| Linear algebra | `Linear_Algebra_Notes.md` | `linear_algebra_from_scratch.py` |
| Calculus & optimisation | `Calculus_Notes.md` | `calculus_from_scratch.py` |
| ML system design | `ML_System_Design_Notes.md` | `mlsys_from_scratch.py` |
| AI foundations (decision theory, graphical models, learning theory, classical AI) | `AI_Foundations_Notes.md` | notebooks 23–28, 42 |
| Generative AI engineering (flows, post-training, agents, serving, multimodal, scale, prompting, context engineering, RAG, LLMOps, knowledge graphs) | `GenAI_Engineering_Notes.md` | notebooks 29–35, 38–42 |
| Signal and image processing (sampling, Fourier, filters, wavelets, Kalman; image filtering, edges, features, restoration, compression) | `Signal_and_Image_Processing_Notes.md` | notebooks 43–44 |
| Computer vision (architectures, transfer learning, detection, segmentation, OCR, pose, tracking, depth, 3-D, video) | `Computer_Vision_Notes.md` | notebooks 45–47 |
| Deep RL, Bayesian ML, trustworthy ML, efficient architectures, speech, classical methods, modern attention, reasoning | `Advanced_Topics_Notes.md` | notebooks 48–55 |
| Graph neural networks | `Graph_Neural_Networks_Notes.md` | notebook 20 |

Every notes file starts with a clickable **Contents** list (and the long ones with a table of **key equations**, rendered), and every notebook ends with links to the matching sections of the notes.

**[`COVERAGE.md`](COVERAGE.md)** shows, topic by topic, how thoroughly each is taught: explained, derived, implemented, evaluated, practised and maintained.

## ✅ Tested
The code is checked automatically (`tests/`, run on every push by `.github/workflows/tests.yml`):

- **Edge cases vs scikit-learn / SciPy / NumPy:** singleton clusters, tied scores, constant features and targets, singular matrices, tied ranks in rank tests.
- **Gradient checks:** every hand-written backward pass in `dl_from_scratch.py`; a failure fails the run.
- **System-design lessons:** the claims in `ML_System_Design_Notes.md` hold, and every number quoted there is printed by `mlsys_from_scratch.py`.
- **Everything runs:** all `*_from_scratch.py` scripts and all 56 notebooks execute (notebook 55 is saved without outputs) without errors (`slow` tests).

```bash
pip install -r requirements-lock.txt    # exact versions everything was verified with (Python 3.13)
pytest -m "not slow"                    # ~5 seconds
pytest -m slow                          # every script and notebook, about 1.5 hours on 2 CPU cores
python tools/check_references.py --broken   # every "§2.3" / "Part 5" cross-reference resolves
```

What changed and why: see [`CHANGELOG.md`](CHANGELOG.md).

