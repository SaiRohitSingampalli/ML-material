# ADVANCED TOPICS — DEEP RL, BAYESIAN ML, TRUSTWORTHY ML, EFFICIENT ARCHITECTURES, SPEECH, CLASSICAL METHODS, MODERN ATTENTION AND REASONING

Interview-track companion to notebooks 48–55 (tabular RL foundations: `RL_Interview_Notes.md`; probability foundations: `Probability_Statistics_Notes.md`). Numbers come from the notebooks' small CPU experiments (CartPole, synthetic data and audio, scikit-learn digits); they illustrate mechanisms, not benchmark results.

| Part | Topic | Notebook |
|---|---|---|
| 1 | Deep reinforcement learning | 48 |
| 2 | Bayesian machine learning | 49 |
| 3 | Trustworthy ML | 50 |
| 4 | Rapid-fire questions | — |
| 5 | Efficient and modern architectures | 51 |
| 6 | Speech and audio | 52 |
| 7 | Classical methods round-up | 53 |
| 8 | Modern attention and long context | 54 |
| 9 | Training reasoning: chain of thought, RLVR, test-time compute | 55 |

<!-- toc -->
**Contents**

- [PART 0 — CHEAT SHEET](#part-0--cheat-sheet)
- [PART 1 — DEEP REINFORCEMENT LEARNING](#part-1--deep-reinforcement-learning)
  - [1.1 From tables to networks; the deadly triad](#11-from-tables-to-networks-the-deadly-triad)
  - [1.2 DQN](#12-dqn)
  - [1.3 Double DQN and overestimation](#13-double-dqn-and-overestimation)
  - [1.4 Policy gradients, actor-critic and PPO](#14-policy-gradients-actor-critic-and-ppo)
  - [1.5 Imitation learning](#15-imitation-learning)
  - [1.6 Offline RL](#16-offline-rl)
  - [1.7 Landscape and practice](#17-landscape-and-practice)
- [PART 2 — BAYESIAN MACHINE LEARNING](#part-2--bayesian-machine-learning)
  - [2.1 Bayesian inference and conjugacy](#21-bayesian-inference-and-conjugacy)
  - [2.2 Gaussian processes](#22-gaussian-processes)
  - [2.3 MCMC](#23-mcmc)
  - [2.4 Variational inference and Laplace](#24-variational-inference-and-laplace)
  - [2.5 Uncertainty in neural networks](#25-uncertainty-in-neural-networks)
  - [2.6 Bayesian optimisation](#26-bayesian-optimisation)
- [PART 3 — TRUSTWORTHY ML](#part-3--trustworthy-ml)
  - [3.1 Adversarial robustness](#31-adversarial-robustness)
  - [3.2 Privacy and differential privacy](#32-privacy-and-differential-privacy)
  - [3.3 Federated learning](#33-federated-learning)
  - [3.4 Fairness](#34-fairness)
  - [3.5 Continual learning](#35-continual-learning)
  - [3.6 Calibration](#36-calibration)
- [PART 4 — RAPID-FIRE QUESTIONS](#part-4--rapid-fire-questions)
- [PART 5 — EFFICIENT AND MODERN ARCHITECTURES](#part-5--efficient-and-modern-architectures)
  - [5.1 FlashAttention and the online softmax](#51-flashattention-and-the-online-softmax)
  - [5.2 Mixture of Experts](#52-mixture-of-experts)
  - [5.3 State-space models](#53-state-space-models)
  - [5.4 Pruning](#54-pruning)
  - [5.5 Knowledge distillation](#55-knowledge-distillation)
  - [5.6 Low-rank layers and depthwise-separable convolutions](#56-low-rank-layers-and-depthwise-separable-convolutions)
- [PART 6 — SPEECH AND AUDIO](#part-6--speech-and-audio)
  - [6.1 Sound and the source–filter model](#61-sound-and-the-sourcefilter-model)
  - [6.2 Pitch and formants](#62-pitch-and-formants)
  - [6.3 Mel spectrograms and MFCCs](#63-mel-spectrograms-and-mfccs)
  - [6.4 What features remove (and don't)](#64-what-features-remove-and-dont)
  - [6.5 Robustness: noise augmentation and SpecAugment](#65-robustness-noise-augmentation-and-specaugment)
  - [6.6 Speech recognition with CTC](#66-speech-recognition-with-ctc)
  - [6.7 Landscape](#67-landscape)
- [PART 7 — CLASSICAL METHODS ROUND-UP](#part-7--classical-methods-round-up)
  - [7.1 Association rules](#71-association-rules)
  - [7.2 Survival analysis](#72-survival-analysis)
  - [7.3 Conditional random fields](#73-conditional-random-fields)
  - [7.4 Non-linear filtering](#74-non-linear-filtering)
  - [7.5 Evolutionary algorithms](#75-evolutionary-algorithms)
  - [7.6 Fuzzy logic](#76-fuzzy-logic)
- [PART 8 — MODERN ATTENTION AND LONG CONTEXT](#part-8--modern-attention-and-long-context)
  - [8.1 The KV cache and MQA/GQA](#81-the-kv-cache-and-mqagqa)
  - [8.2 Multi-head latent attention (MLA)](#82-multi-head-latent-attention-mla)
  - [8.3 Sliding windows and local/global hybrids](#83-sliding-windows-and-localglobal-hybrids)
  - [8.4 Learned sparse attention (DSA)](#84-learned-sparse-attention-dsa)
  - [8.5 Linear attention, Mamba-2, DeltaNet, Gated DeltaNet, KDA](#85-linear-attention-mamba-2-deltanet-gated-deltanet-kda)
  - [8.6 Fixed-size memory vs recall](#86-fixed-size-memory-vs-recall)
  - [8.7 Gates and the residual stream](#87-gates-and-the-residual-stream)
  - [8.8 Long context and RoPE scaling](#88-long-context-and-rope-scaling)
- [PART 9 — TRAINING REASONING: CHAIN OF THOUGHT, RLVR AND TEST-TIME COMPUTE](#part-9--training-reasoning-chain-of-thought-rlvr-and-test-time-compute)
  - [9.1 Why chain of thought helps a fixed-depth model](#91-why-chain-of-thought-helps-a-fixed-depth-model)
  - [9.2 Getting chains: prompting, SFT, distillation](#92-getting-chains-prompting-sft-distillation)
  - [9.3 Reinforcement learning with verifiable rewards (RLVR)](#93-reinforcement-learning-with-verifiable-rewards-rlvr)
  - [9.4 Outcome vs process rewards](#94-outcome-vs-process-rewards)
  - [9.5 Is the chain faithful?](#95-is-the-chain-faithful)
  - [9.6 Test-time compute](#96-test-time-compute)
  - [9.7 Overthinking and adaptive reasoning](#97-overthinking-and-adaptive-reasoning)
  - [9.8 Recipe and pitfalls](#98-recipe-and-pitfalls)
<!-- /toc -->

---

# PART 0 — CHEAT SHEET

| Concept | One line |
|---|---|
| Deadly triad | function approximation + bootstrapping + off-policy → can diverge |
| DQN | Q-network + experience replay + target network |
| Double DQN | choose with online net, evaluate with target net → removes max bias |
| GAE | $\hat A_t = \sum_l(\gamma\lambda)^l\delta_{t+l}$: bias–variance knob for advantages |
| PPO | clipped probability ratio → safe multi-epoch reuse of each batch |
| BC vs DAgger | supervised imitation vs expert labels on the learner's own states |
| Offline RL | fixed data; keep Q conservative on unseen actions (CQL) |
| GP | prior over functions; posterior by Cholesky; $O(n^3)$; fit kernel by marginal likelihood |
| MCMC | samples from unnormalised posterior; check ESS and R-hat |
| HMC / NUTS | gradient-guided proposals; scale to high dimensions |
| VI | maximise ELBO; mean-field underestimates variance |
| Bayesian optimisation | GP surrogate + expected improvement for expensive black boxes |
| FGSM / PGD | one-step vs iterated projected gradient attacks |
| Adversarial training | train on PGD examples; robust only to its threat model |
| DP | outputs barely change when one record changes ($e^\epsilon$, δ) |
| DP-SGD | per-example clipping + Gaussian noise + accountant |
| FedAvg | local training + weighted averaging; non-IID → drift |
| Fairness | DP, equal opportunity, equalised odds, calibration — conflict when base rates differ |
| Continual learning | forgetting; replay ≫ EWC in class-incremental settings |
| Temperature scaling | one scalar on logits fixes over-confidence, keeps accuracy |
| FlashAttention | exact attention in tiles with an online softmax; O(N) memory, less memory traffic |
| MoE | top-k experts per token: parameters ∝ E, compute ∝ k; load-balancing loss prevents collapse |
| SSM / Mamba | linear recurrence = convolution when time-invariant; selective (input-dependent) Δ for content-aware memory |
| Pruning | magnitude + fine-tune; unstructured sparsity saves memory, not time, without special kernels |
| Distillation | match the teacher's softened outputs; gains come from large transfer sets |
| Source–filter | pitch (source harmonics) × formants (vocal-tract envelope) |
| LPC | all-pole tract model by Levinson–Durbin; formants = pole angles |
| MFCC | DCT of log-mel; removes pitch detail, not vocal-tract length |
| SpecAugment | mask frequency bands and time frames of log-mel inputs |
| CTC | per-frame symbols + blank, summed over alignments; WER/PER |
| Lift | confidence ÷ consequent's support; 1 = no association |
| Kaplan–Meier / Cox | survival with censoring; hazard ratios from partial likelihood |
| Linear-chain CRF | discriminative sequence model: emissions + transitions, forward algorithm, Viterbi |
| Particle filter | weighted samples, predict–weight–resample; multi-modal posteriors |
| Evolutionary algorithms | population + selection + crossover + mutation; gradient-free, evaluation-hungry |
| Fuzzy (Mamdani) | membership degrees, min/max rules, centroid defuzzification |
| GQA / MQA | share KV heads across query heads; cache ÷ (heads / KV heads) |
| MLA | cache a small latent per token; absorb up-projections; decoupled RoPE key |
| SWA hybrid | local windows (capped cache) + a few global layers for long range |
| DSA | lightning indexer picks top-k tokens; attention O(Nk) |
| Mamba-2 / SSD | scalar-decay linear attention = masked attention with a decay matrix |
| (Gated) DeltaNet, KDA | delta-rule state update (write the error) + decay (scalar / per-channel) |
| Linear-attention hybrids | ~3 linear : 1 full attention — memory saving, exact recall kept |
| Gated attention | sigmoid gate on head outputs; removes attention sinks |
| mHC | multi-stream residual mixing constrained to doubly stochastic (Sinkhorn) |
| PI / NTK / YaRN | rescale RoPE angles to extend context; short fine-tune |
| Chain of thought | intermediate tokens add serial computation |
| RLVR / GRPO | RL on checkable rewards with group-relative advantages |
| ORM vs PRM | reward the final answer vs each step |
| Self-consistency | majority vote over sampled chains; pass@k = verifier ceiling |

---

# PART 1 — DEEP REINFORCEMENT LEARNING

## 1.1 From tables to networks; the deadly triad
Large or continuous state spaces need function approximation. Combining it with bootstrapping and off-policy updates can diverge even with linear features: in Baird's counterexample (all true values 0) off-policy semi-gradient TD drove the weight norm from 10 to 4·10⁶ in 5,000 steps, while on-policy updates converged. Remedies: target networks, replay, gradient-TD methods, on-policy learning.

## 1.2 DQN
Q-learning with a network, ε-greedy exploration, Huber loss, **experience replay** (decorrelates and reuses data), **target network** (fixed TD targets, synced every N steps or Polyak-averaged). CartPole, 50k steps, 3 seeds: full DQN 500/500/500; without target network Q-values reached ~10⁹ and returns ~9 (worse than random, 26); without replay 9/132/12. Sync frequency matters both ways (every 10 steps diverged; every 2,000 learned slowly). Rainbow: double, dueling, prioritised replay, n-step, distributional, noisy nets. Truncation ≠ termination: don't zero the bootstrap at time limits.

## 1.3 Double DQN and overestimation
$\mathbb E[\max_i \hat Q_i] \ge \max_i \mathbb E[\hat Q_i]$: with 10 actions worth 0 and 1 noisy sample each, the max estimate averaged +1.54; the double estimator ~0. Double DQN: $y = r + \gamma Q_{\theta^-}(s', \arg\max_{a'}Q_\theta(s', a'))$. On CartPole (2 actions, deterministic) neither agent showed consistent overestimation — measure bias against realised returns in your own environment.

## 1.4 Policy gradients, actor-critic and PPO
$\nabla J = \mathbb E[\nabla\log\pi(a\mid s)\,A(s,a)]$; critic $V_\phi$ as baseline; GAE(λ) for advantages (λ = 1: Monte Carlo, unbiased, high variance; λ = 0: one-step TD). PPO clipped surrogate with $\epsilon \approx 0.2$, several epochs of minibatch updates per batch, value loss + entropy bonus, advantage normalisation, gradient clipping. Same 100k steps: A2C (one step per batch) 137/154/90; PPO 500/500/500; 10 epochs without clipping 443/500/500 with per-batch KL up to 1.9 vs 0.012 for PPO. TRPO = explicit KL trust region. Continuous control: Gaussian policies; off-policy SAC/TD3.

## 1.5 Imitation learning
Behaviour cloning = supervised learning on expert (s, a); compounding error (Ross et al. 2011): one 20-step demonstration → returns 57/240/71; 100 steps → 413/254/469. DAgger (learner acts, expert labels, aggregate, retrain) from the same 20-step demo reached 500 with 326 labelled pairs. GAIL / inverse RL learn rewards; large-scale BC + corrections powers modern robot policies.

## 1.6 Offline RL
Learn from logged data without exploration; the max over actions in the TD target queries unobserved actions whose errors are never corrected. Data: 30k transitions from the expert acting randomly 70% of the time (return 53.9). BC recovered the expert (500 — unbiased noise, majority action is the expert's); plain offline DQN 103/100; DQN + CQL penalty (α = 1) 500/500. Conservative methods: CQL, BCQ, IQL; Decision Transformer (return-conditioned sequence modelling); evaluate with off-policy evaluation carefully.

## 1.7 Landscape and practice
Model-based (Dyna, PETS, MuZero, Dreamer), search + learning (AlphaZero), exploration bonuses (RND, curiosity), RL for LLMs (RLHF with PPO, DPO, GRPO — notebook 31). Report several seeds; implementation details matter; rewards get hacked.

---

# PART 2 — BAYESIAN MACHINE LEARNING

## 2.1 Bayesian inference and conjugacy
Posterior ∝ likelihood × prior; predictions average over the posterior: $p(y_*\mid x_*, \mathcal D) = \int p(y_*\mid x_*, \theta)\,p(\theta\mid\mathcal D)\,d\theta$. Conjugate example: Bayesian linear regression with Gaussian prior and noise — Gaussian posterior $\Sigma_N = (\alpha I + \beta\Phi^\top\Phi)^{-1}$, $m_N = \beta\Sigma_N\Phi^\top y$; posterior mean = ridge with $\lambda = \alpha/\beta$ (verified); predictive variance = noise + $\phi^\top\Sigma_N\phi$, growing away from data (0.18 inside vs 2.69 beyond in notebook 49). Evidence $p(\mathcal D)$ for model comparison (Bayes factors).

## 2.2 Gaussian processes
Prior over functions: any finite set of values is jointly Gaussian with covariance $k(x, x')$. Kernels: RBF (smooth), Matérn (rougher), periodic; sums/products compose assumptions. Posterior mean $K_*^\top K_y^{-1}y$, covariance $K_{**} - K_*^\top K_y^{-1}K_*$ via Cholesky, $O(n^3)$ time / $O(n^2)$ memory (2,000 points: ~150 ms; practical to ~10⁴; beyond: sparse/inducing-point GPs, random features). Hyperparameters by maximising the log marginal likelihood (data fit − complexity: automatic Occam's razor; ours = scikit-learn's to 3 decimals). Calibration caveat: with 24 points the fitted noise was 0.089 vs true 0.15 → 95% intervals covered ~70%; with the true noise ~90% near data but 74% far from it, because a zero-mean RBF GP can't follow the function's linear trend — kernel choice matters as much as hyperparameters.

## 2.3 MCMC
Samples from an unnormalised posterior. Random-walk Metropolis: accept with $\min(1, \tilde p(\theta')/\tilde p(\theta))$; step size decides mixing (acceptance 0.93 → ESS 5 per 5,000 draws and R-hat 1.30; acceptance 0.46 → ESS 125, R-hat 1.004). Diagnostics: several chains, burn-in, **ESS** (from autocorrelation), **R-hat** (< 1.01). **HMC**: gradient-driven leapfrog trajectories + Metropolis correction; near-independent draws (ESS ≈ draws) and more ESS per density evaluation even in 2-D (0.048 vs 0.025); scales with dimension; NUTS auto-tunes trajectory length (Stan, PyMC, NumPyro). Ensemble samplers (emcee) need no gradients. Gibbs: sample each variable from its conditional (notebook 24).

## 2.4 Variational inference and Laplace
Maximise the ELBO $= \mathbb E_q[\log p(\mathcal D, \theta)] + H(q) = \log p(\mathcal D) - \mathrm{KL}(q\Vert p(\theta\mid\mathcal D))$ with reparameterised Monte Carlo gradients. Mode-seeking; mean-field ignores correlations and **underestimates variance**: on a posterior with correlation −0.88, mean-field VI gave sds 0.185/0.171 vs MCMC 0.377/0.351; full-covariance VI and Laplace (Gaussian at the mode with inverse-Hessian covariance) matched. Stochastic VI scales to large data; amortised VI = VAEs.

## 2.5 Uncertainty in neural networks
Deep ensembles (independent initialisations; strong, simple baseline), MC dropout (dropout at test time ≈ approximate VI), last-layer Laplace, SWAG. In notebook 49 (24 points, 1-D) the ensemble's spread rose ~15× in the data gap but stayed far below the GP's; MC dropout's spread was nearly flat across regions. Always validate calibration on held-out and shifted data. Aleatoric (noise) vs epistemic (model) uncertainty.

## 2.6 Bayesian optimisation
Surrogate (GP) + acquisition (expected improvement $= (f^* - \mu)\Phi(z) + \sigma\varphi(z)$; also UCB, Thompson sampling) → evaluate → refit. Branin, 30 evaluations, median of 10 runs: random search 2.10, TPE 0.84, GP-EI 0.488 (optimum 0.398). Best for expensive, low-dimensional (≲ 20) problems; TPE/random for high-dimensional, conditional or cheap ones. Fit surrogate hyperparameters each round; standardise targets.

---

# PART 3 — TRUSTWORTHY ML

## 3.1 Adversarial robustness
Threat model: $\lVert\delta\rVert_\infty \le \epsilon$ (or $L_2$, patches, physical). FGSM: $\epsilon\,\mathrm{sign}(\nabla_x\mathcal L)$; PGD: iterated, projected, random start — the standard strong attack. Digits CNN (98.7% clean): PGD-20 at ε = 0.1 → 55%, ε = 0.2 → 2%. Adversarial training (PGD-7 examples per batch, min–max objective): clean 97.6%, ε = 0.2 → 60% (held under PGD-100), ε = 0.3 → 10% (only protects its threat model). Transfer attacks (black-box), gradient masking (Athalye et al. 2018) — evaluate with adaptive attacks; certified defences (randomised smoothing) give provable radii.

## 3.2 Privacy and differential privacy
Membership inference: over-fit models have lower loss on training points (loss-threshold attack AUC 0.713 for a memorising MLP; 0.671 regularised). $(\epsilon, \delta)$-DP: neighbouring datasets give output distributions within factor $e^\epsilon$ (+δ). Laplace mechanism (scale Δ₁/ε; counting query error ±1/ε), Gaussian mechanism (σ = Δ₂√(2 ln(1.25/δ))/ε); composition; post-processing invariance. **DP-SGD**: per-example clipping (norm C) + Gaussian noise (σC) + RDP/PRV accountant for subsampling and composition. Notebook 50: with 500 examples ε ≈ 0.41 cost 7.5 accuracy points; with 5,000 examples ε ≈ 0.12 cost under 1 point — DP is cheap with lots of data. Report ε and δ with the accountant used.

## 3.3 Federated learning
FedAvg: broadcast global model → clients train locally (E epochs) → server averages weights by data size. IID clients: 97.2% after 30 rounds (centralised 98.7%); non-IID (two digit classes per client): 54.6% — client drift. FedProx (proximal term, 59.1% here), SCAFFOLD (control variates), personalisation. Secure aggregation + DP for privacy; communication and stragglers dominate cost; cross-device vs cross-silo.

## 3.4 Fairness
Criteria: demographic parity (selection rates), equal opportunity (TPR), equalised odds (TPR & FPR), calibration within groups. Impossibility: with different base rates, calibration and equal error rates can't both hold (Kleinberg et al.; Chouldechova). Notebook 50's synthetic lending data: dropping the group attribute narrowed the TPR gap only partly (0.70/0.33 → 0.66/0.42) because a postcode proxy remained; dropping the proxy → 0.62/0.50; biased labels still hurt group B; post-processing thresholds (Hardt et al.) equalised TPR (0.62/0.62) at −0.2 points accuracy and a higher FPR for B; a model trained on unbiased labels was calibrated in both groups yet had unequal TPR/FPR. Other mitigations: reweighing, constraints during training, adversarial debiasing; fix data collection and labels first.

## 3.5 Continual learning
Catastrophic forgetting: class-incremental digits 0–4 then 5–9 — plain fine-tuning: task 1 99.6% → 0%. Replay (200 images, ~22% of task 1): task 1 95.6%, average 97.0% (joint training 99.1%); 20 images still 81.9%. EWC (Fisher-weighted penalty) didn't help in the class-incremental setting (task 1 0%): the output layer, not just the features, is biased to new classes; EWC suits task-incremental setups. Other: LwF (distillation), generative replay, parameter isolation, adapters.

## 3.6 Calibration
Reliability diagrams, ECE, NLL, Brier. Over-confident nets (100 training images: confidence 0.970 at accuracy 0.919). Temperature scaling (one scalar fitted on validation NLL; T = 2.58): confidence 0.887, NLL 0.315 → 0.247, ECE 0.055 → 0.044, accuracy unchanged. Also Platt scaling, isotonic regression; recalibrate after distribution shift; calibration ≠ OOD detection.

---

# PART 4 — RAPID-FIRE QUESTIONS

**Why does DQN need a target network?** Without it the TD target moves with every update; values chase themselves and can diverge.

**Why experience replay?** Breaks temporal correlation between samples and reuses data.

**Where does overestimation come from?** The max over noisy estimates is biased upward; Double DQN decouples selection and evaluation.

**What does PPO's clip do?** Removes the incentive to move the new/old probability ratio outside [1−ε, 1+ε], making multi-epoch updates on one batch safe.

**What does λ in GAE trade off?** Bias (λ → 0, bootstrapped) vs variance (λ → 1, Monte Carlo).

**Why does behaviour cloning compound errors?** Mistakes lead to states absent from expert data; DAgger labels those states.

**Why is offline RL hard?** Values of actions never taken in the data can't be corrected, and the max exploits their errors; constrain the policy or penalise unseen actions.

**What does a GP's kernel encode?** Smoothness, length scale, periodicity, trends — the prior over functions.

**How are GP hyperparameters chosen?** Maximise the log marginal likelihood (fit vs complexity).

**How do you know an MCMC run converged?** Several chains from dispersed starts, R-hat < 1.01, adequate ESS, trace plots.

**Why HMC over random-walk Metropolis?** Gradients give long, high-acceptance moves; efficiency degrades much more slowly with dimension.

**Why does mean-field VI underestimate uncertainty?** KL(q‖p) is mode-seeking, and a factorised q can't represent correlations.

**When use Bayesian optimisation?** Expensive, noisy, low-dimensional black-box objectives.

**FGSM vs PGD?** One linearised step vs many projected steps with random starts; PGD is the strong baseline attack.

**What does (ε, δ)-DP guarantee?** Any output's probability changes by at most a factor e^ε (plus δ) when one record changes.

**What are DP-SGD's two key steps?** Per-example gradient clipping (bounds sensitivity) and calibrated Gaussian noise, plus privacy accounting.

**Is federated learning private?** Not by itself — updates leak; add secure aggregation and DP.

**Why can't a model satisfy all fairness criteria?** With different base rates, calibration and equal error rates are mutually incompatible.

**Why doesn't removing the protected attribute ensure fairness?** Proxies carry it, and biased labels carry historical bias.

**Best simple fix for catastrophic forgetting?** A replay buffer of old examples.

**What does temperature scaling change?** Confidence (softmax sharpness), not the predicted class.

**Why is FlashAttention faster if it does the same FLOPs?** Attention is memory-bound; tiling keeps blocks in SRAM and never writes the N×N matrix to HBM.

**What does the MoE auxiliary loss do?** Penalises uneven routing ($E\sum f_e\bar p_e$) so experts don't collapse onto a few favourites.

**Why can an SSM train like a CNN and run like an RNN?** A time-invariant linear recurrence unrolls into a convolution; Mamba's input-dependent parameters break that, so it uses a parallel scan.

**Does 90% sparsity make inference 10× faster?** Not without sparse kernels or structured/2:4 patterns; unstructured sparse matmul can be slower than dense.

**Why use temperature in distillation?** Softens the teacher's distribution so the ranking of wrong classes carries signal; $T^2$ rescales gradients.

**Why MFCCs rather than raw spectra?** They keep the spectral envelope and drop pitch harmonics — but don't remove vocal-tract-length differences.

**What is an octave error?** A pitch tracker picking twice (or half) the true period, e.g. when the true lag is outside the search range.

**Why CTC for ASR?** The alignment between audio frames and labels is unknown; CTC marginalises over all alignments.

**Confidence vs lift?** High confidence into a popular item says nothing; lift compares with the item's base rate.

**Why not drop censored patients?** They're the long survivors; dropping them biases survival down and hazard ratios towards 1.

**CRF vs HMM?** CRF is discriminative ($P(y\mid x)$), allowing overlapping features of the whole input; both use forward/Viterbi.

**When does an EKF fail?** Strong non-linearity or multi-modal posteriors; use a UKF or a particle filter.

**When use a genetic algorithm?** Combinatorial, non-differentiable or noisy problems without a good specialised algorithm.

**Fuzzy membership vs probability?** Membership is degree of truth of a vague statement; probability is uncertainty about a crisp one.

**Why does GQA barely hurt quality but cut the cache 4–8×?** Keys/values are highly redundant across heads; queries keep their diversity.

**What is MLA's absorption trick, and why does RoPE break it?** $q^\top W_{UK}c = (W_{UK}^\top q)^\top c$, so attend over cached latents; a position-dependent rotation between $W_{UK}$ and the dot product prevents folding it, hence a separate small RoPE key.

**Sliding window vs sparse attention?** SWA picks tokens by position (recent); DSA picks by content with a learned indexer — it can reach a fact 100k tokens back.

**Why do linear-attention models keep some full-attention layers?** A fixed-size state can't store many exact associations; one attention layer restores precise recall.

**Delta rule vs additive update?** Delta writes $\beta(v - Sk)$ — corrects the stored value for that key (overwrites); additive just sums, so updates average with old values and crosstalk accumulates.

**What does Mamba-2's state-space duality buy?** Parallel (attention-like) training and recurrent ($O(1)$ per token) inference for the same layer.

**Why does a RoPE model fail beyond its training length, and how do PI/YaRN help?** Unseen rotation angles; interpolation maps them back into the trained range (YaRN only for low frequencies, plus a logit temperature).

**Why does chain of thought help?** Each generated token adds a forward pass of serial computation; the context becomes a scratchpad.

**Outcome vs process rewards?** Outcome: cheap, robust, sparse, rewards lucky chains; process: dense credit per step, costly labels, hackable — great for reranking/search.

**Is a chain of thought a faithful explanation?** Not necessarily; test by corrupting or truncating steps and by hint experiments.

**Majority vote vs pass@k?** Majority is achievable without a verifier; pass@k is the ceiling with a perfect verifier.

---

# PART 5 — EFFICIENT AND MODERN ARCHITECTURES

## 5.1 FlashAttention and the online softmax
Standard attention materialises the $N\times N$ score matrix ($O(N^2)$ memory: 1 GB in fp32 at N = 16k per head). The **online softmax** keeps a running max $m$ and normaliser $\ell$ and rescales partial sums when $m$ grows, so softmax-weighted sums can be built one block at a time. **FlashAttention** tiles Q, K, V into on-chip SRAM blocks, never writes $P$ to HBM, and recomputes tiles in the backward pass: *exact* attention, $O(N)$ memory, far less memory traffic (the GPU bottleneck). Notebook 51: our tiled version equals standard attention; even on a CPU PyTorch's fused `scaled_dot_product_attention` was ~2× faster at N = 512 and ~4× at N = 2–4k. Related: paged/quantised KV caches, multi-query and grouped-query attention, sliding windows, linear attention (approximate).

## 5.2 Mixture of Experts
Router picks top-$k$ of $E$ expert FFNs per token; output = gate-weighted sum. Parameters ∝ $E$, compute ∝ $k$ (Mixtral 8×, top-2: ~47 B total, ~13 B active). **Collapse**: popular experts get more tokens and improve faster. **Switch auxiliary loss** $E\sum_e f_e\bar p_e$ (fraction routed × mean router probability) is minimised by uniform load; DeepSeek-V3 uses bias adjustment instead. Also capacity factors and token dropping; all experts must sit in memory. Notebook 51 (16-region task): dense h64 0.691; MoE 8×h64 top-1 at the same active compute 0.791 (no balancing; 3 of 8 experts received no inputs) → 0.814 (aux 1.0, shares 0.12–0.13 each); dense h512 (≈ 46× the compute) 0.819. Top-2: 0.814 at twice the active parameters.

## 5.3 State-space models
$h_t = \bar A h_{t-1} + \bar B x_t,\ y_t = Ch_t$, $\bar A = e^{\Delta A}$. If time-invariant, unrolls to a convolution with kernel $C\bar A^k\bar B$ → train in parallel with the FFT ($O(N\log N)$), run as an RNN at inference ($O(1)$ per token, constant memory: a 16-number state vs a 12.8 M-number KV cache at 100k tokens for one layer/channel, head dim 64). Notebook 51: recurrence = FFT convolution exactly; 0.9 ms vs 6.8 ms at N = 4096. **S4**: structured $A$ for long memory. **Mamba**: $\Delta, B, C$ depend on the input (**selective**) — no longer a convolution, so a hardware-aware parallel scan. Retaining one value across filler: LTI state 4.5e-5 left after 10 tokens; selective 0.905 after 100, 0.368 after 1,000. Hybrids (Jamba, Griffin) keep a few attention layers for exact long-range retrieval.

## 5.4 Pruning
Magnitude pruning + fine-tuning; unstructured (individual weights) vs structured (neurons, channels, heads) vs semi-structured 2:4 (NVIDIA sparse tensor cores). Notebook 51 (digits MLP, 84k weights, 0.978): after fine-tuning 90% sparsity → 0.976, 95% → 0.941, 98% → 0.544; without fine-tuning 90% → 0.828. Structured to 25% of neurons (8,970 parameters): 0.976. Gradual pruning at equal budget: no gain at 95% (0.959 vs 0.965), clear gain at 98% (0.796 vs 0.741). A 95%-sparse matrix in PyTorch's sparse format multiplied ~45× *slower* than dense (118 vs 2.6 ms): unstructured sparsity saves memory, not time, without special kernels. Lottery ticket hypothesis (Frankle & Carbin).

## 5.5 Knowledge distillation
$\mathcal L = \alpha T^2\,\mathrm{KL}(\mathrm{softmax}(z_t/T)\Vert\mathrm{softmax}(z_s/T)) + (1-\alpha)\mathrm{CE}$; $T^2$ keeps gradient scale. Dark knowledge = the teacher's ranking of wrong classes. Notebook 51 (teacher 301k params, 0.980; students with 150 labels): on the same 150 images distillation *hurt* the 16-unit student (0.765 → 0.659) and barely helped the 32-unit one (0.848 → 0.862); distilling on all 1,257 images *without labels* (teacher outputs only) helped both (0.797, 0.888). For the tiny student, T = 1 beat T = 2 and 8. Lessons: big transfer sets, enough student capacity, tune $T$ and $\alpha$. Used for DistilBERT, small LLMs, sequence-level distillation; related: self-distillation, born-again networks.

## 5.6 Low-rank layers and depthwise-separable convolutions
Truncated SVD $W\approx U_r\Sigma_rV_r^\top$: $r(m+n)$ instead of $mn$ parameters. Notebook 51: rank 16 of a trained 256×256 layer (12% of its parameters) kept full accuracy (0.978) with no retraining; rank 8 → 0.972. LoRA applies the idea to the fine-tuning update. Depthwise-separable conv: $k^2C_{in} + C_{in}C_{out}$ instead of $k^2C_{in}C_{out}$ (8.4× fewer for 3×3, 64→128; MobileNet, Xception, EfficientNet). Fewer FLOPs ≠ lower latency: always measure on target hardware.

---

# PART 6 — SPEECH AND AUDIO

## 6.1 Sound and the source–filter model
Speech sampled at 16 kHz (content up to 8 kHz); dB $= 20\log_{10}(A/A_0)$. **Source**: glottal pulses at $f_0$ (≈ 85–180 Hz men, 165–255 Hz women) → harmonics at multiples of $f_0$. **Filter**: vocal-tract resonances (**formants** $F_1, F_2, F_3$) set the vowel: /i/ low $F_1$, high $F_2$; /a/ high $F_1$; /u/ low $F_1$, $F_2$. Shorter tracts scale all formants up. Pitch says *who/how*; the envelope says *what*.

## 6.2 Pitch and formants
**Pitch**: autocorrelation peak at lag $1/f_0$ in 30–40 ms frames with parabolic refinement; **YIN** (normalised difference function) and **pYIN** (probabilistic tracking) are more robust. Notebook 52: ours and librosa's YIN agree within 0.5 Hz, also at 0 dB SNR. **Octave errors**: a 450 Hz voice with the search capped at 400 Hz → 225 Hz. **LPC**: all-pole model $1/A(z)$ of the tract from the autocorrelation normal equations, solved by **Levinson–Durbin** in $O(p^2)$ (ours = a direct Toeplitz solve; librosa uses Burg's method, a different estimator); formants = pole angles × $f_s/2\pi$, bandwidths from radii; pre-emphasis first; rule-of-thumb order ≈ $f_s$/1000 + 2 (notebook 52 uses 14 for three formants). Recovered every vowel's $F_1$–$F_3$ within ~3.5% for two tract lengths. Harder for high-pitched voices (sparse harmonics).

## 6.3 Mel spectrograms and MFCCs
Mel scale $m = 2595\log_{10}(1 + f/700)$; triangular filters equally spaced in mel on the power STFT, then log → **log-mel** (ours = librosa's HTK filterbank to 1e-9). **MFCC** = DCT-II of log-mel, keep ~13: decorrelated envelope description (suited GMM–HMMs); deltas add dynamics. Modern models take log-mel (Whisper: 80 mel bins — 128 in large-v3 — 25 ms windows, 10 ms hop) or raw waveforms (wav2vec 2.0).

## 6.4 What features remove (and don't)
Vowel classifier trained on low-pitched, long-tract speakers (all 1.000 on similar speakers). Pitch-only shift: MFCC 0.944 > log-mel 0.876 > raw log spectrum 0.826 — MFCCs discard the harmonic comb. Tract-length-only shift (formants +15–25%): all drop and MFCC is *worst* (0.548 vs 0.720 log-mel). Both: 0.48–0.58. MFCCs separate pitch from content, not vocal-tract length → **VTLN**, many speakers, pitch/formant augmentation, per-speaker normalisation (CMVN). The number of mel bands changed the shifted-speaker accuracy a lot (20 bands 0.766 vs 40 0.528) without fixing it.

## 6.5 Robustness: noise augmentation and SpecAugment
Small CNN on log-mel vowel patches, accuracy at 30/10/0/−5 dB SNR: clean-trained 0.992/0.384/0.302/0.236; noise-augmented (0 and 10 dB) 0.986/0.980/0.878/0.478 — the biggest win, but only for the noise levels it covers; **SpecAugment** (random frequency and time masks) 0.952/0.508/0.354/0.226 — small gain in noise, cost on clean; combined with noise augmentation it was *worse* than noise alone (0.918 at 10 dB). SpecAugment shines for large models on long utterances (its original setting). Test under deployment conditions.

## 6.6 Speech recognition with CTC
Per-frame distribution over symbols + blank; CTC sums over all alignments (forward algorithm; notebook 47); greedy or beam decoding (+ language model). CNN + GRU on log-mel frames of synthetic 2–5-vowel utterances: phone error rate 0.3% (99.3% utterances exact); at 10 dB SNR 73.7% for the clean-trained model vs 37.2% when trained with noise. Metric: **WER/PER** = (substitutions + deletions + insertions) / reference length. CTC assumes conditionally independent outputs → **RNN-T** (streaming, on-device) and **attention encoder–decoders** (Whisper) model output dependencies.

## 6.7 Landscape
ASR: MFCC + HMM–GMM → hybrid HMM–DNN with WFST decoding → CTC (DeepSpeech), RNN-T, Conformer, Whisper (680k hours weakly supervised). Self-supervised: wav2vec 2.0, HuBERT (masked prediction on raw audio). TTS: Tacotron-style acoustic models + neural vocoders (WaveNet, HiFi-GAN); codec language models (VALL-E). Speaker verification: x-vectors/ECAPA embeddings, cosine scoring, EER. Audio events: CNNs on log-mel (PANNs), AST, CLAP. Enhancement: Wiener/spectral subtraction → mask-estimating networks, Conv-TasNet. Metrics: WER, MOS, EER, SI-SDR.

---

# PART 7 — CLASSICAL METHODS ROUND-UP

## 7.1 Association rules
Support $s(X)$, confidence $c(X\to Y) = s(X\cup Y)/s(X) \approx P(Y\mid X)$, lift $= c/s(Y)$ (1 = independent). **Apriori**: level-wise candidate generation pruned by downward closure (every subset of a frequent itemset is frequent); **FP-growth**: prefix tree, no candidates (faster on dense data). Notebook 53: our Apriori finds the same 107 itemsets as mlxtend; planted patterns top the list by lift (5.83, 3.59); rules into very popular items have confidence ~0.65 but lift ≈ 1.05 — confidence alone is misleading. A planted 80%-confidence rule on an item in < 1% of baskets was missed entirely at 5% minimum support. Beware multiple comparisons; co-occurrence ≠ causation.

## 7.2 Survival analysis
Right-censoring: we know only that $T >$ the last observation time. $S(t) = P(T > t)$; hazard $h(t)$. **Kaplan–Meier** $\hat S(t) = \prod_{t_i\le t}(1 - d_i/n_i)$ — censored subjects stay in the risk set until they leave. **Log-rank** test compares observed and expected events per group. **Cox** $h(t\mid x) = h_0(t)e^{\beta^\top x}$, fitted by partial likelihood (Newton; Breslow ties), $e^\beta$ = hazard ratio; check proportional hazards (Schoenfeld residuals). **C-index** = survival AUC. Notebook 53 (600 simulated patients, 54% censored): KM matches statsmodels and the truth (S(4) 0.497 vs 0.482); dropping censored patients gives 0.076, treating censoring as death 0.258. Log-rank χ² = 23.7; Cox HR for treatment 0.531 [0.418–0.675] vs true 0.5, age 1.026 vs 1.03 (= statsmodels); C-index 0.616. Fitting Cox on uncensored patients only: HR 0.869 — the effect almost disappears.

## 7.3 Conditional random fields
Linear-chain CRF: $P(y\mid x) \propto \exp\sum_t[\psi(y_t, x, t) + A_{y_{t-1}y_t}]$; $Z(x)$ by the forward algorithm $O(TK^2)$ (checked against brute force over 625 sequences); Viterbi decoding; train by maximising log-likelihood. **Discriminative** (vs HMM), so features can overlap and look at the whole input. Notebook 53's BIO tagging: with context features an independent classifier is already perfect (F1 1.000); with current-word features only, independent F1 0.710 with 54 invalid I-without-B transitions vs CRF F1 0.911 and 0 invalid (CRFsuite: 0.911). Learned O → I-PER score −7.56, B-PER → I-PER +3.36. Decoding the CRF's emissions without $A$: F1 0.544 — emissions and transitions are trained jointly. Neural versions: BiLSTM-CRF, transformer + CRF. Evaluate entity-level F1, not token accuracy (0.941 vs F1 0.710).

## 7.4 Non-linear filtering
**EKF**: linearise $f, h$ with Jacobians at the current estimate, then Kalman updates; cheap, fails on strong non-linearity or multi-modality. **UKF**: sigma points. **Particle filter**: propagate samples through the true dynamics, weight by likelihood, resample (multinomial here; systematic resampling has lower variance); handles anything, costs many samples; degeneracy in high dimension. On the univariate growth model ($y = x^2/20$: sign ambiguity) RMSE over 10 runs: EKF 20.26, particle filter 4.50 (2,000 particles), 4.58 (100), 4.50 (10,000, 16× the time of 500).

## 7.5 Evolutionary algorithms
Population, fitness, selection (tournament), crossover, mutation. GA on a 0/1 knapsack: 55.6% → 78.0% → 98.5% of the DP optimum after 20/100/300 generations — while the greedy value/weight heuristic found the optimum outright on this instance: use problem-specific algorithms when they exist. **Evolution strategies** (Gaussian mutation, step-size adaptation; CMA-ES), **differential evolution**. On 10-D Rastrigin: gradient descent 87.9 (stuck in a local minimum), (μ, λ)-ES 2.41, scipy DE 5.64 — far better, not exactly global, tens of thousands of evaluations. Use for non-differentiable, combinatorial, noisy, parallel problems; for expensive objectives use Bayesian optimisation.

## 7.6 Fuzzy logic
Membership degrees in [0, 1]; AND = min, OR = max; Mamdani: fuzzify → rule firing strengths → clip output sets → aggregate (max) → defuzzify (centroid). Tipping example: within 0.4 percentage points of scikit-fuzzy everywhere. Interpretable, data-free, smooth; rule bases grow combinatorially. Sugeno systems; ANFIS learns parameters. Membership ≠ probability (vagueness vs uncertainty).

---

# PART 8 — MODERN ATTENTION AND LONG CONTEXT

## 8.1 The KV cache and MQA/GQA
Per token per layer the cache holds $2Hd_h$ numbers. 8B-class (32 layers, 32 heads × 128, bf16): MHA 512 KB/token (62.5 GB at 128k tokens), GQA with 8 KV heads 128 KB (15.6 GB), MQA 16 KB, MLA (512 + 64) 36 KB (4.4 GB). GQA shares each KV head across a group of query heads (`enable_gqa=True` in PyTorch SDPA = repeating KV heads). Memory, not FLOPs, limits batch size and context at serving time.

## 8.2 Multi-head latent attention (MLA)
Cache one latent $c_t = W_{DKV}x_t$ ($d_c$ = 512 in DeepSeek-V2/V3); keys/values are $W_{UK}c_t$, $W_{UV}c_t$. **Absorption**: $q^\top W_{UK}c = (W_{UK}^\top q)^\top c$ — attend in latent space, fold $W_{UV}$ into the output projection; never materialise K/V (notebook 54: absorbed = naive). RoPE sits between $W_{UK}$ and the dot product and breaks absorption → **decoupled RoPE**: a small shared positional key (64) cached beside the latent. Used by DeepSeek-V2/V3 and Kimi K2.

## 8.3 Sliding windows and local/global hybrids
SWA: attend to the last $W$ tokens; cache capped at $W$, compute $O(NW)$; information beyond $W$ only travels through depth. Hybrids interleave local and global layers (Gemma 3: 5 local : 1 global). Notebook 54 (associative recall, 32 pairs, length 96): window 16 → 0.11; window 48 → 0.916 at 96 but 0.016 at 256; SWA + one full layer → 1.000 (0.805 at 256). Attention sinks: keep the first tokens in the window (StreamingLLM).

## 8.4 Learned sparse attention (DSA)
DeepSeek Sparse Attention (V3.2-Exp): a **lightning indexer** (few ReLU heads, low precision) scores all previous tokens, $I_{t,s} = \sum_j w_{t,j}\mathrm{ReLU}(q^I_{t,j}\cdot k^I_s)$; top-$k$ (2,048) tokens go to full attention; the indexer is trained to match dense attention with KL (warm-up with the model frozen, then jointly). Indexer still $O(N^2)$ but cheap; core attention $O(Nk)$. Notebook 54: an indexer trained to imitate a 2-layer model's attention let it read 1 token per query at 0.990 recall (2 tokens: 0.999) vs 0.016 most-recent and 0.031 random — but only when the indexer saw the same local context as attention (token-only indexer: 0.264 at top-8). Relatives: NSA (block compression + selection), MoBA, Quest.

## 8.5 Linear attention, Mamba-2, DeltaNet, Gated DeltaNet, KDA
Drop softmax: $o_t = S_tq_t$ with a $d_v\times d_k$ state — an RNN, $O(1)$ per token, no KV cache. Updates: linear attention $S + vk^\top$; **Mamba-2/GLA** $\alpha_tS + vk^\top$ (scalar decay); **DeltaNet** $S + \beta(v - Sk)k^\top$ (write the error: online regression on key→value); **Gated DeltaNet** (Yang et al., 2024) decay + delta; **KDA** (Kimi Linear, 2025) per-channel decay. **State-space duality** (Mamba-2): scalar-decay recurrence = masked attention with $L_{ts} = \prod_{r=s+1}^t\alpha_r$ → parallel training, recurrent inference (checked numerically). Delta rule chunk-parallel via WY representation. As memories: additive crosstalk grows with pairs (error 0.50 → 1.90 for 8 → 128 pairs in 32-d); delta keeps recent pairs sharp (≈0.3), overwrites updated keys (additive averages them).

## 8.6 Fixed-size memory vs recall
Notebook 54 (width 64, state 2,048 numbers/layer): Mamba-2-style 0.997 at the trained length but 0.022 with filler to 256 (it forgets); Gated DeltaNet 0.999 at all lengths. Width 32 (state 512 for 32 pairs): Mamba-2-style 0.604, Gated DeltaNet 0.323 (one seed — capacity or optimisation), full attention 1.000, GDN + one attention layer 1.000. A KDA (per-channel decay) model in a separate development run at width 32 reached 0.267 **[measured, not in the notebook]**. Hence hybrids: Qwen3-Next and Kimi Linear ≈ 3 linear : 1 full attention; Nemotron-H Mamba-2 + few attention layers; Jamba; MiniMax. "O(N) on paper ≠ faster": needs kernels (FLA, chunked scans) and serving support (vLLM, SGLang).

## 8.6a Block-sparse and compressed attention, cross-layer sharing, CED (2026 designs; notes only)
Descriptions below are **[reported]** from the papers and Sebastian Raschka's LLM Architecture Gallery; they are not implemented in notebook 54.
- **QSA (Qwen Sparse Attention)**, e.g. Qwen3.8-Flash-Next: like DSA a learned indexer ($\sum_\text{heads}\mathrm{ReLU}(q\cdot k)$), but it scores **blocks**: keys are mean-pooled over complete 4-token blocks (normalised, RoPE at the block's first position), the top 512 blocks (≤ 2,048 tokens) are expanded back to tokens, plus the current incomplete block. Selecting a block brings its neighbours along (good for locality and kernels, coarser than DSA's per-token choice). Used in a 3 Gated DeltaNet : 1 QSA layer pattern, so only a quarter of layers grow a KV cache.
- **CSA / HCA (DeepSeek-V4)**: shorten the **number** of cache entries rather than their size (MLA shrinks each entry). CSA pools every 4 positions into one entry and a top-k indexer picks among them; HCA pools 128 positions into one and attends densely over all of them; both keep a 128-token uncompressed local window; layers alternate. Reported whole-model cost at 1M context vs V3.2: V4-Pro 27% of per-token FLOPs and 10% of KV cache; V4-Flash 10% and 7% (other changes contribute too).
- **CSA2 (DeepSeek-V4.1-Flash)**: shares global KV **across layers** and reuses selections. Each layer is *full* (own KV + indexer), *reindex* (reuses an earlier layer's KV and indexer keys, own indexer queries, fresh top-k) or *reuse* (reuses KV and top-k indices, no indexer); each keeps its own queries and sliding-window KV. Reported global KV ≈ 890 bytes/token (≈ ¼ of V4-Flash).
- **CED (causal encoder–decoder, DeepSeek-V4.1-Flash)**: splits a 40-layer stack into a 20-layer causal "encoder" and 20-layer "decoder"; the decoder's global KV is projected from the encoder's final hidden state, so prefill needs only the first half for global KV (sliding-window KV replayed only for the last 128 tokens). The paper estimates prefill cost falls from $O(NL)$ to ≈ $O(NL/2)$ — an analytical estimate, not a measured speed-up. Motivation: agents re-read long contexts, so prefill dominates.
- Common thread (2025–26): optimise **across heads** (GQA, MLA), **tokens** (SWA, DSA, QSA, CSA), **layers** (CSA2 sharing, CED) and **memory** (Gated DeltaNet, KDA) — and kernel support (vLLM, SGLang, cuDNN) decides whether the theory turns into speed.

## 8.7 Gates and the residual stream
**Gated attention** (Qwen, Qiu et al. 2025): sigmoid gate on SDPA output per head — stability, better long context, removes attention sinks (softmax must put mass somewhere; a gate can output zero). **Hyper-connections**: $n$ residual streams with learned read/write/mix; **mHC** (DeepSeek): Sinkhorn–Knopp projects mixing matrices to doubly stochastic → products stay bounded (notebook 54: unconstrained gain 452 after 60 layers vs exactly 1). **Looped transformers**: reuse blocks across depth (parameters ↓, compute unchanged; adaptive depth).

## 8.8 Long context and RoPE scaling
RoPE angle $m\theta_i$, $\theta_i = b^{-2i/d}$; unseen angles beyond the training length break attention. **PI**: $m/s$ (squashes high frequencies). **NTK-aware**: base $b s^{d/(d-2)}$. **YaRN**: per-frequency ramp (keep dims with many rotations within $L$, interpolate those with < 1) + logit temperature $(0.1\ln s+1)^2$; LongRoPE searches per-dimension factors. Notebook 54 (trained at 96): plain RoPE 0.852 / 0.493 / 0.309 at 192 / 256 / 384; PI and YaRN ≈1.000 at all without fine-tuning (toy: content matching needs little positional precision — in LMs PI needs fine-tuning); NTK 0.654 at 384; fine-tuning plain RoPE at 256 → 0.999 there but 0.854 at 384. Evaluate with RULER, multi-needle, long-document QA (lost in the middle), not one needle.

---

# PART 9 — TRAINING REASONING: CHAIN OF THOUGHT, RLVR AND TEST-TIME COMPUTE

Notebook 55 runs the experiments below (≈70 min on a CPU). Foundations are in notebook 31 (SFT, reward models, DPO, GRPO on two-digit sums, pass@k). How the figures below are labelled:
- **[measured]**: from notebook 55 (one seed; a 3-layer, ~0.6 M-parameter character GPT on a CPU);
- **[reported]**: from the cited paper (approximate, rounded);
- **[typical]**: the qualitative pattern usually seen, not a measurement.

## 9.1 Why chain of thought helps a fixed-depth model
A transformer does a fixed amount of serial computation per token (its depth). Writing intermediate results turns one hard step into several easy ones, and each generated token becomes input to the next pass — the context acts as a scratchpad. Theory: with enough intermediate steps, transformers can solve serial problems they provably can't in one pass (Feng et al. 2023; Merrill & Sabharwal 2024).

**[measured]** Sums of 2–4 two-digit numbers, 2,000 training examples per length, the same 3-layer model:

| Format | 2 numbers | 3 numbers | 4 numbers | 5 numbers (unseen) |
|---|---|---|---|---|
| Direct answer `Q:12+34+56?A:102.` | 0.957 | 0.827 | 0.163 | 0.000 |
| Chain of thought `A:12+34=46,46+56=102>102.` | 1.000 | 0.957 | 0.777 | 0.000 |

Chain of thought (CoT) makes 4-number sums learnable at this depth; neither format generalised to 5 numbers, because the model's learned absolute position embeddings never saw those lengths. Its 5-term chains started mid-sequence, skipping the first numbers. Depth also matters on its own (direct format at 4 terms: 1 layer 0.083, 6 layers 0.357), and a 1-layer CoT model scored only 0.043 — chains substitute for depth only once a single step can be executed. CoT helps with *depth*, not automatically with *length generalisation* (that needs relative positions, varied lengths in training, or curricula).

## 9.2 Getting chains: prompting, SFT, distillation
- **Prompting**: "let's think step by step" (zero-shot CoT; Kojima et al. 2022) or few-shot worked examples (Wei et al. 2022). **[reported]** CoT prompting helped mainly large models (≳100 B parameters in 2022); small models often got worse.
- **SFT on reasoning traces** (human-written, or generated then **filtered by a verifier**: rejection sampling, STaR — Zelikman et al. 2022).
- **Distillation**: fine-tune a small model on a strong reasoner's verified traces. **[reported]** DeepSeek-R1's distilled Qwen/Llama models (1.5 B–70 B) outperformed RL applied directly to the small models; for small models, distillation is cheaper and better than RL from scratch. **[measured, notebook 55]** 2,484 verified self-generated chains + 150 human demos per length → 0.997 / 0.757 / 0.463 (2 / 3 / 4 terms) vs 0.053 / 0.023 / 0.010 from the demos alone — the most effective lever in the notebook.

## 9.3 Reinforcement learning with verifiable rewards (RLVR)
Reward only what a program can check — the final answer (maths), unit tests (code), format — and optimise with a policy gradient. **GRPO** (Shao et al. 2024): sample $G$ answers per prompt, advantage $A_i = (r_i - \bar r)/\mathrm{std}(r)$ within the group, PPO-style clipped update, KL penalty to a reference; no value network. **[measured, notebook 31]** two-digit sums: SFT 0.348 → GRPO 0.632 greedy accuracy from a checker alone. **[measured, notebook 55]** on top of a good CoT model, 150 GRPO iterations did *not* help (4 terms 0.777 → 0.757 outcome / 0.753 process reward), and from a very weak model (≈2–5% accurate) almost every group was all-wrong, so nothing was learned: RLVR amplifies abilities the model already shows sometimes and needs room (capacity, many updates) to improve. Removing the KL penalty with a 4× learning rate made it worse (0.630).
- **[reported]** DeepSeek-R1-Zero (RL from a base model, no SFT): AIME 2024 pass@1 rose from ~16% to ~71% during RL (~87% with majority voting); responses grew from hundreds to thousands of tokens, and re-checking/backtracking ("aha moment") appeared without being taught. R1 added a small cold-start SFT set for readability, then RL, rejection-sampling SFT and a final RL stage.
- **[typical]** Groups where all answers are right or all wrong give zero advantage → filter prompts to the model's frontier (DAPO's dynamic sampling); training reward rises while response length grows; entropy can collapse (fix: clip-higher, entropy bonus).
- Variants and fixes: **Dr. GRPO** removes the per-sequence length normalisation and std scaling that bias GRPO towards long wrong answers; **DAPO** (decoupled clipping, dynamic sampling, token-level loss, overlong shaping); RLOO and REINFORCE++ as simpler baselines.

## 9.4 Outcome vs process rewards
- **Outcome reward model / checker (ORM)**: scores only the final answer — cheap; but rewards lucky guesses and chains with wrong steps that end correctly.
- **Process reward model (PRM)**: scores each step. **[reported]** Lightman et al. 2023 ("Let's verify step by step", MATH, best-of-1,860 reranking): PRM ≈ 78% vs ORM ≈ 72% solved; PRM800K = 800 k human step labels. Automatic step labels from Monte-Carlo rollouts (Math-Shepherd).
- **[typical]** PRMs are expensive and can be hacked (many short "safe" steps); recent RLVR pipelines (DeepSeek-R1) used rule-based outcome rewards only and reported PRMs weren't worth it at scale. PRMs remain useful for search and reranking at test time.

## 9.5 Is the chain faithful?
A chain can be a post-hoc story rather than the cause of the answer.
- Tests: **corrupt** an intermediate step and see whether the answer follows (if not, the answer didn't depend on it); **truncate** the chain early; **add a hint** to the prompt and check whether the chain mentions using it (Turpin et al. 2023; Lanham et al. 2023).
- **[reported]** Chen et al. 2025 (Anthropic, "Reasoning models don't always say what they think"): models that used a planted hint mentioned it only a minority of the time (roughly 25% for Claude 3.7 Sonnet, 39% for DeepSeek-R1).
- **[measured, notebook 55]** Corrupting the first running sum by one: the final answer followed the corruption in 92% (3 terms) and 73% (4 terms) of cases and returned to the true sum in ≤ 2% — tiny models trained on exact traces are faithful almost by construction, because later steps copy earlier results. Large models can reach answers through shortcuts the chain doesn't show. Treat chains as useful but unverified evidence; monitor them (CoT monitoring for misbehaviour) without assuming completeness.

## 9.6 Test-time compute
- **Self-consistency** (Wang et al. 2022): sample several chains, take the majority final answer. **[reported]** gains of up to ~18 points on GSM8K for large 2022 models. **[measured, notebook 31]** GRPO model: pass@1 0.618, majority@16 0.660, pass@16 0.837 — voting helps a little; pass@k (an oracle picks the right sample) is the ceiling a verifier could reach. **[measured, notebook 55]** 4-term sums: majority@16 lifted the SFT model 0.69 → 0.81 but the GRPO model only 0.68 → 0.71; pass@16 0.95–0.96 for both.
- **Best-of-N with a verifier/PRM**, **beam or tree search** over steps, **sequential revision** (the model critiques and redoes its answer).
- **Long thinking**: reasoning models spend more tokens on harder problems; **budget forcing** (s1, Muennighoff et al. 2025: append "Wait" to extend thinking, cut it off to shorten). **[reported]** accuracy rises roughly with the log of thinking tokens, then plateaus.
- **Compute-optimal scaling** (Snell et al. 2024): **[reported]** for easy and medium problems, extra inference compute with a good strategy can beat a ~14× larger model; for the hardest problems pretraining compute wins.

## 9.7 Overthinking and adaptive reasoning
**[typical]** RL-trained reasoners write long chains even for trivial questions ("overthinking"): cost and latency without accuracy gains. Fixes: length penalties or rewards for correct-and-short answers, training on mixed data so the model learns when to think, explicit thinking budgets or "thinking on/off" modes (hybrid reasoning models), and routing easy queries to a non-thinking model. **[measured, notebook 55]** A model trained on a 50/50 direct/CoT mixture was much worse than either pure format (4 terms 0.055 vs 0.777 for pure CoT) and reasoned 43% of the time at every length; RL with a length penalty switched reasoning off almost entirely (1–6%) with no accuracy change, because its chains weren't better. Learning *when* to think needs reasoning that really helps on hard problems.

## 9.8 Recipe and pitfalls
Recipe: strong base model → (optional) cold-start SFT on clean CoT → RLVR with verifiable rewards on problems near the model's frontier (format + correctness rewards, KL or not, many samples per prompt) → rejection-sample the best traces for SFT → evaluate with pass@1 over several samples, majority@k and held-out benchmarks; distil into smaller models.

Pitfalls: **reward hacking** (checker loopholes, answer-format exploits, tests the code can game); **contaminated benchmarks**; reporting best-of-k as pass@1; judging reasoning by chain length; trusting chains as explanations; ignoring cost per correct answer; RL on problems that are all too hard or too easy (no learning signal).
