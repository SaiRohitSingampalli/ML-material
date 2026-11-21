# GENERATIVE AI ENGINEERING — GENERATIVE MODELS, POST-TRAINING, AGENTS, SERVING, MULTIMODAL AND SCALE

Interview-track companion to notebooks 29–35. Dense on purpose: learn each topic in its notebook, then revise here. Equations use GitHub-rendered LaTeX. Numbers quoted from the notebooks come from tiny CPU-scale experiments; they illustrate mechanisms, not production magnitudes.

| Part | Topic | Notebook |
|---|---|---|
| 1 | Flows, flow matching, conditional diffusion, DiT, evaluation | 29–30 |
| 2 | LLM post-training and reasoning | 31 |
| 3 | Agents: engineering and evaluation | 32 |
| 4 | LLM serving and performance | 33 |
| 5 | Self-supervised and multimodal learning | 34 |
| 6 | Distributed training | 35 |
| 7 | Rapid-fire questions | — |
| 8 | Dated review log (fast-moving topics) | — |

<!-- toc -->
**Contents**

- [PART 0 — CHEAT SHEET](#part-0--cheat-sheet)
- [PART 1 — FLOWS, FLOW MATCHING, CONDITIONAL DIFFUSION AND EVALUATION](#part-1--flows-flow-matching-conditional-diffusion-and-evaluation)
  - [1.1 Normalizing flows](#11-normalizing-flows)
  - [1.2 Continuous flows and flow matching](#12-continuous-flows-and-flow-matching)
  - [1.3 Conditioning and guidance](#13-conditioning-and-guidance)
  - [1.4 Latent diffusion and DiT](#14-latent-diffusion-and-dit)
  - [1.5 Editing](#15-editing)
  - [1.6 Evaluating generators](#16-evaluating-generators)
- [PART 2 — LLM POST-TRAINING AND REASONING](#part-2--llm-post-training-and-reasoning)
  - [2.1 The pipeline](#21-the-pipeline)
  - [2.2 SFT](#22-sft)
  - [2.3 Reward models](#23-reward-models)
  - [2.4 Optimising against an RM and reward hacking](#24-optimising-against-an-rm-and-reward-hacking)
  - [2.5 DPO and friends](#25-dpo-and-friends)
  - [2.6 RL with verifiable rewards and GRPO](#26-rl-with-verifiable-rewards-and-grpo)
  - [2.7 Test-time compute](#27-test-time-compute)
  - [2.8 Distillation](#28-distillation)
  - [2.9 Evaluation hygiene](#29-evaluation-hygiene)
- [PART 3 — AGENTS: ENGINEERING AND EVALUATION](#part-3--agents-engineering-and-evaluation)
  - [3.1 Anatomy](#31-anatomy)
  - [3.2 Tools and MCP](#32-tools-and-mcp)
  - [3.3 Safety in code, not just prompts](#33-safety-in-code-not-just-prompts)
  - [3.4 Context management](#34-context-management)
  - [3.5 Evaluation](#35-evaluation)
- [PART 4 — LLM SERVING AND PERFORMANCE](#part-4--llm-serving-and-performance)
  - [4.1 Phases](#41-phases)
  - [4.2 KV cache](#42-kv-cache)
  - [4.3 Batching](#43-batching)
  - [4.4 Memory management](#44-memory-management)
  - [4.5 Quantisation](#45-quantisation)
  - [4.6 Speculative decoding](#46-speculative-decoding)
  - [4.7 Scheduling at scale](#47-scheduling-at-scale)
  - [4.8 Cost](#48-cost)
- [PART 5 — SELF-SUPERVISED AND MULTIMODAL LEARNING](#part-5--self-supervised-and-multimodal-learning)
  - [5.1 Evaluating representations](#51-evaluating-representations)
  - [5.2 Contrastive learning](#52-contrastive-learning)
  - [5.3 Collapse and non-contrastive methods](#53-collapse-and-non-contrastive-methods)
  - [5.4 Masked modelling](#54-masked-modelling)
  - [5.5 CLIP](#55-clip)
  - [5.6 Vision–language models](#56-visionlanguage-models)
  - [5.7 Audio](#57-audio)
- [PART 6 — DISTRIBUTED TRAINING](#part-6--distributed-training)
  - [6.1 Arithmetic](#61-arithmetic)
  - [6.2 Data parallelism](#62-data-parallelism)
  - [6.3 Large batches](#63-large-batches)
  - [6.4 Mixed precision](#64-mixed-precision)
  - [6.5 Sharding](#65-sharding)
  - [6.6 Model parallelism](#66-model-parallelism)
  - [6.7 Memory and reliability](#67-memory-and-reliability)
- [PART 7 — RAPID-FIRE QUESTIONS](#part-7--rapid-fire-questions)
- [PART 8 — DATED REVIEW LOG (FAST-MOVING TOPICS)](#part-8--dated-review-log-fast-moving-topics)
<!-- /toc -->

---

# PART 0 — CHEAT SHEET

| Concept | Formula / rule | Watch out for |
|---|---|---|
| Change of variables | $\log p(x)=\log p(z)-\log\lvert\det\partial f/\partial z\rvert$ | needs invertible $f$ with cheap determinant |
| Flow matching loss | $\mathbb E\lVert v_\theta(x_t,t)-(x_1-x_0)\rVert^2$, $x_t=(1-t)x_0+tx_1$ | loss can't reach 0; measure samples |
| CFG | $v=v_u+w(v_c-v_u)$ | needs label dropout in training; $w\uparrow$ ⇒ fidelity ↑, diversity ↓ |
| FID / FD | $\lVert\mu_r-\mu_g\rVert^2+\mathrm{tr}(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2})$ | sample-size biased; feature-network dependent |
| Bradley–Terry | $P(y_w\succ y_l)=\sigma(r_w-r_l)$ | RM learns easy spurious cues |
| DPO | $-\log\sigma\big(\beta[\Delta_w-\Delta_l]\big)$, $\Delta=\log\pi_\theta/\pi_{ref}$ | learns whatever the preference data says |
| GRPO advantage | $A_i=(r_i-\bar r)/\mathrm{std}(r)$ within a group | zero signal if a group is all-right/all-wrong |
| pass@k | $1-\binom{n-c}{k}/\binom nk$ | vs **pass^k** $=p^k$ for consistency |
| KV cache bytes/token | $2\cdot L\cdot n_{kv}\cdot d_h\cdot\text{bytes}$ | dominates memory at long context |
| Pipeline bubble | $(p-1)/(m+p-1)$ | more micro-batches ⇒ more activation memory |
| Training memory | ≈16 bytes/param (bf16 weights+grads, fp32 master+Adam) | + activations |
| Training compute | $C\approx6ND$ FLOPs | MFU 30–50% typical |
| InfoNCE | $-\log\frac{e^{s(z_i,z_j)/\tau}}{\sum_{k\ne i}e^{s(z_i,z_k)/\tau}}$ | collapse without negatives/stop-grad |

---

# PART 1 — FLOWS, FLOW MATCHING, CONDITIONAL DIFFUSION AND EVALUATION

## 1.1 Normalizing flows
- Exact likelihood via change of variables; sampling in one pass.
- **Affine coupling** (RealNVP): $y_a=x_a$, $y_b=x_b\odot e^{s(x_a)}+t(x_a)$; inverse closed-form; $\log|\det J|=\sum s(x_a)$ (triangular Jacobian). Alternate the split; bound $s$ (tanh) for stability.
- Other designs: autoregressive flows (MAF fast density / slow sampling; IAF the reverse), Glow (1×1 invertible convs), neural spline flows, residual flows.
- **Limitation:** a continuous bijection can't change topology — disconnected modes get thin "bridges".
- Uses: density estimation, anomaly detection, flexible VI posteriors, physics/molecular sampling.

## 1.2 Continuous flows and flow matching
- ODE $\dot x_t=v_\theta(x_t,t)$ from noise ($t=0$) to data ($t=1$). Neural ODE/CNF training by ML is slow (simulate during training).
- **Conditional flow matching** (Lipman et al.; rectified flow, Liu et al.; stochastic interpolants, Albergo & Vanden-Eijnden — all 2022): regress onto $x_1-x_0$ along straight paths. The minimiser is the **marginal** velocity $\mathbb E[x_1-x_0\mid x_t=x]$, which transports the noise distribution exactly to the data distribution; conditional and marginal losses have equal gradients.
- Learned trajectories **curve** (averages of crossing lines) ⇒ few-step Euler sampling is poor (1 step collapses to the mean). Better solvers (Heun, DPM-Solver) help per evaluation.
- **Reflow**: regenerate coupled pairs $(z,\text{ODE}(z))$, retrain ⇒ straighter paths ⇒ 1–2-step sampling (1 step matched 16–32 original steps in notebook 29). Inherits the first model's errors.
- Diffusion ⊂ Gaussian-path flow matching: $x_t=\alpha_tx_1+\sigma_tx_0$. Noise ($\epsilon$), data ($x_1$), velocity ($v$) and score predictions are linear reparameterisations for a fixed path; differences are path, loss weighting and sampler. Every diffusion model has a deterministic **probability-flow ODE**.

## 1.3 Conditioning and guidance
- Condition = extra input (class embedding; text via cross-attention; pooled text vector via adaLN).
- **Label/prompt dropout** (≈10%) trains the unconditional model in the same network.
- **Classifier-free guidance** $v_u+w(v_c-v_u)$ samples (approximately) from $p(x)p(c\mid x)^w$: $w>1$ ⇒ precision/accuracy ↑, recall/diversity ↓; FID-optimal $w$ is moderate; very high $w$ oversaturates. Negative prompts replace $v_u$ with $v_{neg}$. Classifier guidance (2021) used a separate noisy classifier's gradient.

## 1.4 Latent diffusion and DiT
- **Latent diffusion** (Stable Diffusion): autoencoder compresses (e.g. 8× per side); generator runs in latent space; decoder once at the end. The autoencoder is the quality **ceiling**; normalise latent scale.
- **DiT**: patchify → transformer → unpatchify; **adaLN-Zero** (scale/shift/gate from $t$+condition, gates initialised to 0 ⇒ blocks start as identity). Scales predictably with GFLOPs; extends to video via spacetime patches. SD3/Flux = DiT-style (MM-DiT) + rectified flow. At tiny scale an MLP can beat a DiT (weaker inductive bias needs more data/compute).

## 1.5 Editing
- **SDEdit**: noise a real image to $t_0$, solve forward with a new condition; $t_0$ controls edit strength.
- **Inpainting** (RePaint-style): at each step paste the correctly noised known region.
- Others: ControlNet (spatial conditioning), image prompting/adapters, inversion (DDIM/flow inversion) + editing.

## 1.6 Evaluating generators
- FID/FD (fit Gaussians to features); **precision/recall** (k-NN manifolds, Kynkäänniemi 2019) separate quality from coverage; conditional accuracy; CLIPScore for text–image agreement; human preference.
- Always sanity-check metrics: noise ⇒ precision ↓; missing classes ⇒ recall ↓; repeated mean image ⇒ everything bad.
- **Memorisation**: nearest-training-neighbour distance of samples vs of real held-out images.
- Audio: FAD, WER/speaker similarity, MOS. Video: FVD, temporal consistency. Report sample count, feature network, NFE (steps).

---

# PART 2 — LLM POST-TRAINING AND REASONING

## 2.1 The pipeline
Pretraining (capability) → SFT (format/behaviour) → preference optimisation (RLHF/DPO) and/or RL with verifiable rewards → evaluation, safety tuning, distillation. Notebook 31: the base model solved addition in its own format (greedy 100%) but 0% in chat format; 300 SFT demos ⇒ 35%; same demos without pretraining ⇒ 5%.

## 2.2 SFT
- Mask the prompt in the loss; train on responses only.
- Small, high-quality sets; diversity of tasks matters more than volume; chat templates must match at inference.
- Data curation: dedup, quality filters/classifiers, **verifiers**, decontamination, mixture weights.
- Greedy decoding recovers the mode; sampling reproduces data noise (25% noisy pretraining ⇒ ~24% sampled errors).

## 2.3 Reward models
- Bradley–Terry on pairs; RM = LM body + scalar head on the last token; only differences matter.
- **Spurious features**: length, formatting, confidence, sycophancy. Easy cues are learned before hard ones (notebook 31: "!" outweighed correctness).
- Process vs outcome reward models (PRM scores each step).

## 2.4 Optimising against an RM and reward hacking
- Best-of-n, PPO-RLHF: proxy reward rises while true quality eventually falls (**Goodhart**; Gao et al., 2022 over-optimisation scaling).
- Defences: KL penalty to the SFT model, bigger/ensembled RMs, fresh on-policy preference data, verifiable rewards, monitoring a held-out gold metric.
- **PPO-RLHF** (InstructGPT): policy, reference, RM, value model; per-token KL penalty; GAE advantages.

## 2.5 DPO and friends
- Closed-form optimum of $\max\,\mathbb E[r]-\beta\,\mathrm{KL}(\pi\|\pi_{ref})$ ⇒ $r=\beta\log\frac{\pi}{\pi_{ref}}+\text{const}$ ⇒ DPO loss on pairs, no RM, no sampling.
- $\beta$: small ⇒ moves far from reference (KL 5.7 nats at β=0.01 vs 1.5 at β=1 in notebook 31).
- Offline: limited to the pairs' coverage; can lower likelihood of *both* responses. Variants: IPO, KTO (unpaired), ORPO, SimPO, online/iterative DPO.
- **Preference data is the specification**: DPO on biased annotators learned the bias fully ("!" rate 100%).

## 2.6 RL with verifiable rewards and GRPO
- Reward from a checker (maths answer, unit tests, format), not a learned model ⇒ hard to hack (but checkers can be gamed: weak tests, answer-format exploits).
- **GRPO** (DeepSeekMath, 2024): sample $G$ completions per prompt; $A_i=(r_i-\bar r)/\sigma_r$; PPO-clipped ratio + KL to reference (k3 estimator $\frac{\pi_{ref}}{\pi}-\log\frac{\pi_{ref}}{\pi}-1$); no value network. Variants (Dr. GRPO, DAPO) adjust normalisation, clipping and length bias.
- Curriculum: filter prompts so groups have mixed outcomes (all-correct/all-wrong groups give zero gradient).
- Reasoning models (e.g. DeepSeek-R1, 2025): long chain-of-thought emerges under outcome rewards; output length grows; distillation of verified traces into small models works well.
- Evidence suggests RLVR largely sharpens pass@1 and reduces diversity; pass@k at large k may not improve or can drop relative to the base model (Yue et al., 2025; Part 8) — active research.

## 2.7 Test-time compute
Self-consistency (majority vote), best-of-n with verifier/RM, tree search over steps, longer reasoning. Unbiased **pass@k** estimator from $n\ge k$ samples. Trade inference cost for accuracy; compare at equal compute.

## 2.8 Distillation
Rejection-sampling fine-tuning on **verified** teacher outputs (STaR / expert iteration when iterated). In notebook 31 a 6× smaller student trained on 5.9k verified answers reached 95% vs teacher 63% (unfiltered teacher data: 66%) — data quality and coverage dominate. Logit distillation (KL to teacher distribution) when logits are available.

## 2.9 Evaluation hygiene
Held-out problems excluded from every stage; contamination checks (n-gram overlap, canaries); multiple seeds; report greedy and sampled; LLM-as-judge validated against humans; track KL and length.

---

# PART 3 — AGENTS: ENGINEERING AND EVALUATION

## 3.1 Anatomy
Model + tools + **harness** (loop, parsing, validation, permissions, context management, stopping). Most reliability comes from the harness (notebook 32: same simulated model 42% → 93%).

## 3.2 Tools and MCP
- Tool = name + description + JSON Schema of inputs; validate every call; return errors as tool results so the model can self-correct.
- **MCP** (Model Context Protocol, introduced by Anthropic, Nov 2024; current revision **2026-07-28**, see Part 8): JSON-RPC 2.0, **stateless** — no `initialize` handshake; every request carries the protocol version and client info in `params._meta`; `server/discover` advertises versions, capabilities and identity; `tools/list` (name, description, `inputSchema`; cacheable via `ttlMs`/`cacheScope`); `tools/call` returns `content` (+ optional `structuredContent`) with `isError` for tool-execution errors, while unknown tools are JSON-RPC protocol errors; every result has `resultType`. Servers also expose resources and prompts; transports stdio / Streamable HTTP.
- Design tools to be: few and well-described, idempotent where possible, scoped (least privilege), with informative errors, paginated outputs.

## 3.3 Safety in code, not just prompts
- **Permission gates** / human approval for irreversible actions; allow-lists; amount limits; policy checks in code.
- **Prompt injection**: instructions inside tool outputs (web pages, emails, documents, notes). Treat tool output as untrusted data; limit what a compromised agent can do (capability scoping); summaries can drop injected text but also needed facts.
- Idempotency + loop detection + step limits.

## 3.4 Context management
Re-reading the whole history each step ⇒ quadratic token cost and overflow. Strategies: truncation (cheap; loses progress — 0% success on long tasks in notebook 32), summarisation/compaction (structured facts; ~half the tokens), external memory/notes, sub-agents with isolated contexts, retrieval. Prompt caching reduces re-read cost.

## 3.5 Evaluation
- **State-based** success checks (database, files, tests), not transcripts — agents claim success they didn't achieve (30% of naive-harness success claims false).
- Many runs; bootstrap CIs; **pass@k** (any of k succeeds) vs **pass^k** (all k succeed; consistency; τ-bench). 90% per-task success ⇒ pass^8 ≈ 43%.
- Failure taxonomy (crash, wrong action, out-of-scope action, loop, step limit, premature stop) drives fixes.
- **Cost per successful task**, latency, steps, tokens.
- Benchmarks: SWE-bench (repo tests), τ-bench (tool-use with policy and DB state), WebArena/OSWorld (environments).
- Ablations separate harness effects from model effects.

---

# PART 4 — LLM SERVING AND PERFORMANCE

## 4.1 Phases
**Prefill**: whole prompt in one pass; compute-bound; sets **TTFT**. **Decode**: one token per pass; memory-bandwidth-bound (stream all weights + KV cache); sets **TPOT**/ITL. Hence output tokens cost more than input tokens.

## 4.2 KV cache
Bytes/token $=2Ln_{kv}d_h\cdot$bytes. 8B-class GQA (32 layers, 8 KV heads, $d_h$ 128, bf16): 128 KB/token, 4 GB per 32k context. MQA/GQA, MLA (latent compression), KV quantisation, sliding windows reduce it. Without a cache, generation is quadratic (6× slower for 200 tokens even on a tiny CPU model).

## 4.3 Batching
Decode throughput rises near-linearly with batch until compute-bound; per-user latency rises slowly. **Continuous (in-flight) batching** schedules per step (Orca 2022; vLLM) — removes head-of-line blocking. Report **goodput** (throughput at an SLO).

## 4.4 Memory management
**PagedAttention** (vLLM 2023): fixed-size blocks + block tables; near-zero fragmentation (27% → 99% utilisation in the simulation); enables **prefix caching** and copy-on-write sharing for parallel sampling.

## 4.5 Quantisation
Weight-only int8 ≈ lossless; int4 needs groups (e.g. 64–128) and smart rounding (GPTQ, AWQ); activation/KV quantisation (int8/fp8) needs outlier handling (SmoothQuant). Speed-ups come from fewer bytes moved; need matching kernels. Evaluate on tasks, not only perplexity.

## 4.6 Speculative decoding
Draft $k$ tokens, verify in one target pass, accept the longest matching prefix + one target token; rejection-sampling rule makes it exact under sampling. Speed-up ≈ tokens per target pass, minus draft cost; poor acceptance ⇒ slower (k=6 slower than plain in notebook 33). Variants: Medusa heads, EAGLE, n-gram/prompt lookup, self-speculation.

## 4.7 Scheduling at scale
Chunked prefill bounds decode stalls from long prompts; **prefill/decode disaggregation** (DistServe, Splitwise) on separate pools with KV transfer; routing with prefix-cache affinity; autoscaling; parallelism for inference (tensor parallel for latency, data parallel replicas for throughput).

## 4.8 Cost
$\$/\text{M tokens}=\frac{\$/\text{hour}}{3600\cdot\text{tokens/s}\cdot\text{utilisation}}\times10^6$. Batching and utilisation swing cost by 10–50×; batch APIs are cheaper because they can be scheduled at high utilisation.

---

# PART 5 — SELF-SUPERVISED AND MULTIMODAL LEARNING

## 5.1 Evaluating representations
Linear probe with **few labels**, k-NN accuracy, fine-tuning. Random features are a surprisingly strong baseline.

## 5.2 Contrastive learning
SimCLR: two augmentations, projection head, **InfoNCE** with temperature $\tau$; large batches (many negatives). MoCo: momentum encoder + queue. Augmentations define invariances (and can destroy labels). Notebook 34: 1-label/class probe 0.59 (pixels) → 0.74 (SimCLR).

## 5.3 Collapse and non-contrastive methods
Positives-only objective ⇒ constant embedding (zero variance). Prevent via negatives (SimCLR/MoCo), asymmetric predictor + **stop-gradient** (BYOL, SimSiam), variance/covariance regularisation (VICReg, Barlow Twins), centring + sharpening (DINO; DINOv2 strong general-purpose features). Monitor per-dimension std.

## 5.4 Masked modelling
BERT (tokens), MAE (75% patches, asymmetric encoder/decoder), BEiT, data2vec. MAE features: excellent after fine-tuning, weaker for linear probing (keeps low-level detail).

## 5.5 CLIP
Symmetric InfoNCE over an $N\times N$ image–text similarity matrix with learned temperature; zero-shot classification with prompt templates and **prompt ensembling**; retrieval recall@k. Weaknesses: counting, spatial relations, negation, rare attributes; text supervision makes probes not comparable with label-free SSL. SigLIP replaces softmax with a pairwise sigmoid loss.

## 5.6 Vision–language models
LLaVA recipe: frozen vision encoder (often CLIP/SigLIP) → projector (MLP) → visual tokens prepended to the LLM; stage 1 align projector on captions, stage 2 instruction-tune. Alternatives: cross-attention (Flamingo), Q-Former (BLIP-2), native multimodal pretraining. **Hallucination**: describe absent objects; tested with POPE-style presence probes and unanswerable questions; mitigated with negative/unanswerable training data.

## 5.7 Audio
Spectrogram encoders; contrastive audio–text (CLAP); speech encoders (Whisper-style) as the "vision encoder" of speech LLMs; codec tokens for audio generation.

---

# PART 6 — DISTRIBUTED TRAINING

## 6.1 Arithmetic
~16 bytes/param for mixed-precision Adam (2 weights + 2 grads + 4 master + 4+4 moments) + activations. $C\approx6ND$; time $=C/(\text{GPUs}\cdot\text{peak}\cdot\text{MFU})$. Chinchilla rule of thumb: ~20 tokens/param compute-optimal; production models train far longer (cheaper inference).

## 6.2 Data parallelism
Average gradients ⇒ identical to the full-batch gradient (equal-size shards, mean loss). **Ring all-reduce**: reduce-scatter + all-gather, each device sends $2\frac{K-1}{K}$ × gradient size — constant in $K$. DDP buckets gradients and overlaps all-reduce with backward; broadcasts rank-0 weights at start. Gradient accumulation = DP over time (divide the loss by #micro-batches). SyncBatchNorm for BN.

## 6.3 Large batches
Linear scaling rule (LR ∝ batch) + warm-up; **critical batch size**: beyond it steps stop falling and compute rises (notebook 35: perfect scaling only at small batches). LARS/LAMB for very large batches.

## 6.4 Mixed precision
fp16: 5 exponent bits, max 65,504, underflow below ~6e−8 ⇒ **loss scaling** (dynamic, skip overflow steps). bf16: fp32 range, 7 mantissa bits ⇒ no scaling but low precision ⇒ keep **fp32 master weights** (1 + 1e−3 rounds to 1 in bf16; 10,000 updates of 1e−4 lost entirely). fp8 training with per-tensor scaling on recent hardware.

## 6.5 Sharding
ZeRO-1 (optimizer states), -2 (+grads, reduce-scatter), -3/FSDP (+params, all-gather per layer just-in-time); ~1.5× DP communication at stage 3. 70B on 512 GPUs: 1,120 GB → ~2 GB/GPU of state. Offload (CPU/NVMe) trades speed for memory.

## 6.6 Model parallelism
- **Tensor (Megatron)**: column-split $A$, row-split $B$ in the MLP ⇒ one all-reduce; attention by heads; within a node (fast links).
- **Pipeline**: stages of layers; GPipe bubble $(p-1)/(m+p-1)$; 1F1B caps activation memory; interleaved schedules shrink the bubble.
- **Sequence/context parallelism** (ring attention) for long sequences; **expert parallelism** for MoE (all-to-all).
- 3D/4D parallelism combine all; topology-aware placement.

## 6.7 Memory and reliability
Activation checkpointing (recompute; ~20–40% extra on large GPU layers; saved activations 4× smaller in notebook 35); frequent checkpoints incl. optimizer + RNG + data position; automatic restart; deterministic data loaders.

---

# PART 7 — RAPID-FIRE QUESTIONS

**Why do flows need special architectures?** The Jacobian determinant must be cheap; coupling layers make it triangular.

**Why can't a flow model two separate clusters cleanly?** A continuous invertible map can't tear space; it leaves a bridge of probability mass.

**What does flow matching regress onto?** The velocity $x_1-x_0$ of a straight path between a noise and a data sample; the network learns its conditional average.

**Why do few-step samplers fail and what fixes it?** Learned paths curve; use better ODE solvers, reflow/rectification, distillation or consistency models.

**How is diffusion related to flow matching?** Diffusion is a Gaussian-path special case; noise/velocity/score parameterisations are interchangeable.

**What does CFG trade off?** Prompt fidelity and precision for diversity/recall.

**Why does latent diffusion need a good autoencoder?** The decoder caps achievable quality.

**What is adaLN-Zero?** Condition-dependent LayerNorm scale/shift and residual gates initialised to zero so each block starts as identity.

**FID limitations?** Gaussian assumption on features, sample-size bias, feature-network dependence, insensitive to some failures (text, hands, counting).

**Why mask the prompt in SFT?** Train only on the behaviour you want to generate.

**Why does a reward model get hacked?** It's an imperfect proxy; optimisation finds its errors (e.g. style cues). Use KL, better RMs, gold-metric monitoring, verifiable rewards.

**DPO in one sentence?** Preference learning as a classification loss on log-ratios to a reference policy, derived from the KL-regularised RL optimum.

**What does β do in DPO?** Controls how far the policy may move from the reference.

**Why GRPO over PPO for LLMs?** No value network (memory), group baseline works well for outcome rewards.

**When does a GRPO group give no gradient?** All completions get the same reward.

**pass@k vs pass^k?** At least one of k succeeds vs all k succeed; capability with a verifier vs reliability for users.

**Why can a distilled student beat its teacher?** Training on verified outputs gives a large, clean dataset.

**What is MCP?** An open JSON-RPC protocol for discovering (`server/discover`, `tools/list`) and calling (`tools/call`) tools, resources and prompts on servers; since 2026-07-28 it is stateless, with the version in every request's `_meta`.

**Best defence against prompt injection?** Treat tool output as data; enforce permissions/limits in code; minimise capabilities.

**Why evaluate agents on end state?** Their transcripts and final messages overclaim success.

**Prefill vs decode bottleneck?** Compute vs memory bandwidth.

**KV cache size for 32 layers, 8 KV heads, head dim 128, bf16?** 128 KB per token.

**Why continuous batching?** Slots freed per step are refilled immediately — no waiting for the longest request.

**What problem does PagedAttention solve?** KV-cache fragmentation from max-length reservations; also enables prefix sharing.

**Why does weight quantisation speed up decode?** Decode is memory-bound; fewer bytes to read.

**Is speculative decoding lossy?** No — greedy gives identical outputs; with the rejection rule, the sampling distribution is unchanged.

**What is InfoNCE?** Softmax cross-entropy over "which candidate is my positive"; negatives prevent collapse.

**How do BYOL/SimSiam avoid collapse without negatives?** Predictor asymmetry + stop-gradient (and EMA target for BYOL).

**Why are MAE linear probes weaker?** Reconstruction keeps low-level detail; features shine after fine-tuning.

**How does zero-shot CLIP classify?** Nearest class-prompt text embedding to the image embedding.

**LLaVA architecture?** Vision encoder → MLP projector → visual tokens into an LLM.

**Why do VLMs hallucinate?** Trained to describe; "nothing there" is rare in data.

**Bytes per parameter for Adam mixed precision?** ~16 (+ activations).

**Why is ring all-reduce scalable?** Per-device traffic $\approx2\times$ gradient size regardless of device count.

**Linear scaling rule?** Multiply LR by $k$ when batch grows by $k$, with warm-up; fails beyond the critical batch size.

**fp16 vs bf16?** fp16: precision, small range (needs loss scaling); bf16: range, low precision (needs fp32 master weights).

**ZeRO stages?** Shard optimizer states → + gradients → + parameters.

**Tensor vs pipeline parallelism?** Split each layer's matrices (frequent all-reduces, intra-node) vs split layers into stages (bubble, inter-node).

**Activation checkpointing trade-off?** Less memory for recomputation time.

---

# PART 8 — DATED REVIEW LOG (FAST-MOVING TOPICS)

The stable lessons above change slowly; the state of the art changes monthly. This log records **what was checked, against which primary source, and what changed**, so you can judge how fresh each statement is. Re-check before relying on anything here.

**How to read an entry.** *Checked* lists exactly what was verified at that review (a document read, a version number looked up). *Changed* lists edits made to these notes or the notebooks as a result. Library versions are the latest releases on PyPI on the review date, looked up with `pip index versions`; they were **not** installed or tested here unless the entry says so. The versions the notebooks were actually tested with are in `requirements-lock.txt`.

## Review of 2026-11-21

| Topic | Primary sources | Checked | Changed |
|---|---|---|---|
| **MCP (tool protocol)** | [Specification 2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog) · [Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) · [`server/discover`](https://modelcontextprotocol.io/specification/2026-07-28/server/discover) · [release announcement](https://blog.modelcontextprotocol.io/posts/2026-07-28/) | The current revision is **2026-07-28** (general availability, 28 July 2026). It removes the `initialize` handshake and protocol-level sessions; every request carries `io.modelcontextprotocol/protocolVersion`, `clientInfo` and `clientCapabilities` in `params._meta`; servers must implement `server/discover`; every result carries `resultType`; list results carry `ttlMs`/`cacheScope`; tool execution errors stay `isError: true` results, unknown tools are JSON-RPC errors (`-32602`); Roots, Sampling and Logging are deprecated. Python SDK `mcp` latest: 2.3.0. | Notebook 32's server and harness rewritten to the 2026-07-28 message shapes (it previously used the 2025-06-18 `initialize` handshake); §3.2 updated. |
| **Flow matching / rectified flow** | Lipman et al. 2022, [arXiv:2210.02747](https://arxiv.org/abs/2210.02747) · Liu et al. 2022, [arXiv:2209.03003](https://arxiv.org/abs/2209.03003) · Esser et al. 2024 (SD3), [arXiv:2403.03206](https://arxiv.org/abs/2403.03206) · Black Forest Labs, FLUX.1 Kontext, [arXiv:2506.15742](https://arxiv.org/abs/2506.15742) | Paper identities and the claim that SD3 is trained with rectified flow on an MM-DiT backbone; FLUX.1 Kontext describes flow matching in latent space. `diffusers` latest: 0.43.0. | Sources linked; no content change. |
| **Diffusion transformers** | Peebles & Xie 2023, [arXiv:2212.09748](https://arxiv.org/abs/2212.09748) | adaLN-Zero conditioning and patch-based design as described in §1.4. | Sources linked. |
| **Preference optimisation** | Rafailov et al. 2023, [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) · [TRL documentation](https://huggingface.co/docs/trl/index) | DPO loss as in §2.5; TRL provides SFT, reward-model, DPO and GRPO trainers. `trl` latest: 1.18.2; `transformers` 5.23.0; `peft` 0.22.0. | Sources and versions linked. |
| **RL with verifiable rewards** | Shao et al. 2024 (DeepSeekMath, GRPO), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) · DeepSeek-AI 2025 (R1), [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) · Yu et al. 2025 (DAPO), [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) · Liu et al. 2025 (Dr. GRPO), [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) · Yue et al. 2025, [arXiv:2504.13837](https://arxiv.org/abs/2504.13837) | GRPO's group-normalised advantage; DAPO and Dr. GRPO as modifications; Yue et al.'s finding that RLVR improves pass@1 but not pass@k at large k relative to the base model (the source for the "sharpening" statement in §2.6). | The §2.6 claim about pass@k now has a named source. |
| **LLM serving** | Kwon et al. 2023 (vLLM / PagedAttention), [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) · Zhong et al. 2024 (DistServe), [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) | PagedAttention and prefill/decode disaggregation as described in §4.4 and §4.7. `vllm` latest: 0.34.0; `sglang` 0.5.23. | Sources and versions linked. |
| **Distributed training libraries** | [PyTorch distributed docs](https://pytorch.org/docs/stable/distributed.html) | Versions only: `deepspeed` 0.20.0, `accelerate` 1.16.0. | Versions listed. |

**Not checked at this review** (statements in these notes that still rest on the author's knowledge rather than a re-read source): fp8 training practice (§6.4), current default batching features of specific serving engines, and which current production image models use which training objective beyond those linked above.

## Review of 2026-11-20

First version of this log: topics and sources named without links or version numbers. Superseded by the review above.

Changes to these notes are logged in `CHANGELOG.md`.
