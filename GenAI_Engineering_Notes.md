# GENERATIVE AI ENGINEERING — GENERATIVE MODELS, POST-TRAINING, AGENTS, SERVING, MULTIMODAL AND SCALE

Interview-track companion to notebooks 29–35 and 38–42. Dense on purpose: learn each topic in its notebook, then revise here. Equations use GitHub-rendered LaTeX. Numbers quoted from the notebooks come from tiny CPU-scale experiments; they illustrate mechanisms, not production magnitudes.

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
| 9 | Prompting, decoding and structured outputs | 38 |
| 10 | Context engineering, agent patterns and loop engineering | 39 |
| 11 | Advanced RAG, RAG evaluation, knowledge graphs and GraphRAG | 40, 42 |
| 12 | LLMOps: tuning choices, evaluation, judges, observability, guardrails | 41 |
| 13 | The 50 most-asked GenAI interview concepts: crisp answers and pointers | — |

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
- [PART 9 — PROMPTING, DECODING AND STRUCTURED OUTPUTS](#part-9--prompting-decoding-and-structured-outputs)
  - [9.1 Next-token prediction and the context window](#91-next-token-prediction-and-the-context-window)
  - [9.2 Sampling controls](#92-sampling-controls)
  - [9.3 Streaming](#93-streaming)
  - [9.4 Zero-shot, few-shot, in-context learning](#94-zero-shot-few-shot-in-context-learning)
  - [9.5 Chain-of-thought and reasoning models](#95-chain-of-thought-and-reasoning-models)
  - [9.6 System prompts, chat templates, instruction hierarchy](#96-system-prompts-chat-templates-instruction-hierarchy)
  - [9.7 Structured output](#97-structured-output)
  - [9.8 Function / tool calling](#98-function--tool-calling)
- [PART 10 — CONTEXT ENGINEERING, AGENT PATTERNS AND LOOP ENGINEERING](#part-10--context-engineering-agent-patterns-and-loop-engineering)
  - [10.1 Context engineering](#101-context-engineering)
  - [10.2 Prompt caching](#102-prompt-caching)
  - [10.3 Model routing and cascades](#103-model-routing-and-cascades)
  - [10.4 Workflows vs agents](#104-workflows-vs-agents)
  - [10.5 Agent patterns](#105-agent-patterns)
  - [10.6 Loop engineering (agent harnesses)](#106-loop-engineering-agent-harnesses)
- [PART 11 — ADVANCED RAG, RAG EVALUATION, KNOWLEDGE GRAPHS AND GRAPHRAG](#part-11--advanced-rag-rag-evaluation-knowledge-graphs-and-graphrag)
  - [11.1 Chunking](#111-chunking)
  - [11.2 Embeddings, cosine similarity and vector databases](#112-embeddings-cosine-similarity-and-vector-databases)
  - [11.3 ANN search](#113-ann-search)
  - [11.4 Hybrid search, reranking and query rewriting](#114-hybrid-search-reranking-and-query-rewriting)
  - [11.5 Grounding, citations and agentic RAG](#115-grounding-citations-and-agentic-rag)
  - [11.6 Evaluating RAG](#116-evaluating-rag)
  - [11.7 Knowledge graphs and ontologies](#117-knowledge-graphs-and-ontologies)
  - [11.8 GraphRAG](#118-graphrag)
- [PART 12 — LLMOPS: TUNING CHOICES, EVALUATION, JUDGES, OBSERVABILITY AND GUARDRAILS](#part-12--llmops-tuning-choices-evaluation-judges-observability-and-guardrails)
  - [12.1 Prompting vs RAG vs fine-tuning](#121-prompting-vs-rag-vs-fine-tuning)
  - [12.2 Hallucination](#122-hallucination)
  - [12.3 LoRA and QLoRA](#123-lora-and-qlora)
  - [12.4 Eval sets and LLM-as-judge](#124-eval-sets-and-llm-as-judge)
  - [12.5 Observability and tracing](#125-observability-and-tracing)
  - [12.6 Guardrails, prompt injection and the OWASP Top 10 for LLM applications (2025)](#126-guardrails-prompt-injection-and-the-owasp-top-10-for-llm-applications-2025)
  - [12.7 Quantisation, TTFT and throughput](#127-quantisation-ttft-and-throughput)
- [PART 13 — THE 50 MOST-ASKED GENAI INTERVIEW CONCEPTS: CRISP ANSWERS AND WHERE THEY ARE TAUGHT](#part-13--the-50-most-asked-genai-interview-concepts-crisp-answers-and-where-they-are-taught)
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

## Review of 2026-11-27

Added for Parts 9–13 and notebooks 38–42. Library versions in this entry were **installed and run** (they are in `requirements-lock.txt`).

| Topic | Primary sources | Checked | Changed |
|---|---|---|---|
| **OWASP Top 10 for LLM applications** | [OWASP Top 10 for LLM Applications 2025](https://genai.owasp.org/resource/owasp-top-10-for-llm-applications-2025/) · [project page](https://owasp.org/www-project-top-10-for-Large-Language-Model-Applications/) | The 2025 list and its order: LLM01 Prompt Injection … LLM10 Unbounded Consumption (System Prompt Leakage and Vector and Embedding Weaknesses are new in 2025). | §12.6 and the table in notebook 41 §7. |
| **OpenTelemetry GenAI semantic conventions** | [open-telemetry/semantic-conventions-genai](https://github.com/open-telemetry/semantic-conventions-genai) (repository read at its 2026-11-25 commit) | Attribute and span names used in notebook 41: `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`/`output_tokens`, `gen_ai.response.finish_reasons`, `gen_ai.tool.name`, `gen_ai.tool.call.id`, span names `chat {model}`, `execute_tool {tool}`, `invoke_agent {agent}`, `retrieval`. Status of all of these: **Development** (names may change). `opentelemetry-sdk` 1.45.2. | §12.5; notebook 41 §6 uses these names with the real SDK. |
| **Long-context position effects** | Liu et al. 2023, "Lost in the Middle", [arXiv:2307.03172](https://arxiv.org/abs/2307.03172) (TACL 2024) | Paper identity and the U-shaped accuracy-vs-position finding that notebook 39 simulates (the notebook's reader is simulated, not a real LLM). | §10.1. |
| **In-context learning** | Garg et al. 2022, [arXiv:2208.01066](https://arxiv.org/abs/2208.01066) | Paper identity: transformers trained on prompts of linear functions learn in-context regression close to least squares; reproduced at small scale in notebook 38. | §9.4. |
| **Agents** | Yao et al. 2022, ReAct, [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) | Paper identity and the thought–action–observation loop. | §10.5. |
| **Retrieval** | Malkov & Yashunin, HNSW, [arXiv:1603.09320](https://arxiv.org/abs/1603.09320) · Cormack et al. 2009, [RRF (SIGIR)](https://doi.org/10.1145/1571941.1572114) · Gao et al. 2022, HyDE, [arXiv:2212.10496](https://arxiv.org/abs/2212.10496) | Paper identities; RRF's $1/(k+\text{rank})$ with $k=60$. `hnswlib` 0.8.0, `faiss-cpu` 1.16.0. | §11.3–11.4; notebook 40. |
| **RAG evaluation** | Es et al. 2023, RAGAS, [arXiv:2309.15217](https://arxiv.org/abs/2309.15217) | Paper identity and the metric family (faithfulness, answer relevance, context relevance); context precision/recall as defined in the RAGAS library. Notebook 40 implements simplified, deterministic versions, not the library's LLM-judged ones. | §11.6. |
| **LLM-as-judge** | Zheng et al. 2023, [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) | Paper identity; position, verbosity and self-enhancement biases. Notebook 41's judge is a simulation with these biases built in. | §12.4. |
| **QLoRA, LoRA forgetting** | Dettmers et al. 2023, [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) · Biderman et al. 2024, "LoRA Learns Less and Forgets Less", [arXiv:2405.09673](https://arxiv.org/abs/2405.09673) | NF4, double quantisation, paged optimisers; block size 64. The NF4 level table in notebook 41 is the one used by the `bitsandbytes` library (checked against normal quantiles in the notebook). Biderman et al.: paper identity and its title claim, cited in notebook 41 as a large-model observation that the tiny experiment there does *not* reproduce (both methods forget without replay). | §12.3. |
| **GraphRAG** | Edge et al. 2024, [arXiv:2404.16130](https://arxiv.org/abs/2404.16130) | Paper identity; graph built by LLM extraction, community summaries for global questions. Notebook 42 compares traversal with vector retrieval on a synthetic corpus (no LLM extraction). | §11.8. |
| **Semantic-web standards** | [SHACL (W3C Recommendation, 2017)](https://www.w3.org/TR/shacl/) · [SHACL 1.2 drafts, e.g. Profiling WD 2026-07-02](https://www.w3.org/TR/shacl12-profiling/) | SHACL 1.0 is the Recommendation in force; SHACL 1.2 is in Working Draft. Notebook 42 uses SHACL Core via `pyshacl` 0.40.2, RDF/SPARQL via `rdflib` 7.6.0, OWL 2 RL via `owlrl` 7.6.2. | §11.7; AI_Foundations §6.7. |

**Not checked at this review:** current prompt-caching prices and minimum cacheable lengths of specific providers (§10.2 states only the mechanism), the latest names for provider reasoning-effort controls (§9.5), and ISO GQL adoption by specific databases (§11.7).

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

---

# PART 9 — PROMPTING, DECODING AND STRUCTURED OUTPUTS

Notebook 38. Fundamentals of the model itself (tokenisation, embeddings, attention, KV cache) are in `NLP_LLM_Interview_Notes.md` Parts 2–3 and 8; this part is about *using* the model.

## 9.1 Next-token prediction and the context window
A decoder-only LLM computes $p(x_t \mid x_{<t})$ and generates by repeatedly sampling a token and appending it. **Causal masking** means position $t$ never sees later tokens (notebook 38 verifies: editing the last token changes nothing at position 0 in a decoder; it does in an encoder). Encoder-only models (BERT) see both directions and suit classification/embedding; encoder–decoder (T5) suit input→output mappings; decoder-only dominates generation because one objective scales to everything. The **context window** is the maximum tokens per call (prompt + output); anything outside it is invisible, so chat apps truncate or summarise.

## 9.2 Sampling controls
- **Temperature** $T$: logits $/T$. $T\to0$ = greedy; $T>1$ flattens (more diverse, more errors).
- **Top-k**: keep the $k$ most likely tokens. Fixed size regardless of confidence.
- **Top-p (nucleus)**: keep the smallest set with cumulative probability $\ge p$ — adapts to the distribution's shape (few tokens when confident, many when not).
- **Min-p**: keep tokens with $p \ge p_{\min}\cdot p_{\max}$; scales with the top token's confidence.
Typical: $T\approx0$–0.3 for extraction/code, 0.7–1 for creative text; tune one of top-p/temperature, not both blindly.

## 9.3 Streaming
Tokens are sent as generated (server-sent events or websockets). **TTFT** (time to first token) is what users perceive; total latency is unchanged. Streaming complicates validation (you can't validate JSON until it ends), moderation (you may have shown text you'd block) and tool calls (arguments arrive in fragments).

## 9.4 Zero-shot, few-shot, in-context learning
Few-shot examples specify the task *by demonstration* with no weight update. Garg et al. 2022 showed a transformer trained on random linear-regression prompts learns an in-context procedure close to least squares; notebook 38 reproduces it: error falls with each added example and rises several-fold when inputs leave the training range. Lessons: examples should look like real inputs; vary them (models copy label order and length); more examples cost tokens on every call (cache them, or fine-tune).

## 9.5 Chain-of-thought and reasoning models
A transformer does bounded computation per token; writing intermediate steps lets later tokens read them, turning a multi-step problem into a sequence of one-step ones. Notebook 38: same model and training budget, adding three 2-digit numbers — direct answer 85.8%, written-out steps 100%, at about 6× the output tokens; cutting the reasoning budget below what the problem needs collapses accuracy. **Reasoning models** are trained (RL with verifiable rewards, Part 2.6) to spend thinking tokens adaptively; APIs expose effort/budget controls. Use high effort for maths, code and planning; low for lookups and formatting. CoT text is not guaranteed to be a faithful account of the computation.

## 9.6 System prompts, chat templates, instruction hierarchy
Messages are rendered into one token sequence by the model's **chat template** (role markers and special tokens); the wrong template silently degrades quality. The **system prompt** carries persistent instructions: role, task, constraints, output format, what to do when unsure, examples. Models are trained to rank system > user > tool/document content; content from tools and retrieval is **data, not instructions** — the boundary prompt injection attacks.

## 9.7 Structured output
Three levels: (1) instruct + validate (JSON Schema) + retry; (2) provider "structured outputs"/JSON mode; (3) **constrained decoding**, which implements (2): at each step mask every token that can't extend a valid prefix of the grammar. Guarantees syntax and schema, **not semantics** — values can still be wrong. Pitfalls: masking can force a confident wrong value when the model "wanted" to go off-schema (give it an `unknown` option or a free-text field first); masks must operate on real multi-character tokens (Outlines, XGrammar, llguidance compile grammars to token-level automata).

## 9.8 Function / tool calling
You declare tools (name, description, JSON Schema for arguments); the model emits a call; **your code** validates arguments, executes, and returns the result (or an error message the model can act on) as a message; repeat until a text answer. Parallel calls are matched by ID. Good tool design: few, well-named tools with precise descriptions and examples; errors that say how to fix the call; idempotent or confirmed side effects. MCP (Part 3.2) standardises how tools are discovered and called across applications.

---

# PART 10 — CONTEXT ENGINEERING, AGENT PATTERNS AND LOOP ENGINEERING

Notebook 39 (and 32 for the agent harness and evaluation).

## 10.1 Context engineering
"Prompt engineering" is wording one instruction; **context engineering** is deciding *everything* the model sees on each call: system prompt, tools, retrieved documents, memory, conversation history, tool results, scratch state — within a token budget. Principles:
- **Budget and prioritise**: required items (instructions, the question) first; compress or drop low-value items (old turns → summaries; long tool outputs → excerpts with a handle to fetch more).
- **Position matters**: models use the start and end of long contexts better than the middle (Liu et al. 2023, "Lost in the middle") — put the key evidence first or last.
- **More is not better**: irrelevant or contradictory content degrades answers ("context rot"); retrieval precision matters as much as recall.
- **Isolate**: give sub-tasks to sub-agents with fresh, focused contexts and return only their conclusions.

## 10.2 Prompt caching
Providers cache the KV state of a **prompt prefix**; a later request with the identical prefix skips that prefill. Effects: lower TTFT and much cheaper input tokens for the cached part (cache reads are priced well below normal input; writes may cost a premium — check your provider's current prices). Layout rule: **stable content first** (system prompt, tool definitions, few-shot examples, long documents), variable content last; anything that changes early (a timestamp in the system prompt, reordered tool lists) invalidates everything after it. Notebook 39 measures real KV reuse on a small model and simulates cache hit rates for good and bad layouts.

## 10.3 Model routing and cascades
Send easy requests to a small, cheap model and hard ones to a large model. **Router**: a classifier predicts difficulty/success up front. **Cascade**: try the small model, escalate when a confidence/verifier check fails (pays for both on escalations). Evaluate on quality vs cost curves against "always large" and an oracle; the router's threshold sets the trade-off.

## 10.4 Workflows vs agents
**Workflows** follow predefined code paths (prompt chaining, routing, parallelisation, orchestrator–workers, evaluator–optimiser); **agents** let the model choose the next step in a loop with tools. Prefer workflows when the steps are known — cheaper, predictable, testable; use agents when the path can't be specified in advance. Start simple and add autonomy only where it measurably helps.

## 10.5 Agent patterns
- **ReAct** (Yao et al. 2022): interleave Thought → Action (tool call) → Observation; reasoning grounded by tool feedback.
- **Plan-then-execute**: write a plan, execute steps, re-plan on failure; fewer model calls, but brittle if the plan is wrong.
- **Reflection / evaluator–optimiser**: critique and revise; works when a verifier gives real signal (tests, a schema, a checker), much less when the model grades itself.
- **Memory**: *short-term* (the context window), *long-term* (facts/preferences in a store, retrieved by relevance), *episodic* (records of past attempts and outcomes, reused for similar tasks). Memory needs write policies (what is worth saving), retrieval, expiry and privacy controls.
- **Multi-agent**: specialised agents (planner, researcher, coder, reviewer) with hand-offs. Gains come from context isolation and parallelism; costs are more tokens and information lost at each hand-off — pass structured artefacts, not summaries of summaries.
- **Human-in-the-loop**: approval gates for irreversible or high-risk actions; set the risk threshold so humans review few enough actions that they don't rubber-stamp (approval fatigue).

## 10.6 Loop engineering (agent harnesses)
For long-running agents (coding agents especially) the harness around the model decides success more than the prompt:
- **Verification in the loop**: tests, linters, type checkers, schema validators — external signal beats self-assessment. A separate checker with a fresh context catches more than the same context grading itself.
- **Hooks**: deterministic code that runs on events (after each edit run the tests; before a commit run the linter; block dangerous commands).
- **Progress files / task lists**: durable state outside the context window (what's done, what failed, what's next) so the agent survives context resets and doesn't retry failed approaches.
- **Context resets and compaction**: summarise or restart with the progress file when the context fills.
- **Skills**: packaged instructions and scripts loaded only when relevant (progressive disclosure).
- **Sub-agents**: isolated contexts for research or review, returning short results.
- **Isolation**: separate working copies (git worktrees, containers) so parallel agents don't overwrite each other; least-privilege permissions.
- **Budgets and stop conditions**: max steps, tokens, wall-clock and cost; stop on repeated identical failures.
Measure the harness like any system: task success on a fixed suite, cost, steps, and the gap between *reported* and *verified* success.

---

# PART 11 — ADVANCED RAG, RAG EVALUATION, KNOWLEDGE GRAPHS AND GRAPHRAG

Notebooks 40 and 42; the RAG basics are in `NLP_LLM_Interview_Notes.md` Part 9.

## 11.1 Chunking
Fixed-size (simple, cuts mid-sentence), with overlap (fewer cut facts, more index), sentence/paragraph-based, **structure-aware** (split on headings, keep the heading path as context), semantic (split where embedding similarity drops). Add metadata (source, section, date, permissions) for filtering and citation. Chunk size trades precision (small) against context completeness (large); evaluate retrieval with your real questions.

## 11.2 Embeddings, cosine similarity and vector databases
Cosine similarity $\frac{u\cdot v}{\lVert u\rVert\lVert v\rVert}$ compares direction; with unit-normalised vectors it equals the dot product and ranks like Euclidean distance. A **vector database** stores embeddings + metadata and answers approximate nearest-neighbour queries with filtering, updates and access control (FAISS is a library; Milvus, Qdrant, Weaviate, pgvector, etc. are databases).

## 11.3 ANN search
Exact search is $O(Nd)$ per query. **HNSW** (Malkov & Yashunin 2016): a multi-layer proximity graph; greedy search from a sparse top layer down to the dense bottom layer; parameters `M` (links per node), `efConstruction`, `efSearch` (the recall/latency knob). **IVF**: cluster vectors (k-means), search only the `nprobe` nearest clusters. **PQ**: compress vectors into codes for memory. Always report **recall@k vs exact search** alongside latency.

## 11.4 Hybrid search, reranking and query rewriting
- **Hybrid**: BM25 (exact terms, identifiers, rare words) + dense (paraphrases); fuse rankings with **reciprocal rank fusion** $\sum_r 1/(k + \text{rank}_r)$, $k\approx60$ (Cormack et al. 2009) — no score calibration needed. Fusion is a robust default, not a guaranteed win: a ranker that is confidently wrong on one query type drags the fused top-1 down (notebook 40: BM25 ranks short glossary pages repeating "mean" above the chunk with the error code). Evaluate each retriever per query type; weight or route.
- **Reranking**: retrieve ~50–100 candidates cheaply, then score each (query, passage) pair with a **cross-encoder** that reads both together; better precision, cost grows with candidates.
- **Query rewriting**: expansion with synonyms, **multi-query** (several paraphrases, merge results), **HyDE** (embed a hypothetical answer instead of the question, Gao et al. 2022), decomposition of multi-part questions.

## 11.5 Grounding, citations and agentic RAG
Ask for answers **only from the provided sources, with citations**, and an explicit "not in the sources" option; then **verify** each cited claim against its passage (string/entailment check) and drop or flag unsupported ones. **Agentic RAG**: the model decides whether to retrieve, what to search for next (using entities found in earlier results), and when it has enough — needed for multi-hop questions where the second search depends on the first answer.

## 11.6 Evaluating RAG
Evaluate retrieval and generation separately (RAGAS-style definitions, Es et al. 2023):
- **Context precision**: are the retrieved chunks relevant (and ranked high)?
- **Context recall**: does the retrieved context contain everything needed for the reference answer?
- **Faithfulness**: is every claim in the answer supported by the retrieved context? (hallucination check)
- **Answer relevancy**: does the answer address the question?
Low recall → fix chunking/retrieval/query rewriting; good recall but low faithfulness → fix the generator prompt/model; low precision → add reranking or filtering. Metrics computed by LLM judges inherit judge biases (Part 12.4) — calibrate on a labelled sample.

## 11.6a RAG in production: freshness, golden sets and regression gates
- **Incremental indexing**: chunk IDs = hash(document ID + chunk text); on change re-chunk the document, embed only new hashes, delete vanished ones (and all chunks of deleted documents); feed changes by webhooks/CDC/queues (Kafka). Notebook 40: 3 price changes + 3 new error codes + 1 deleted page → 6 chunks embedded, 4 deleted, result identical to a full rebuild (78 chunks). Before re-indexing, all three price questions were answered with the **old** prices, cited — stale indexes fail silently; monitor freshness, keep `updated_at`/version/ACL metadata per chunk.
- **Frozen embedders don't know new vocabulary**: new error codes were invisible to dense retrieval and RRF hybrid buried BM25's rank-1 hit at rank 12 → **route** identifier-like queries to exact match / keyword filters. A new embedding model means a new index (vectors from different models aren't comparable): build, evaluate, switch atomically (blue/green).
- **Golden set**: real queries from logs (privacy-reviewed) → normalise and **deduplicate** (a random 60 log lines covered only 29 intents and 4 identifier questions; dedup + stratification gave 44 distinct intents covering every type) → **stratify** by type/segment → expert labels (LLM-drafted, human-confirmed) → grow from every production failure; **version it with the content** (relabel questions whose source changed, add questions for new content).
- **Regression gate**: same questions, paired comparison, bootstrap CI of the difference, **per-slice** checks. Notebook 40 (32 questions): a +12-point recall@3 change had a CI spanning zero; dense-only looked like a significant win on the v1 golden set but scored 0 on questions about content added later — only a versioned set catches that. Exact-match routing + hybrid was best on every slice of the updated set (recall@3 0.824). Small gate in CI, larger evaluation before release, the same metrics online.

## 11.7 Knowledge graphs and ontologies
- A **knowledge graph** stores facts as (subject, predicate, object) triples. **RDF** is the W3C model (IRIs as global names, typed literals); **SPARQL** queries it with triple patterns, filters, aggregates and property paths (`p+` for transitive closure). **Labelled property graphs** (Neo4j; Cypher; ISO **GQL**) put key–value properties on nodes and edges.
- An **ontology** defines classes, properties and axioms. **RDFS**: `subClassOf`, `subPropertyOf`, `domain`, `range`. **OWL**: transitive/symmetric/inverse properties, disjointness, equivalence, cardinality; grounded in **description logics** (decidable fragments of first-order logic). Profiles (OWL 2 EL/QL/RL) trade expressiveness for tractable reasoning; OWL 2 RL is implementable as forward-chaining rules.
- **Reasoning** derives implied triples (materialisation) and detects inconsistencies (an individual in two disjoint classes). OWL is **open-world**: absent facts are unknown, and `domain`/`range` *infer* types rather than reject data.
- **SHACL** validates data against shapes (required properties, cardinalities, datatypes, classes) — closed-world quality checks, run in ingestion pipelines.
- **KG embeddings** (TransE: $\mathbf h + \mathbf r \approx \mathbf t$; DistMult, ComplEx, RotatE) predict missing links, evaluated by filtered MRR and Hits@k; predictions are candidates for review, not facts.
- **Entity resolution**: normalise → block → score pairs → cluster; false merges are worse than missed ones.

## 11.8 GraphRAG
Build a graph from documents (LLM entity/relation extraction with a fixed schema, entity resolution, validation), then answer by **traversal** or generated graph queries, passing the resulting facts to the LLM; Microsoft's GraphRAG (Edge et al. 2024) adds community summaries for global questions. Wins on **multi-hop** and **aggregate** questions (notebook 42: top-k vector retrieval fails every multi-hop question and most aggregates; traversal answers all exactly with a tiny context). Costs: building and maintaining the graph, extraction errors that propagate. Hybrid designs use vector search to find entry entities and the graph to expand.

---

# PART 12 — LLMOPS: TUNING CHOICES, EVALUATION, JUDGES, OBSERVABILITY AND GUARDRAILS

Notebook 41 (with 17 for LoRA/quantisation, 31 for post-training, 33 for serving).

## 12.1 Prompting vs RAG vs fine-tuning
**Prompt first** (cheap, instant iteration). **RAG for knowledge**: facts that change, are too many to memorise, are private, or must be cited. **Fine-tune for behaviour**: format, tone, a narrow skill, a smaller/faster model matching a big one, or shorter prompts at high volume. Notebook 41: a model fine-tuned on facts answers those but cannot answer about new entities, repeats stale facts after an update, and **hallucinates** fluent wrong answers for unknowns; the retrieval-reading model handles all three because updates are edits to the document store. Combine: fine-tune for behaviour, retrieve for knowledge.

## 12.2 Hallucination
Fluent, confident output not supported by facts — a consequence of training to produce likely continuations without a built-in "I don't know". Types: factual errors, unfaithfulness to provided context, fabricated citations. Mitigations: grounding with citations and verification, abstention training/prompting, lower temperature for factual tasks, self-consistency checks, measuring abstention and faithfulness, not just accuracy.

## 12.3 LoRA and QLoRA
LoRA: $W = W_0 + \frac{\alpha}{r}BA$, $B$ initialised to zero, only $A,B$ trained (≈0.1–3% of parameters), merge after training for zero inference overhead; one base, many adapters. QLoRA (Dettmers et al. 2023): frozen base in **NF4** (16 levels at normal-distribution quantiles, block size 64 with absmax scaling), **double quantisation** of the scales, **paged optimisers**; weights dequantised on the fly to bf16 for matmuls; gradients only into adapters. Memory for weights + optimiser: full fine-tuning ≈16 bytes/param; LoRA ≈2 bytes/param + adapters; QLoRA ≈0.5 bytes/param + adapters (activations extra). **Forgetting**: fine-tuning on new data alone can overwrite old behaviour with either method (notebook 41: both lose nearly all old facts); LoRA often forgets less on large models but also learns less (Biderman et al. 2024). Mix in **replay** data and evaluate the old behaviour too.

## 12.4 Eval sets and LLM-as-judge
- **Eval sets**: real, versioned inputs with references or rubrics, run on every prompt/model/retrieval change; include hard, adversarial and past-failure cases; slice results; keep must-pass cases. Use **paired** statistics (McNemar, paired bootstrap): with tens of items, a few-point change is noise.
- **LLM-as-judge** (Zheng et al. 2023): pairwise or rubric grading at scale. Biases: **position**, **verbosity**, **self-preference**. Mitigate by swapping order and requiring consistent verdicts, explicit rubrics that exclude length, a judge from a different model family, justification before verdict; **calibrate** against a few hundred human labels (agreement and Cohen's κ) and re-check when the judge changes.

## 12.5 Observability and tracing
Record each request as a trace of **spans**: model calls, retrieval, tool calls, agent steps, with tokens, latency, cost, errors and (where privacy allows) inputs/outputs. OpenTelemetry's **GenAI semantic conventions** (status: Development) standardise names: `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens` / `output_tokens`, `gen_ai.response.finish_reasons`; span names such as `chat {model}`, `execute_tool {tool}`, `invoke_agent {agent}`. Use traces to find latency hot spots, cost per request, failing tools; attach user feedback and turn failures into eval cases.

## 12.6 Guardrails, prompt injection and the OWASP Top 10 for LLM applications (2025)
- **Guardrails** are layered checks: input (injection/jailbreak detection, PII, topic, length), output (schema, PII/secret redaction, groundedness, safety), actions (permissions, human approval). Measure false-positive rate and latency as well as catch rate.
- **Prompt injection** (LLM01): *direct* (from the user) or *indirect* (hidden in documents, web pages, emails, tool results). Classifiers catch known patterns and miss new ones (notebook 41); robust defences are architectural — treat tool/document content as data, least privilege, deterministic gates, human approval for irreversible actions, validated output handling.
- **OWASP Top 10 for LLM Applications 2025**: LLM01 Prompt Injection · LLM02 Sensitive Information Disclosure · LLM03 Supply Chain · LLM04 Data and Model Poisoning · LLM05 Improper Output Handling · LLM06 Excessive Agency · LLM07 System Prompt Leakage · LLM08 Vector and Embedding Weaknesses · LLM09 Misinformation · LLM10 Unbounded Consumption.

## 12.7 Quantisation, TTFT and throughput
See Part 4. int8 weights are near-lossless; 4-bit needs grouping (and NF4/GPTQ/AWQ-style methods); decode is memory-bandwidth-bound, so fewer bytes per weight means faster tokens. **TTFT** = queueing + prefill (what users feel); **throughput** = tokens/s across all users (what you pay for); continuous batching raises throughput at some cost to per-user latency. Report p50/p95/p99 under realistic load.

---

# PART 13 — THE 50 MOST-ASKED GENAI INTERVIEW CONCEPTS: CRISP ANSWERS AND WHERE THEY ARE TAUGHT

One-line answers to revise from; follow the pointer for depth. NB = notebook; "NLP" = `NLP_LLM_Interview_Notes.md`.

**LLM fundamentals**
| # | Concept | Crisp answer | Where |
|---|---|---|---|
| 1 | Transformer | Stacked blocks of self-attention + MLP with residuals and layer norm; parallel over positions, so it trains efficiently at scale. | NB 16, NLP Part 3 |
| 2 | Self-attention | Each token's output is a weighted average of value vectors, weights = softmax$(QK^\top/\sqrt{d})$; multi-head runs several in parallel. | NB 16, NLP Part 3 |
| 3 | Tokenization | Text → subword IDs (BPE, WordPiece, Unigram); sets cost, context use and multilingual fairness. | NB 17, NLP Part 2 |
| 4 | Embeddings | Learned vectors per token (input) or per text (retrieval); similar meaning → nearby vectors. | NB 17, 40; NLP Part 5 |
| 5 | Context window | Max tokens per call (prompt + output); longer costs quadratic attention compute and KV memory; content outside is invisible. | NB 38 §1, §10.1 |
| 6 | Next-token prediction | Train to maximise $\log p(x_t\mid x_{<t})$; generate by repeated sampling. | NB 17, 38; §9.1 |
| 7 | Temperature & top-p | Temperature rescales logits; top-p keeps the smallest set with cumulative mass $p$. | NB 38 §2, §9.2 |
| 8 | KV cache | Store past keys/values so each new token costs one step, not a full recompute; memory grows with length × layers × heads. | NB 33, 39; Part 4.2 |
| 9 | Hallucination | Fluent unsupported output; mitigate with grounding, citations, verification, abstention. | NB 41 §1, §12.2 |
| 10 | Encoder vs decoder | Encoders see both directions (understanding, embeddings); decoders are causal (generation). | NB 38 §1, §9.1 |

**Prompts and outputs**
| # | Concept | Crisp answer | Where |
|---|---|---|---|
| 11 | Zero-shot vs few-shot | Instructions only vs instructions + examples; examples specify the task by demonstration (in-context learning). | NB 38 §4, §9.4 |
| 12 | Chain-of-thought | Write intermediate steps; each step becomes easy and readable by later tokens; costs more tokens. | NB 38 §5, §9.5 |
| 13 | System prompt | Persistent top-priority instructions rendered by the chat template; role, rules, format. | NB 38 §6, §9.6 |
| 14 | Structured output | Schema-valid output via validation + retry, provider structured outputs, or constrained decoding; semantics still need checks. | NB 38 §7, §9.7 |
| 15 | Function / tool calling | Model emits a call against a schema; your code validates, executes and returns the result. | NB 32, 38 §8; §9.8 |
| 16 | Context engineering | Deciding everything the model sees per call, within a budget, ordered and compressed. | NB 39 §1, §10.1 |
| 17 | Prompt caching | Reuse the KV state of an identical prompt prefix; stable content first. | NB 39 §2, §10.2 |
| 18 | Streaming | Send tokens as generated; improves TTFT, complicates validation and moderation. | NB 38 §3, §9.3 |
| 19 | Model routing | Send each request to the cheapest model likely to succeed (router or cascade). | NB 39 §3, §10.3 |
| 20 | Reasoning models | Trained to spend adaptive thinking tokens; effort/budget is a cost–quality knob. | NB 31, 38 §5; §2.6–2.7, §9.5 |

**RAG and retrieval**
| # | Concept | Crisp answer | Where |
|---|---|---|---|
| 21 | RAG | Retrieve relevant passages and generate from them; adds fresh, private, citable knowledge. | NB 17, 40; NLP Part 9 |
| 22 | Chunking strategy | Split documents for retrieval (fixed, overlap, sentence, structure-aware, semantic) with metadata. | NB 40, §11.1 |
| 23 | Vector database | Stores embeddings + metadata; ANN search with filters, updates and access control. | NB 40, §11.2 |
| 24 | Cosine similarity | Angle-based similarity; equals dot product on unit vectors. | NB 40, §11.2 |
| 25 | ANN search (HNSW) | Layered proximity graph with greedy search; `efSearch` trades recall for speed. | NB 40, §11.3 |
| 26 | Hybrid search | BM25 + dense, fused with reciprocal rank fusion. | NB 40, §11.4 |
| 27 | Reranking | Cross-encoder rescoring of top candidates for precision. | NB 40, §11.4 |
| 28 | Query rewriting | Expansion, multi-query, HyDE, decomposition. | NB 40, §11.4 |
| 29 | Grounding & citations | Answer only from sources, cite them, verify each cited claim. | NB 40, §11.5 |
| 30 | Agentic RAG | The model decides when and what to retrieve next; handles multi-hop questions. | NB 40, 42; §11.5, §11.8 |

**Agents and safety**
| # | Concept | Crisp answer | Where |
|---|---|---|---|
| 31 | AI agent | An LLM in a loop choosing tool calls toward a goal, with state and stop conditions. | NB 32, 39; Part 3 |
| 32 | ReAct | Interleave reasoning, actions and observations. | NB 39 §4, §10.5 |
| 33 | Agent memory | Short-term (context), long-term (retrieved store), episodic (past attempts). | NB 39, §10.5 |
| 34 | Task planning | Decompose into steps up front, execute, re-plan on failure; or plan with a solver. | NB 28, 39; §10.5 |
| 35 | Multi-agent systems | Specialised agents with hand-offs; context isolation vs hand-off loss and cost. | NB 39, §10.5 |
| 36 | MCP | Open protocol for exposing tools, resources and prompts to LLM apps (JSON-RPC; 2026-07-28 revision is stateless). | NB 32, §3.2 |
| 37 | Human-in-the-loop | Approval gates for risky actions, with thresholds that avoid approval fatigue. | NB 32, 39; §10.5 |
| 38 | Guardrails | Layered input/output/action checks, measured for catch rate, false positives and latency. | NB 41 §7, §12.6 |
| 39 | Prompt injection (OWASP LLM01) | Untrusted text hijacks instructions; contain with least privilege, gates and approval. | NB 32, 41; §12.6 |
| 40 | Workflows vs agents | Predefined code paths vs model-chosen steps; prefer workflows when steps are known. | NB 39, §10.4 |

**Tuning, evals and production**
| # | Concept | Crisp answer | Where |
|---|---|---|---|
| 41 | Fine-tuning vs RAG vs prompting | Prompt first; RAG for knowledge; fine-tune for behaviour. | NB 41 §1, §12.1 |
| 42 | LoRA | Train a low-rank update $BA$ on frozen weights; merge after. | NB 17, 41; §12.3 |
| 43 | QLoRA | LoRA on an NF4 4-bit base with double quantisation and paged optimisers. | NB 41 §2, §12.3 |
| 44 | RLHF & DPO | Reward model + RL with KL penalty vs direct preference loss on pairs. | NB 31, Part 2 |
| 45 | Eval sets | Versioned real cases run on every change; paired statistics; slices; must-pass cases. | NB 32, 41; §12.4 |
| 46 | LLM-as-judge | Scalable grading with position/verbosity/self biases; calibrate against humans (κ). | NB 41 §5, §12.4 |
| 47 | RAG metrics | Context precision/recall (retrieval), faithfulness/answer relevancy (generation). | NB 40, §11.6 |
| 48 | Observability & tracing | Spans for each step with tokens, latency, cost; OpenTelemetry GenAI conventions. | NB 41 §6, §12.5 |
| 49 | Quantization | Fewer bits per weight (int8, 4-bit, NF4); faster memory-bound decode, small quality loss. | NB 17, 33, 41; Part 4.5 |
| 50 | TTFT & throughput | Time to first token (prefill + queue) vs tokens/s across users (batching). | NB 33, §12.7 |
