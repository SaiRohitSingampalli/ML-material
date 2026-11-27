# AI FOUNDATIONS — DECISION THEORY, PROBABILISTIC INFERENCE, LEARNING THEORY AND CLASSICAL AI

Interview-track companion to notebooks 23–28. Dense on purpose: learn each topic in its notebook first, then use these notes to revise. Equations use GitHub-rendered LaTeX. Every claim lists its **conditions**; the most common interview mistakes are dropping them.

| Part | Topic | Notebook |
|---|---|---|
| 1 | Bayesian decision theory and pattern recognition | 23 |
| 2 | Probabilistic graphical models and inference | 24 |
| 3 | Statistical learning theory | 25 |
| 4 | Few labels, distribution shift, uncertainty | 26 |
| 5 | Search and games | 27 |
| 6 | Constraints, logic, planning and knowledge representation | 28, 42 |
| 7 | Rapid-fire questions | — |

<!-- toc -->
**Contents**

- [PART 0 — CHEAT SHEET](#part-0--cheat-sheet)
- [PART 1 — BAYESIAN DECISION THEORY AND PATTERN RECOGNITION](#part-1--bayesian-decision-theory-and-pattern-recognition)
  - [1.1 The setup](#11-the-setup)
  - [1.2 The Bayes classifier and Bayes error](#12-the-bayes-classifier-and-bayes-error)
  - [1.3 Minimum-risk decisions](#13-minimum-risk-decisions)
  - [1.4 The reject option](#14-the-reject-option)
  - [1.5 Generative classifiers: LDA, QDA, Naive Bayes](#15-generative-classifiers-lda-qda-naive-bayes)
  - [1.6 Generative vs discriminative](#16-generative-vs-discriminative)
  - [1.7 Prior (label) shift](#17-prior-label-shift)
  - [1.8 Non-parametric pattern recognition](#18-non-parametric-pattern-recognition)
- [PART 2 — PROBABILISTIC GRAPHICAL MODELS AND INFERENCE](#part-2--probabilistic-graphical-models-and-inference)
  - [2.1 Bayesian networks](#21-bayesian-networks)
  - [2.2 Conditional independence](#22-conditional-independence)
  - [2.3 Exact inference](#23-exact-inference)
  - [2.4 Approximate inference](#24-approximate-inference)
  - [2.5 Markov random fields](#25-markov-random-fields)
  - [2.6 HMMs as chain-structured models](#26-hmms-as-chain-structured-models)
  - [2.7 Learning and causality](#27-learning-and-causality)
- [PART 3 — STATISTICAL LEARNING THEORY](#part-3--statistical-learning-theory)
  - [3.1 Setting and the optimism of ERM](#31-setting-and-the-optimism-of-erm)
  - [3.2 Concentration](#32-concentration)
  - [3.3 Finite classes and PAC](#33-finite-classes-and-pac)
  - [3.4 VC dimension](#34-vc-dimension)
  - [3.5 Rademacher complexity](#35-rademacher-complexity)
  - [3.6 Where classical theory breaks](#36-where-classical-theory-breaks)
  - [3.7 No free lunch](#37-no-free-lunch)
- [PART 4 — FEW LABELS, DISTRIBUTION SHIFT AND UNCERTAINTY](#part-4--few-labels-distribution-shift-and-uncertainty)
  - [4.1 Active learning](#41-active-learning)
  - [4.2 Semi-supervised learning](#42-semi-supervised-learning)
  - [4.3 Distribution shift](#43-distribution-shift)
  - [4.4 Uncertainty](#44-uncertainty)
  - [4.5 Conformal prediction](#45-conformal-prediction)
  - [4.6 OOD detection](#46-ood-detection)
- [PART 5 — SEARCH AND GAMES](#part-5--search-and-games)
  - [5.1 Problem formulation](#51-problem-formulation)
  - [5.2 Uninformed search](#52-uninformed-search)
  - [5.3 Informed search](#53-informed-search)
  - [5.4 Local search](#54-local-search)
  - [5.5 Adversarial search](#55-adversarial-search)
  - [5.6 MCTS](#56-mcts)
- [PART 6 — CONSTRAINTS, LOGIC AND PLANNING](#part-6--constraints-logic-and-planning)
  - [6.1 CSPs](#61-csps)
  - [6.2 Propositional logic](#62-propositional-logic)
  - [6.3 SAT](#63-sat)
  - [6.4 Horn clauses](#64-horn-clauses)
  - [6.5 First-order logic](#65-first-order-logic)
  - [6.6 Planning](#66-planning)
  - [6.7 Knowledge representation: semantic networks, ontologies and description logics](#67-knowledge-representation-semantic-networks-ontologies-and-description-logics)
- [PART 7 — RAPID-FIRE QUESTIONS](#part-7--rapid-fire-questions)
<!-- /toc -->

---

# PART 0 — CHEAT SHEET

| Concept | One line | Condition / catch |
|---|---|---|
| Bayes classifier | pick $\arg\max_k P(\omega_k\mid x)$ | optimal for 0/1 loss *on the true distribution* |
| Bayes error | $\int (1-\max_k P(\omega_k\mid x))\,p(x)\,dx$ | a floor set by class overlap; real error = Bayes + estimation + approximation |
| Min-risk threshold | act if $P(1\mid x) > \frac{\lambda_{FP}}{\lambda_{FP}+\lambda_{FN}}$ | needs calibrated posteriors |
| Chow's reject rule | abstain if $\max_k P(\omega_k\mid x) < 1-c$ | $0<c<\tfrac12$ (cost of rejecting vs unit error cost) |
| LDA vs QDA | shared vs per-class covariance → linear vs quadratic boundary | QDA needs $K\,d(d+1)/2$ covariance parameters |
| Prior shift fix | $P_{new}(y\mid x)\propto P_{old}(y\mid x)\,P_{new}(y)/P_{old}(y)$ | only if $p(x\mid y)$ unchanged |
| d-separation | path blocked by observed chain/fork middle, or unobserved collider (and descendants) | d-separated ⇒ independent; converse can fail numerically |
| Variable elimination | exponential only in largest factor (treewidth) | order matters; best order NP-hard |
| Hoeffding | $P(\lvert\bar X-\mu\rvert>\epsilon)\le 2e^{-2m\epsilon^2}$ | i.i.d., bounded in $[0,1]$ |
| Finite-class bound | gap $\le\sqrt{(\ln\lvert\mathcal H\rvert+\ln(2/\delta))/2m}$ | simultaneous over all $h$ (union bound) |
| VC dimension | largest shatterable set | lines in $\mathbb R^d$: $d+1$; finite VC ⇔ PAC-learnable |
| Conformal coverage | $P(y\in C(x))\ge 1-\alpha$ | exchangeability; **marginal**, not per-$x$ |
| A\* optimality | expands by $g+h$; optimal | $h$ admissible (tree search) / consistent (graph search) |
| Alpha–beta | same value as minimax, $O(b^{d/2})$ best case | best case needs perfect move ordering |
| DPLL | backtracking + unit propagation + pure literals | complete for SAT; CDCL adds clause learning |
| STRIPS | $s' = (s\setminus\text{del})\cup\text{add}$ | ignore-delete heuristic not admissible (h_add); h_max is |

---

# PART 1 — BAYESIAN DECISION THEORY AND PATTERN RECOGNITION

## 1.1 The setup
Classes $\omega_k$ with priors $P(\omega_k)$, class-conditional densities $p(x\mid\omega_k)$, posterior by Bayes' rule
$$P(\omega_k\mid x)=\frac{p(x\mid\omega_k)P(\omega_k)}{\sum_j p(x\mid\omega_j)P(\omega_j)}.$$
**Base-rate effect:** with a rare class, even a typical positive $x$ can have posterior < 0.5 (notebook 23: $x=\mu_{sick}$ gives 0.45 at prior 0.1).

## 1.2 The Bayes classifier and Bayes error
- For 0/1 loss, the decision minimising error at every $x$ is $\arg\max_k P(\omega_k\mid x)$ → minimises total error. **No classifier can beat it on that distribution.**
- Equal-variance Gaussians: threshold $t=\frac{\mu_0+\mu_1}{2}+\frac{\sigma^2}{\mu_1-\mu_0}\ln\frac{P(\omega_0)}{P(\omega_1)}$ — moves away from the rare class as its prior falls.
- **Decomposition:** test error = Bayes error (irreducible) + approximation error (model family can't represent the Bayes rule) + estimation error (finite data). A well-specified model approaches the Bayes error; an unpruned tree stays above it (overfitting).
- **Interview trap:** "my model has 91% accuracy" with a 9% minority class may be no better than predicting the majority.

## 1.3 Minimum-risk decisions
Loss matrix $\lambda(\alpha_i\mid\omega_j)$. Conditional risk $R(\alpha_i\mid x)=\sum_j\lambda(\alpha_i\mid\omega_j)P(\omega_j\mid x)$. Bayes rule: choose the minimum-risk action at each $x$.
Two-class: act (predict positive) iff $P(1\mid x)>\frac{\lambda_{FP}}{\lambda_{FP}+\lambda_{FN}}$ (with zero cost for correct decisions).
- Min-risk decisions can have **much higher error** but lower cost (notebook 23: 5× the errors, 80% lower cost).
- The threshold is on a **posterior** → requires calibration (`ML_Interview_Notes.md` §2.4); and it depends on the **prior** through the posterior.

## 1.4 The reject option
Abstain at cost $c$ (unit error cost). **Chow's rule:** reject iff $\max_k P(\omega_k\mid x)<1-c$. Meaningful for $0<c<\tfrac12$ (for two classes $\max\ge\tfrac12$ always).
- **Error–reject curve**: error on accepted cases vs reject rate. It depends only on the *ranking* of confidence. Monotone recalibration (e.g. overconfidence) leaves the curve unchanged but changes **which** $c$ produces a given reject rate.
- Confidence unrelated to correctness → flat curve: rejecting doesn't help.
- Same idea: selective prediction, LLM abstention, conformal set size as a reject signal (Part 4).

## 1.5 Generative classifiers: LDA, QDA, Naive Bayes
Fit $p(x\mid\omega_k)=\mathcal N(\mu_k,\Sigma_k)$ and priors; classify by discriminant $g_k(x)=\log p(x\mid\omega_k)+\log P(\omega_k)$.
- **QDA**: own $\Sigma_k$ → quadratic boundary; $K\,d(d+1)/2$ covariance parameters → high variance in high $d$.
- **LDA**: shared $\Sigma$ → $x^\top\Sigma^{-1}x$ cancels → linear $g_k(x)=x^\top\Sigma^{-1}\mu_k-\tfrac12\mu_k^\top\Sigma^{-1}\mu_k+\log P(\omega_k)$. Its posterior is exactly logistic.
- **Gaussian NB** = QDA with diagonal covariances.
- **Fisher LDA** as dimensionality reduction: at most $K-1$ directions maximising between- over within-class scatter; uses labels (unlike PCA).
- Regularised versions (shrinkage LDA, `reg_param` QDA) interpolate.

## 1.6 Generative vs discriminative
Ng & Jordan (2001): generative (NB) reaches its asymptote with $O(\log d)$ examples, discriminative (LR) needs $O(d)$, but LR's asymptotic error is lower when the generative assumptions are wrong. Typical picture: **NB better with few examples, LR better with many** (notebook 23: crossover ≈ 30 examples for 90 binary features with duplicated "phrases").

## 1.7 Prior (label) shift
If $p(x\mid y)$ is fixed but $P(y)$ changes, re-weight: $P_{new}(y\mid x)\propto P_{old}(y\mid x)\,\frac{P_{new}(y)}{P_{old}(y)}$. Unknown new prior: EM (Saerens et al., 2002) — average adjusted posteriors, re-adjust, repeat — **no labels needed**. Invalid under concept shift.

## 1.8 Non-parametric pattern recognition
k-NN posterior estimate; consistent if $k\to\infty$, $k/n\to0$. **Cover–Hart:** asymptotically $R^*\le R_{1NN}\le 2R^*(1-R^*)$ (two classes) — 1-NN plateaus because it copies a noisy neighbour label. Caveat: asymptotic; the curse of dimensionality makes "nearest" meaningless in high $d$.

---

# PART 2 — PROBABILISTIC GRAPHICAL MODELS AND INFERENCE

## 2.1 Bayesian networks
DAG + CPTs; $P(x_1..x_n)=\prod_iP(x_i\mid\text{pa}(x_i))$. Parameters: $\sum_i 2^{|\text{pa}(i)|}$ (binary) instead of $2^n-1$.
Inference is **bidirectional**: predictive (cause→effect) and diagnostic (effect→cause).

## 2.2 Conditional independence
| Pattern | Unobserved middle | Observed middle |
|---|---|---|
| chain $X\to Z\to Y$ | dependent | independent |
| fork $X\leftarrow Z\to Y$ | dependent | independent |
| collider $X\to Z\leftarrow Y$ | **independent** | **dependent** (also if a descendant of $Z$ is observed) |

- **Explaining away** (collider): $P(B\mid A)=0.37$ but $P(B\mid A,E)=0.003$.
- **Berkson's paradox / selection bias**: conditioning on a common effect (admission, being in the dataset) creates spurious negative correlation (notebook 24: $-0.5$ between independent coins).
- **d-separation algorithm:** ancestral subgraph of $X\cup Y\cup Z$ → moralise (marry co-parents, drop directions) → delete $Z$ → disconnected ⇔ d-separated. d-separation ⇒ independence in every distribution that factorises over the graph; dependence may still vanish numerically for specific CPTs (unfaithfulness).
- **Markov blanket** = parents, children, children's other parents; a node is independent of everything else given it.

## 2.3 Exact inference
- **Enumeration**: $O(2^n)$.
- **Variable elimination**: push sums inside products; cost exponential in the largest intermediate factor = induced width; best elimination order is NP-hard (greedy min-fill / min-degree heuristics). Chains/trees: linear. General exact inference is NP-hard (#P for marginals).
- **Belief propagation (sum-product)** on trees = exact marginals via messages; **max-product** = MAP assignment. Loopy BP: approximate, often good (turbo/LDPC decoding).
- `np.einsum(..., optimize=True)` is variable elimination with an automatically chosen order.

## 2.4 Approximate inference
| Method | Idea | Weakness |
|---|---|---|
| Rejection sampling | sample from the prior, discard samples inconsistent with evidence | wastes almost everything when evidence is rare ($\propto P(e)$ kept) |
| Likelihood weighting | clamp evidence, weight by its likelihood | weights degenerate with lots of / downstream evidence |
| Gibbs (MCMC) | resample each variable from $P(x_i\mid\text{MB}(x_i))$ | slow mixing with near-deterministic CPTs; check with multiple chains |
| Variational inference | optimise $q$ to maximise the ELBO (`ML_Interview_Notes.md` §6.5) | biased; mean-field underestimates variance |

## 2.5 Markov random fields
$P(x)=\frac1Z\prod_c\psi_c(x_c)$; potentials aren't probabilities; $Z$ usually intractable. **Ising denoising:** $E(x)=-\beta\sum_{i\sim j}x_ix_j-\eta\sum_ix_iy_i$. ICM = greedy coordinate descent (local optimum); Gibbs gives posterior marginals (uncertainty along edges). CRFs = discriminatively trained MRFs (sequence labelling).

## 2.6 HMMs as chain-structured models
- Forward $\alpha_t(z)=P(x_{1..t},z_t)$, backward $\beta_t(z)=P(x_{t+1..T}\mid z_t)$; posterior $\propto\alpha_t\beta_t$; $O(TK^2)$. Scale per step to avoid underflow.
- **Viterbi** (max-product) gives the single most likely path; it can disagree with per-step argmax of posteriors.
- **Baum–Welch** = EM with forward–backward as the E-step.
- Weak evidence per step + sticky transitions ⇒ Viterbi may never switch state (notebook 24 exercise).

## 2.7 Learning and causality
- Fully observed parameter learning = counting; smooth (Laplace / Dirichlet prior) — unseen parent combinations otherwise undefined.
- Structure learning: score-based (BIC + search) or constraint-based (PC); identifiable only up to **Markov equivalence**.
- **Observing ≠ intervening:** $P(B\mid A)\ne P(B\mid do(A))$; do-operator = cut incoming edges of the intervened variable. Valid only if arrows are causal (an assumption, not learned from observational data alone).

---

# PART 3 — STATISTICAL LEARNING THEORY

## 3.1 Setting and the optimism of ERM
i.i.d. data; true risk $R(h)$, empirical risk $\hat R(h)$; ERM picks $\hat h=\arg\min\hat R$. $\hat R(\hat h)$ is **biased downward** because $\hat h$ was selected (best of 1,000 coin-flip classifiers on 50 points: training error ≈ 0.28). Same effect: tuning on validation, multiple testing.

## 3.2 Concentration
**Hoeffding** (bounded i.i.d.): $P(|\bar X-\mu|>\epsilon)\le 2e^{-2m\epsilon^2}$ — finite-sample, distribution-free, loose (10–16× in notebook 25). One fixed $h$: $R(h)\le\hat R(h)+\sqrt{\ln(2/\delta)/2m}$ — this is why **one untouched test set** gives a trustworthy estimate.

## 3.3 Finite classes and PAC
Union bound ⇒ simultaneously for all $h\in\mathcal H$: $R(h)\le\hat R(h)+\sqrt{\frac{\ln|\mathcal H|+\ln(2/\delta)}{2m}}$. Cost of choice is **logarithmic** in $|\mathcal H|$.
Sample complexity (finite $\mathcal H$):
- realizable: $m\ge\frac1\epsilon(\ln|\mathcal H|+\ln\frac1\delta)$
- agnostic: $m\ge\frac{2}{\epsilon^2}(\ln|\mathcal H|+\ln\frac2\delta)$ (one common constant)
**PAC learnable:** for all $\epsilon,\delta$, polynomially many samples give $R(\hat h)\le\epsilon$ (or $\le\min R+\epsilon$) w.p. $\ge1-\delta$.

## 3.4 VC dimension
Shatter = realise all $2^m$ labellings. $d_{VC}$ = size of largest shatterable set ("**some** set of $d$ can, **no** set of $d+1$ can").
| Class | $d_{VC}$ |
|---|---|
| thresholds on $\mathbb R$ | 1 |
| intervals | 2 |
| half-spaces in $\mathbb R^d$ (with bias) | $d+1$ |
| axis-aligned rectangles in $\mathbb R^2$ | 4 |
| $\text{sign}(\sin(\omega x))$ | $\infty$ (one parameter) |
- **Sauer–Shelah:** $\Pi_{\mathcal H}(m)\le\sum_{i\le d}\binom mi\le(em/d)^d$ — polynomial growth. Half-planes in general position achieve exactly $2\sum_{i\le2}\binom{m-1}{i}$ (Cover 1965).
- **VC bound** (one form): $R\le\hat R+\sqrt{\frac8m\left(d\ln\frac{2em}{d}+\ln\frac4\delta\right)}$. **Fundamental theorem:** finite $d_{VC}$ ⇔ PAC-learnable (binary classification, 0/1 loss). Rule of thumb $m\approx10\,d_{VC}$.
- Vacuous for networks ($d_{VC}\sim$ #params, often $>m$).

## 3.5 Rademacher complexity
$\hat{\mathfrak R}_S(\mathcal H)=\mathbb E_\sigma\sup_h\frac1m\sum\sigma_ih(x_i)$: how well the class fits random signs **on this data**. Gap $\lesssim2\hat{\mathfrak R}_S+O(\sqrt{\ln(1/\delta)/m})$. For $\{x\mapsto w^\top x:\|w\|\le B\}$: $\hat{\mathfrak R}\le B\max\|x\|/\sqrt m$ — scales with the **norm**, not the parameter count ⇒ theory behind weight decay and margin bounds.

## 3.6 Where classical theory breaks
- **Random-label memorisation** (Zhang et al., 2017): the same net fits random labels (≈100% train) and generalises on real ones ⇒ capacity alone can't explain generalisation; real structure is learned first (random labels took ~3× longer in notebook 25).
- **Double descent:** min-norm least squares on random features — test error peaks at $p\approx n$ (interpolation threshold), falls again for $p\gg n$; ridge removes the peak.
- Modern explanations: implicit bias of SGD (min-norm, flat minima), norm/margin bounds, PAC-Bayes and compression bounds (some non-vacuous).

## 3.7 No free lunch
Averaged over all target functions, every learner has the same off-training-set error (exactly 0.5 for boolean functions). Learning works only via **inductive bias** matching reality.

---

# PART 4 — FEW LABELS, DISTRIBUTION SHIFT AND UNCERTAINTY

## 4.1 Active learning
Uncertainty sampling: least confidence $1-\max p$, margin $p_{(1)}-p_{(2)}$, entropy. Query-by-committee: disagreement (epistemic). Typically 30–55% fewer labels on clean data (notebook 26).
Caveats: **sampling bias** (labelled set not i.i.d. — keep a random test set), cold start, outlier attraction (combine with density/diversity), model dependence.

## 4.2 Semi-supervised learning
Needs an assumption: **cluster/low-density separation** or **manifold**. Methods: self-training/pseudo-labelling (FixMatch = confidence threshold + weak/strong augmentation consistency), label propagation/spreading on a graph, consistency regularisation. **Fails** when classes overlap or the initial model is weak (confirmation bias: plain self-training *lowered* accuracy from 0.75 → 0.73 in notebook 26 while label spreading reached 0.89).

## 4.3 Distribution shift
| Shift | Changes | Assumed fixed | Remedy |
|---|---|---|---|
| covariate | $p(x)$ | $p(y\mid x)$ | importance weights $w=p_T/p_S$; feature alignment |
| label/prior | $p(y)$ | $p(x\mid y)$ | posterior re-weighting, EM prior estimate |
| concept | $p(y\mid x)$ | — | new labels, retrain |
- Density ratio via a **domain classifier** $c(x)=P(T\mid x)$: $w=\frac{c}{1-c}\frac{n_S}{n_T}$.
- Weighting matters only for **misspecified** models; it costs **effective sample size** $n_{eff}=(\sum w)^2/\sum w^2$ (400 → 18 in notebook 26). No overlap ⇒ impossible without target labels.
- **CORAL**: whiten source with $\Sigma_S^{-1/2}$, recolour with $\Sigma_T^{1/2}$. Per-domain standardisation is a strong baseline. Deep: DANN (adversarial), MMD alignment.

## 4.4 Uncertainty
- **Aleatoric** (data noise, irreducible; model it with a predicted variance + Gaussian NLL) vs **epistemic** (lack of data; reducible).
- **Deep ensembles** (different inits): disagreement = epistemic; strongest simple baseline. Activation choice matters for extrapolation (saturating tanh ensembles agree far from data).
- **MC dropout**: cheap approximation; sensitive to rate; often underestimates.
- Predictive entropy = aleatoric + epistemic; **mutual information** (entropy of mean − mean entropy) isolates the disagreement part.

## 4.5 Conformal prediction
Split conformal: scores $s_i$ on $n$ calibration points; $\hat q$ = $\lceil(n+1)(1-\alpha)\rceil$-th smallest; set $C(x)=\{y: s(x,y)\le\hat q\}$. Guarantee $P(y\in C(x))\ge1-\alpha$ under **exchangeability**, **marginal** over $x$ and over the calibration draw (a fixed calibration set can land slightly below).
- Fixed-width intervals over-cover low-noise regions and under-cover high-noise ones; **CQR** conformalises quantile regression for adaptive width.
- Classification score $1-\hat p_y$ → prediction sets; set size = abstention signal.
- If $\lceil(n+1)(1-\alpha)\rceil>n$ the set must be infinite (need $n\ge1/\alpha-1$).
- **Breaks under shift** (95% promised → 63% in notebook 26); weighted conformal needs density ratios.

## 4.6 OOD detection
Max softmax probability (baseline), ensemble entropy / mutual information, Mahalanobis distance in feature space, energy scores. Single models are often confidently wrong on unseen classes (38% of unseen digits got >90% confidence).

---

# PART 5 — SEARCH AND GAMES

## 5.1 Problem formulation
Initial state, actions, transition model, goal test, step costs. Tree search vs graph search (explored set). Algorithms differ only in **frontier ordering**.

## 5.2 Uninformed search
| | Frontier | Complete | Optimal | Time | Space |
|---|---|---|---|---|---|
| BFS | FIFO | yes | equal step costs | $O(b^d)$ | $O(b^d)$ |
| DFS | LIFO | finite graphs | no | $O(b^m)$ | $O(bm)$ |
| IDS | DFS, limits 0,1,2… | yes | equal costs | $O(b^d)$ | $O(bd)$ |
| UCS (Dijkstra) | min $g$ | yes ($\epsilon>0$ costs) | yes | $O(b^{1+C^*/\epsilon})$ | same |
BFS minimises **steps**, not cost (it waded through mud in notebook 27). IDS's repetition costs only a constant factor ($\approx b/(b-1)$).

## 5.3 Informed search
- $f=g+h$. **Admissible** $h\le h^*$ ⇒ A\* tree search optimal. **Consistent** $h(n)\le c(n,n')+h(n')$ ⇒ admissible, $f$ non-decreasing, graph search optimal without re-expansion.
- **Dominance**: $h_2\ge h_1$ (both admissible) ⇒ A\* with $h_2$ expands no more nodes. 8-puzzle: Manhattan dominates misplaced tiles (20-move optimum: UCS 42k expansions, misplaced 3.5k, Manhattan 643).
- Heuristics from **relaxed problems**, pattern databases, or learning (usually inadmissible).
- **Weighted A\*** $f=g+wh$: cost $\le w\cdot C^*$. Greedy best-first ($f=h$): fast, not optimal.
- Effective branching factor $b^*$: $N+1=1+b^*+\dots+(b^*)^d$.

## 5.4 Local search
Hill climbing (local optima, plateaus, ridges); random restarts; **simulated annealing** (accept worse with $e^{-\Delta/T}$, cool slowly); beam search; genetic algorithms. 12-queens: hill climbing 5% success, annealing 100%. TSP: 2-opt removes crossings.

## 5.5 Adversarial search
Minimax; **alpha–beta**: prune when $\alpha\ge\beta$; same value; best case $O(b^{d/2})$ with perfect ordering, $O(b^{3d/4})$ random ordering. Tic-tac-toe: 550k nodes → 18k (alpha–beta) → 7k (with ordering); perfect play is a draw.
Practical engines: depth limit + evaluation function, iterative deepening, transposition tables, quiescence search (horizon effect), killer moves.

## 5.6 MCTS
Selection (UCT: $\frac WN+c\sqrt{\ln N_p/N}$), expansion, simulation (random playout), backpropagation. Anytime, no evaluation function needed, strength grows with budget. **AlphaZero** = MCTS + policy prior (PUCT) + value network instead of playouts, trained by self-play.

---

# PART 6 — CONSTRAINTS, LOGIC AND PLANNING

## 6.1 CSPs
Variables, domains, constraints. Backtracking + **MRV** (fail first), degree heuristic (tie-break), **LCV**; inference: forward checking, **AC-3** ($O(cd^3)$ for $c$ arcs). Hard Sudoku: no inference → >200k tries; forward checking ≈500; AC-3 ≈290 (fewer nodes, more work per node). Tree-structured CSPs solvable in $O(nd^2)$. Local search (min-conflicts) solves million-queens.

## 6.2 Propositional logic
Model, satisfiability, validity, **entailment** KB ⊨ α (α true in every model of KB) ⇔ KB ∧ ¬α unsatisfiable. Model checking $O(2^n)$. **Resolution** on CNF is refutation-complete. CNF by distribution can blow up exponentially → **Tseitin** transformation (linear, equisatisfiable).

## 6.3 SAT
NP-complete; DPLL = backtracking + unit propagation + pure-literal elimination; **CDCL** adds conflict-driven clause learning, non-chronological backjumping, restarts, watched literals. Encodings: N-queens, scheduling, planning (SATPlan), verification (SMT adds theories).

## 6.4 Horn clauses
≤ 1 positive literal; forward chaining (data-driven) and backward chaining (goal-driven, Prolog) in linear time. Transparent proofs → rule engines in regulated domains.

## 6.5 First-order logic
Objects, relations, quantifiers; **unification** (most general unifier; occurs check); generalised modus ponens; FOL entailment semi-decidable. Decidable fragments: Datalog, description logics (OWL). Prolog pitfalls: left recursion loops, depth-first incompleteness, negation as failure.

## 6.6 Planning
STRIPS/PDDL: preconditions, add and delete lists. Forward (progression) search with heuristics: **ignore-delete-lists** relaxation → $h_{max}$ (admissible), $h_{add}$ (not admissible, more informative), $h_{FF}$ (relaxed plan length). Blocks world, 6-block tower reversal: 807 → 14 expansions. Others: Graphplan, SATPlan, partial-order planning, **HTN** planning. LLM agents: let the model translate to PDDL/constraints, let a solver solve, then validate.

## 6.7 Knowledge representation: semantic networks, ontologies and description logics
Notebook 42 implements all of this. **Semantic networks / knowledge graphs** store facts as (subject, predicate, object) triples; **RDF** is the W3C data model (IRIs as global identifiers) and **SPARQL** its query language (triple patterns = joins). An **ontology** fixes a vocabulary of classes and properties with axioms: **RDFS** (`subClassOf`, `subPropertyOf`, `domain`, `range`) and **OWL** (transitive, symmetric, inverse and functional properties; disjoint and equivalent classes; cardinality and existential restrictions). OWL's semantics is a **description logic**: a decidable fragment of FOL with a **TBox** (terminology: class axioms) and an **ABox** (assertions about individuals); core reasoning tasks are subsumption, instance checking and consistency. Expressiveness costs tractability: $\mathcal{SROIQ}$ (OWL 2 DL) reasoning is N2EXPTIME-complete, so the **OWL 2 profiles** restrict it — **EL** (large class hierarchies, e.g. SNOMED CT; polynomial), **QL** (query rewriting to SQL), **RL** (forward-chaining rules, Datalog-like). OWL is **open-world** and has **no unique-name assumption**: missing facts are unknown, two names may denote the same individual, and `domain`/`range` infer types rather than reject data — closed-world validation is **SHACL**'s job. Older KR: frames (slots and defaults), production rules, and non-monotonic reasoning (defaults that can be retracted), which description logics deliberately avoid.

---

# PART 7 — RAPID-FIRE QUESTIONS

**Why can't any classifier beat the Bayes classifier?** It makes the most probable choice at every input; the Bayes error comes from class overlap, not the model.

**Threshold for "treat" with FN cost 50, FP cost 1?** $1/51\approx0.02$ on the posterior — only valid if posteriors are calibrated.

**What does the error–reject curve measure?** How useful the model's confidence ranking is for abstaining; invariant to monotone recalibration.

**LDA vs logistic regression?** Same linear form; LDA estimates Gaussian class models (efficient if true, biased if not), LR fits $P(y\mid x)$ directly (robust, needs more data).

**When does correcting for prior shift fail?** When $p(x\mid y)$ also changed (concept or covariate-within-class shift).

**Explain explaining away.** Two independent causes of an observed effect become dependent: evidence for one lowers the probability of the other.

**Why is Berkson's paradox a collider problem?** Selection on a common effect conditions on a collider, opening the path between its causes.

**Complexity of exact inference?** NP-hard in general; exponential in treewidth with variable elimination; linear on trees.

**Gibbs sampling fails when…?** Variables are nearly deterministic functions of their neighbours — the chain can't move (poor mixing).

**Viterbi vs forward–backward?** MAP sequence vs per-step marginals; they can disagree.

**$P(y\mid x)$ vs $P(y\mid do(x))$?** Observing vs intervening; equal only without confounding (e.g. randomised $x$).

**What does Hoeffding assume?** Independent, bounded variables; the bound is finite-sample and distribution-free.

**Why does a test set need only Hoeffding, but model selection needs a union bound?** A test set evaluates one fixed hypothesis; selection evaluates many.

**VC dimension of linear classifiers in $\mathbb R^d$?** $d+1$ (with bias).

**Does VC dimension equal the number of parameters?** No: $\sin(\omega x)$ has one parameter and infinite VC dimension.

**Why are VC bounds vacuous for deep nets?** $d_{VC}$ is huge (often > $m$); they ignore norms, margins and the training algorithm.

**What is double descent?** Test error peaks at the interpolation threshold ($p\approx n$) and falls again in the over-parameterised regime; implicit min-norm regularisation.

**No free lunch implies…?** No universally best learner; success comes from assumptions matching the problem.

**Active learning pitfall?** The labelled set is biased, so it can't be used for evaluation.

**When does semi-supervised learning hurt?** When its assumption (clusters, manifold) is false or the initial model is poor (confirmation bias).

**When does importance weighting help?** Covariate shift + misspecified model + overlap; watch effective sample size.

**Aleatoric vs epistemic?** Noise in the data vs ignorance from lack of data; more data reduces only the latter.

**What does conformal prediction guarantee?** Marginal coverage $\ge1-\alpha$ under exchangeability — not per-input, not under shift.

**Is max softmax probability a good OOD score?** A baseline; networks are often confidently wrong far from data. Ensembles and feature-space distances do better.

**BFS vs UCS?** BFS minimises the number of steps; UCS minimises total cost.

**Admissible vs consistent heuristic?** Never overestimates vs satisfies a triangle inequality; consistent ⇒ admissible ⇒ A\* optimal.

**Where do heuristics come from?** Relaxed problems, pattern databases, learning.

**Why does alpha–beta give the same answer as minimax?** It only prunes branches that provably can't change the root decision.

**What does MCTS need that minimax doesn't, and vice versa?** MCTS needs a simulator and playouts, no evaluation function; minimax needs an evaluation function at depth limits.

**MRV vs LCV?** Choose the variable most likely to fail; then the value least likely to cause failure.

**What does arc consistency guarantee?** Every value has support in each neighbouring domain — not a solution in general.

**Entailment via SAT?** KB ⊨ α iff KB ∧ ¬α is unsatisfiable.

**Why Horn clauses?** Linear-time inference with forward/backward chaining.

**Why is the ignore-delete-lists heuristic useful?** Cheap to compute, domain-independent, informative; $h_{max}$ admissible, $h_{add}$/$h_{FF}$ not.
