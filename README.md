# ML Material

There are two ways to use this material. Use the one that fits where you are.

## 📘 New to ML? Start with the notebooks
**[`notebooks/`](notebooks/README.md)** teaches each concept from scratch:

- the intuition first, then plots and the maths one step at a time;
- every algorithm written in pure Python, then NumPy, then scikit-learn or PyTorch;
- exercises with worked solutions.

There are eight parts and two labs:

- **Part 1 (00–07):** the core algorithms. Start at `00_start_here_ml_and_python_primer.ipynb`.
- **Part 2 (08–11):** practical ML on one messy, realistic dataset: cleaning it, building a full project, explaining the model, and using XGBoost, LightGBM and CatBoost.
- **Part 3 (12–14):** time-series forecasting, plus probability & statistics and linear algebra & calculus, taught visually and through simulation.
- **Part 4 (15–17):** deep learning: CNNs for images, RNNs/LSTMs/attention/transformers for sequences, and NLP & LLMs, ending with a tiny GPT trained from scratch, LoRA, quantisation and RAG.
- **Part 5 (18–22):** reinforcement learning, recommender systems, graph neural networks, generative models (VAEs, GANs, diffusion), and ML in production (serving, monitoring, drift, safe rollout, testing).
- **Part 6 (23–28) — AI foundations:** Bayesian decision theory, probabilistic graphical models, statistical learning theory, learning with few labels / shifted data / honest uncertainty, and classical AI (search, games, constraints, logic, planning).
- **Part 7 (29–35) — modern generative AI:** normalizing flows and flow matching, guidance / latent diffusion / diffusion transformers, LLM post-training (SFT, reward models, DPO, GRPO, test-time compute, distillation), agents and their evaluation, LLM serving measurements, self-supervised and multimodal learning, and distributed training.
- **Part 8 (38–42) — applied LLM engineering:** prompting, decoding and structured outputs; context engineering, prompt caching, routing, agent patterns and loop engineering; advanced RAG and its evaluation; LLMOps (fine-tuning vs RAG, LoRA/QLoRA, evals, LLM judges, tracing, guardrails, OWASP); knowledge graphs, ontologies and GraphRAG. Covers the "50 most-asked GenAI interview concepts" (indexed in `GenAI_Engineering_Notes.md` Part 13).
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

Every notes file starts with a clickable **Contents** list (and the long ones with a table of **key equations**, rendered), and every notebook ends with links to the matching sections of the notes.

**[`COVERAGE.md`](COVERAGE.md)** shows, topic by topic, how thoroughly each is taught: explained, derived, implemented, evaluated, practised and maintained.

## ✅ Tested
The code is checked automatically (`tests/`, run on every push by `.github/workflows/tests.yml`):

- **Edge cases vs scikit-learn / SciPy / NumPy:** singleton clusters, tied scores, constant features and targets, singular matrices, tied ranks in rank tests.
- **Gradient checks:** every hand-written backward pass in `dl_from_scratch.py`; a failure fails the run.
- **System-design lessons:** the claims in `ML_System_Design_Notes.md` hold, and every number quoted there is printed by `mlsys_from_scratch.py`.
- **Everything runs:** all `*_from_scratch.py` scripts and all 43 notebooks execute without errors (`slow` tests).

```bash
pip install -r requirements-lock.txt    # exact versions everything was verified with (Python 3.13)
pytest -m "not slow"                    # ~5 seconds
pytest -m slow                          # every script and notebook, about 1.5 hours on 2 CPU cores
python tools/check_references.py --broken   # every "§2.3" / "Part 5" cross-reference resolves
```

What changed and why: see [`CHANGELOG.md`](CHANGELOG.md).

