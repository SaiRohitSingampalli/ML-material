# Coverage Matrix

What this repository teaches, and how thoroughly. A topic *appearing* somewhere isn't the same as being *taught*, so each topic gets a separate mark for six kinds of evidence:

| Dimension | Evidence required for ✅ |
|---|---|
| **Explained** | intuition, terminology and a worked example |
| **Derived** | the equations, their assumptions, and a derivation where one is appropriate |
| **Implemented** | runnable code: from scratch (🐍/🔢) and/or a library (📦) |
| **Evaluated** | appropriate metrics, a comparison with a baseline or library, and at least one failure case |
| **Practised** | exercises with worked solutions |
| **Maintained** | executed by the test suite (`pytest -m slow` runs every course and interview-prep notebook), primary references named, last reviewed date |

✅ = meets the bar · ◐ = partial (e.g. explained but only sketched, or implemented without a failure case) · — = not covered.
**Depth:** **I** = introduced (know what it is), **D** = developed (can implement and evaluate it), **A** = advanced (can debug it and reason about its limits).

Where to find each topic: **NB** = notebook number in `notebooks/`; **Notes** = interview-prep notebook(s) in `interview_prep/` (track.number, linked); **Code** = the from-scratch library it uses (now inside the interview-prep notebooks: ml, ml_part2, dl, nlp, rl, stats, linear_algebra, calculus, mlsys).

Last reviewed: **2026-11-28**, against the tested environment in `requirements-lock.txt` (Python 3.13).

---

## Foundations

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Python / NumPy / pandas primer | 00 | — | — | ✅ | — | ✅ | ◐ | ✅ | ✅ | I |
| Probability, distributions, LLN/CLT (with conditions) | 13 | [02.01](interview_prep/02_probability_and_statistics/01_probability_conditioning_bayes.ipynb), [02.02](interview_prep/02_probability_and_statistics/02_distributions_limit_theorems_information.ipynb) | stats | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Estimation, MLE/MAP, confidence intervals, bootstrap | 13 | [02.03](interview_prep/02_probability_and_statistics/03_estimation_mle_map_bootstrap.ipynb), [02.04](interview_prep/02_probability_and_statistics/04_confidence_intervals.ipynb) | stats | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Hypothesis tests, power, multiple testing, A/B tests | 13, 22 | [02.05](interview_prep/02_probability_and_statistics/05_hypothesis_testing.ipynb), [02.06](interview_prep/02_probability_and_statistics/06_multiple_testing.ipynb) | stats, mlsys | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Linear algebra (SVD, eigen, conditioning) | 14 | [01.01](interview_prep/01_linear_algebra_and_calculus/01_vectors_matrices_subspaces.ipynb) | linear_algebra | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Calculus, gradients, Hessians, optimisation | 14 | [01.08](interview_prep/01_linear_algebra_and_calculus/08_derivatives_gradients_autodiff.ipynb) | calculus | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Information theory (entropy, KL) | 13, 02 | [02.02](interview_prep/02_probability_and_statistics/02_distributions_limit_theorems_information.ipynb) | ml | ✅ | ✅ | ◐ | ◐ | ◐ | ✅ | D |

## Pattern recognition and probabilistic inference

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Bayes classifier, Bayes error, minimum-risk decisions | 23 | [08.01](interview_prep/08_ai_foundations/01_bayesian_decision_theory_pattern_recognition.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Reject option, error–reject curves | 23 | [08.01](interview_prep/08_ai_foundations/01_bayesian_decision_theory_pattern_recognition.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |
| LDA / QDA / Gaussian NB, generative vs discriminative | 04, 23 | [08.01](interview_prep/08_ai_foundations/01_bayesian_decision_theory_pattern_recognition.ipynb), [03.10](interview_prep/03_classical_ml/10_naive_bayes_and_discriminant_analysis.ipynb) | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Prior shift correction (EM) | 23 | [08.01](interview_prep/08_ai_foundations/01_bayesian_decision_theory_pattern_recognition.ipynb) | — | ✅ | ✅ | ✅ | ✅ | — | ✅ | D |
| Bayesian networks, d-separation | 24 | [08.02](interview_prep/08_ai_foundations/02_probabilistic_graphical_models.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Exact inference: enumeration, variable elimination | 24 | [08.02](interview_prep/08_ai_foundations/02_probabilistic_graphical_models.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |
| Sampling: rejection, likelihood weighting, Gibbs | 24 | [08.02](interview_prep/08_ai_foundations/02_probabilistic_graphical_models.ipynb) | — | ✅ | ◐ | ✅ | ✅ | — | ✅ | D |
| MRFs (Ising denoising), CRFs | 24, 53 | [08.02](interview_prep/08_ai_foundations/02_probabilistic_graphical_models.ipynb), [09.12](interview_prep/09_specialised_topics/12_classical_methods_roundup.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| HMMs: forward–backward, Viterbi, Baum–Welch | 24 | [08.02](interview_prep/08_ai_foundations/02_probabilistic_graphical_models.ipynb) | ml_part2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Variational inference, ELBO | 21 | [02.08](interview_prep/02_probability_and_statistics/08_bayesian_inference.ipynb), [04.08](interview_prep/04_deep_learning/08_generative_models.ipynb) | dl | ✅ | ✅ | ✅ (VAE) | ◐ | ◐ | ✅ | D |
| Causal inference: do-operator, confounding, Simpson | 24, 36, 37 | [02.10](interview_prep/02_probability_and_statistics/10_causal_inference.ipynb) | stats | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |

## Statistical learning theory

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Bias–variance decomposition | 03, 25 | [03.02](interview_prep/03_classical_ml/02_bias_variance_regularization_validation.ipynb) | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Hoeffding, union bound, PAC sample complexity | 25 | [08.03](interview_prep/08_ai_foundations/03_statistical_learning_theory.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| VC dimension, shattering, Sauer's lemma | 25 | [08.03](interview_prep/08_ai_foundations/03_statistical_learning_theory.ipynb) | — | ✅ | ◐ (proof sketches) | ✅ | ✅ | ✅ | ✅ | D |
| Rademacher complexity | 25 | [08.03](interview_prep/08_ai_foundations/03_statistical_learning_theory.ipynb) | — | ✅ | ◐ | ✅ | ◐ | — | ✅ | I |
| Double descent, memorisation, implicit regularisation | 25 | [08.03](interview_prep/08_ai_foundations/03_statistical_learning_theory.ipynb) | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| No free lunch | 25 | [08.03](interview_prep/08_ai_foundations/03_statistical_learning_theory.ipynb) | — | ✅ | ◐ | ✅ | ✅ | — | ✅ | I |

## Classical machine learning

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Linear regression, GD variants, regularisation | 01 | [03.05](interview_prep/03_classical_ml/05_linear_regression_ridge_lasso.ipynb) | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Logistic regression, softmax | 02 | [03.07](interview_prep/03_classical_ml/07_logistic_softmax_perceptron.ipynb) | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Evaluation, CV, leakage, metrics | 03, 36 | [03.02](interview_prep/03_classical_ml/02_bias_variance_regularization_validation.ipynb) | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| k-NN, Naive Bayes, SVM (kernels) | 04 | [03.10](interview_prep/03_classical_ml/10_naive_bayes_and_discriminant_analysis.ipynb) | ml | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Trees, random forests, boosting (XGBoost maths) | 05, 11 | [03.12](interview_prep/03_classical_ml/12_decision_trees.ipynb) | ml, ml_part2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Clustering, GMM/EM, PCA, t-SNE, anomaly detection | 06 | [03.15](interview_prep/03_classical_ml/15_clustering.ipynb) | ml, ml_part2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Data preparation, EDA, pipelines | 08 | [03.04](interview_prep/03_classical_ml/04_feature_engineering_interpretability.ipynb) | — | ✅ | — | ✅ | ✅ | ✅ | ✅ | A |
| End-to-end project, calibration, cost-based thresholds | 09 | [03.03](interview_prep/03_classical_ml/03_evaluation_metrics_imbalanced_data.ipynb) | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | A |
| Interpretability (PDP, SHAP, LIME, counterfactuals) | 10 | [03.04](interview_prep/03_classical_ml/04_feature_engineering_interpretability.ipynb) | — | ✅ | ✅ (Shapley) | ✅ | ✅ | ✅ | ✅ | A |
| Time series forecasting | 12 | [03.21](interview_prep/03_classical_ml/21_time_series_and_sequence_models.ipynb) | ml_part2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Active learning | 26 | [08.04](interview_prep/08_ai_foundations/04_few_labels_shift_uncertainty.ipynb) | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| Semi-supervised learning | 26 | [08.04](interview_prep/08_ai_foundations/04_few_labels_shift_uncertainty.ipynb) | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| Distribution shift, importance weighting, domain adaptation | 22, 26 | [08.04](interview_prep/08_ai_foundations/04_few_labels_shift_uncertainty.ipynb) | mlsys | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |
| Uncertainty: ensembles, MC dropout, conformal, OOD | 26 | [08.04](interview_prep/08_ai_foundations/04_few_labels_shift_uncertainty.ipynb) | — | ✅ | ✅ (conformal) | ✅ | ✅ | ✅ | ✅ | D |
| Real-data capstone (GLMs, grouped CV, causal estimate) | 37 | — | — | ✅ | ◐ | ✅ | ✅ | ✅ (open extensions) | ✅ | A |
| Diagnosis and debugging exercises | 36 | [03.02](interview_prep/03_classical_ml/02_bias_variance_regularization_validation.ipynb), [03.05](interview_prep/03_classical_ml/05_linear_regression_ridge_lasso.ipynb) | — | ✅ | — | ✅ | ✅ | ✅ | ✅ | A |

## Classical AI

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Uninformed search (BFS, DFS, IDS, UCS) | 27 | [08.05](interview_prep/08_ai_foundations/05_search_and_games.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| A\*, heuristics, admissibility, consistency | 27 | [08.05](interview_prep/08_ai_foundations/05_search_and_games.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Local search, simulated annealing | 27 | [08.05](interview_prep/08_ai_foundations/05_search_and_games.ipynb) | — | ✅ | ◐ | ✅ | ✅ | — | ✅ | D |
| Minimax, alpha–beta | 27 | [08.05](interview_prep/08_ai_foundations/05_search_and_games.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Monte Carlo tree search | 27 | [08.05](interview_prep/08_ai_foundations/05_search_and_games.ipynb) | — | ✅ | ◐ | ✅ | ✅ | — | ✅ | D |
| CSPs: backtracking, MRV/LCV, forward checking, AC-3 | 28 | [08.06](interview_prep/08_ai_foundations/06_constraints_logic_planning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Propositional logic, resolution, DPLL/SAT | 28 | [08.06](interview_prep/08_ai_foundations/06_constraints_logic_planning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Horn clauses, forward/backward chaining | 28 | [08.06](interview_prep/08_ai_foundations/06_constraints_logic_planning.ipynb) | — | ✅ | ✅ | ✅ | ◐ | — | ✅ | D |
| First-order logic, unification, Prolog | 28 | [08.06](interview_prep/08_ai_foundations/06_constraints_logic_planning.ipynb) | — | ✅ | ◐ | ✅ | ◐ | ✅ | ✅ | I |
| STRIPS planning and heuristics | 28 | [08.06](interview_prep/08_ai_foundations/06_constraints_logic_planning.ipynb) | — | ✅ | ◐ | ✅ | ✅ | — | ✅ | D |
| Knowledge representation: RDF, SPARQL, RDFS/OWL ontologies, reasoning, SHACL | 42 | [08.06](interview_prep/08_ai_foundations/06_constraints_logic_planning.ipynb), [05.10](interview_prep/05_nlp_and_llms/10_retrieval_augmented_generation.ipynb) | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |

## Signal and image processing

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Sampling, Nyquist, aliasing, quantisation | 43 | [09.05](interview_prep/09_specialised_topics/05_digital_signal_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Convolution, LTI systems, convolution theorem | 43 | [09.05](interview_prep/09_specialised_topics/05_digital_signal_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| DFT and FFT (from scratch), spectra, resolution | 43 | [09.05](interview_prep/09_specialised_topics/05_digital_signal_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Windowing and spectral leakage | 43 | [09.05](interview_prep/09_specialised_topics/05_digital_signal_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| FIR/IIR filters, z-transform, poles and zeros, zero-phase filtering | 43 | [09.05](interview_prep/09_specialised_topics/05_digital_signal_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| STFT and spectrograms | 43 | [09.05](interview_prep/09_specialised_topics/05_digital_signal_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Correlation, matched filters, autocorrelation | 43 | [09.05](interview_prep/09_specialised_topics/05_digital_signal_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Resampling and anti-aliasing | 43 | [09.05](interview_prep/09_specialised_topics/05_digital_signal_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Wavelets (Haar DWT from scratch) and wavelet denoising | 43 | [09.05](interview_prep/09_specialised_topics/05_digital_signal_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Wiener and Kalman filtering | 43, 12 | [09.05](interview_prep/09_specialised_topics/05_digital_signal_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Colour spaces, chroma subsampling | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Histograms, equalisation, CLAHE | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Spatial filtering: Gaussian, median, bilateral | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Edges: Sobel, LoG, Canny (from scratch) | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| 2-D frequency domain, notch filtering | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Otsu, morphology, connected components, watershed | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Geometric transforms, interpolation, aliasing | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Harris, HOG, SIFT matching with RANSAC | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Hough transform | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Denoising (TV, NLM, wavelets) and deblurring (Wiener, Richardson–Lucy) | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| DCT and JPEG compression | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Gaussian and Laplacian pyramids | 44 | [09.06](interview_prep/09_specialised_topics/06_digital_image_processing.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |

## Deep learning

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| MLPs, backprop, autograd, gradient checking | 07 | [04.01](interview_prep/04_deep_learning/01_backpropagation_and_autograd.ipynb) | dl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Initialisation, normalisation, optimisers | 07 | [04.02](interview_prep/04_deep_learning/02_layers_activations_initialization_normalization.ipynb), [04.03](interview_prep/04_deep_learning/03_optimization.ipynb) | dl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| CNNs, ResNets, augmentation | 15 | [04.05](interview_prep/04_deep_learning/05_convolutional_networks.ipynb) | dl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| RNNs, LSTM/GRU, BPTT | 16 | [04.06](interview_prep/04_deep_learning/06_recurrent_networks.ipynb) | dl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Attention, transformers | 16 | [04.07](interview_prep/04_deep_learning/07_attention_and_transformers.ipynb) | dl, nlp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Self-supervised learning (contrastive, MAE, collapse) | 34 | [04.09](interview_prep/04_deep_learning/09_representation_and_multimodal_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Graph neural networks | 20 | — (notebook only) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Distributed training, mixed precision, ZeRO/FSDP | 35 | [04.10](interview_prep/04_deep_learning/10_efficiency_distributed_training_production.ipynb) | — | ✅ | ✅ | ✅ (real DDP on CPU) | ✅ | ✅ | ✅ | D |

## Computer vision

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Degradation problem, residual networks, BatchNorm | 45 | [09.01](interview_prep/09_specialised_topics/01_cv_architectures_transfer_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Vision Transformers from scratch; CNN vs ViT vs data size | 45 | [09.01](interview_prep/09_specialised_topics/01_cv_architectures_transfer_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Transfer learning: linear probe, fine-tuning, discriminative learning rates | 45 | [09.01](interview_prep/09_specialised_topics/01_cv_architectures_transfer_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Saliency, SmoothGrad, Grad-CAM, sanity checks, shortcut learning | 45 | [09.01](interview_prep/09_specialised_topics/01_cv_architectures_transfer_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| IoU, GIoU, NMS (checked against OpenCV) | 46 | [09.02](interview_prep/09_specialised_topics/02_cv_detection_segmentation.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Detection metrics: PR curves, AP, mAP@0.5, COCO mAP (checked against pycocotools) | 46 | [09.02](interview_prep/09_specialised_topics/02_cv_detection_segmentation.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Anchors and k-means anchors; anchor-free CenterNet-style detector | 46 | [09.02](interview_prep/09_specialised_topics/02_cv_detection_segmentation.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Semantic segmentation: U-Net, mIoU, Dice | 46 | [09.02](interview_prep/09_specialised_topics/02_cv_detection_segmentation.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Instance segmentation: centre-offset grouping vs connected components; mask AP | 46 | [09.02](interview_prep/09_specialised_topics/02_cv_detection_segmentation.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| OCR: CRNN and CTC (forward algorithm from scratch), CER | 47 | [09.03](interview_prep/09_specialised_topics/03_cv_ocr_pose_tracking_depth_video.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Pose estimation: heatmaps vs regression, PCK | 47 | [09.03](interview_prep/09_specialised_topics/03_cv_ocr_pose_tracking_depth_video.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Multi-object tracking: Kalman + Hungarian (SORT), MOTA, ID switches | 47 | [09.03](interview_prep/09_specialised_topics/03_cv_ocr_pose_tracking_depth_video.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Stereo depth (block matching vs OpenCV) and monocular depth | 47 | [09.03](interview_prep/09_specialised_topics/03_cv_ocr_pose_tracking_depth_video.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Camera model, triangulation (vs OpenCV), PointNet | 47 | [09.03](interview_prep/09_specialised_topics/03_cv_ocr_pose_tracking_depth_video.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Video: per-frame vs 3-D CNN vs optical flow | 47 | [09.03](interview_prep/09_specialised_topics/03_cv_ocr_pose_tracking_depth_video.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |

## Generative AI

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Autoencoders, VAEs, GANs, DDPM | 21 | [04.08](interview_prep/04_deep_learning/08_generative_models.ipynb) | dl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Normalizing flows (RealNVP) | 29 | [04.08](interview_prep/04_deep_learning/08_generative_models.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Flow matching, rectified flow, reflow | 29 | [04.08](interview_prep/04_deep_learning/08_generative_models.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Conditioning, classifier-free guidance | 30 | [04.08](interview_prep/04_deep_learning/08_generative_models.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Latent diffusion, diffusion transformers (DiT) | 30 | [04.08](interview_prep/04_deep_learning/08_generative_models.ipynb) | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| Editing (SDEdit, inpainting) | 30 | [04.08](interview_prep/04_deep_learning/08_generative_models.ipynb) | — | ✅ | ◐ | ✅ | ◐ | — | ✅ | I |
| Generative evaluation (FD, precision/recall, memorisation) | 30 | [04.08](interview_prep/04_deep_learning/08_generative_models.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Audio and video generation | — | [04.08](interview_prep/04_deep_learning/08_generative_models.ipynb), [04.09](interview_prep/04_deep_learning/09_representation_and_multimodal_learning.ipynb) | — | ◐ | — | — | — | — | — | I |

## NLP and LLMs

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Tokenisation (BPE), retrieval (TF-IDF, BM25), embeddings | 17 | [05.01](interview_prep/05_nlp_and_llms/01_text_processing_edit_distance.ipynb), [05.02](interview_prep/05_nlp_and_llms/02_subword_tokenization.ipynb), [05.04](interview_prep/05_nlp_and_llms/04_representations_tfidf_bm25_embeddings.ipynb) | nlp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Language models, perplexity, tiny GPT, decoding | 17 | [05.03](interview_prep/05_nlp_and_llms/03_language_models_and_decoding.ipynb) | nlp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| LoRA, quantisation, KV cache | 17, 33 | [05.08](interview_prep/05_nlp_and_llms/08_llm_internals_efficiency_serving.ipynb) | nlp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| RAG and its evaluation | 17 | [05.10](interview_prep/05_nlp_and_llms/10_retrieval_augmented_generation.ipynb) | nlp | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| SFT, data curation | 31 | [05.09](interview_prep/05_nlp_and_llms/09_post_training_and_reasoning.ipynb) | — | ✅ | ◐ | ✅ | ✅ | ◐ | ✅ | D |
| Reward models, reward hacking | 31 | [05.09](interview_prep/05_nlp_and_llms/09_post_training_and_reasoning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |
| DPO | 31 | [05.09](interview_prep/05_nlp_and_llms/09_post_training_and_reasoning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| GRPO / RL with verifiable rewards | 31 | [05.09](interview_prep/05_nlp_and_llms/09_post_training_and_reasoning.ipynb), [06.08](interview_prep/06_reinforcement_learning/08_advanced_and_applied_rl.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Test-time compute, pass@k, distillation | 31 | [05.09](interview_prep/05_nlp_and_llms/09_post_training_and_reasoning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |
| Chain-of-thought / reasoning training | 31 | [05.09](interview_prep/05_nlp_and_llms/09_post_training_and_reasoning.ipynb) | — | ✅ | — | ◐ (format only) | — | ◐ | ✅ | I |
| LLM evaluation and contamination | 17, 31 | [05.11](interview_prep/05_nlp_and_llms/11_evaluation_and_llmops.ipynb), [05.09](interview_prep/05_nlp_and_llms/09_post_training_and_reasoning.ipynb) | nlp | ✅ | ◐ | ✅ | ✅ | ◐ | ✅ | D |

## Agents and applied GenAI

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Agent loop, tools, schemas, MCP | 32 | [05.12](interview_prep/05_nlp_and_llms/12_agents_tools_and_safety.ipynb) | — | ✅ | — | ✅ (simulated model) | ✅ | ✅ | ✅ | D |
| Safety: permission gates, prompt injection, idempotency | 32 | [05.12](interview_prep/05_nlp_and_llms/12_agents_tools_and_safety.ipynb) | — | ✅ | — | ✅ | ✅ | ✅ | ✅ | D |
| Context management and memory | 32 | [05.12](interview_prep/05_nlp_and_llms/12_agents_tools_and_safety.ipynb) | — | ✅ | ◐ (cost model) | ✅ | ✅ | ✅ | ✅ | D |
| Agent evaluation: state checks, pass^k, cost | 32 | [05.12](interview_prep/05_nlp_and_llms/12_agents_tools_and_safety.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Agents with a real LLM | — | [05.14](interview_prep/05_nlp_and_llms/14_genai_engineering_overview_and_review.ipynb) | — | ◐ | — | ◐ (adapter sketch, not run) | — | — | — | I |
| Sampling (temperature, top-k/p, min-p), streaming, encoder vs decoder | 38 | [05.07](interview_prep/05_nlp_and_llms/07_llm_architecture_pretraining_prompting.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| In-context learning, chain-of-thought, reasoning budgets | 38 | [05.07](interview_prep/05_nlp_and_llms/07_llm_architecture_pretraining_prompting.ipynb) | — | ✅ | ◐ | ✅ (tiny trained models) | ✅ | ✅ | ✅ | D |
| Chat templates, structured output, constrained decoding, tool calling | 38 | [05.07](interview_prep/05_nlp_and_llms/07_llm_architecture_pretraining_prompting.ipynb) | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| Context engineering, lost-in-the-middle, prompt caching | 39 | [05.12](interview_prep/05_nlp_and_llms/12_agents_tools_and_safety.ipynb) | — | ✅ | ◐ | ✅ (simulated reader; real KV reuse) | ✅ | ✅ | ✅ | D |
| Model routing and cascades | 39 | [05.12](interview_prep/05_nlp_and_llms/12_agents_tools_and_safety.ipynb) | — | ✅ | — | ✅ | ✅ | ✅ | ✅ | D |
| Workflows vs agents, ReAct, planning, memory, multi-agent, HITL | 39 | [05.12](interview_prep/05_nlp_and_llms/12_agents_tools_and_safety.ipynb) | — | ✅ | — | ✅ (simulated model) | ✅ | ✅ | ✅ | D |
| Loop engineering: verifiers, hooks, progress files, sub-agents, worktrees | 39 | [05.12](interview_prep/05_nlp_and_llms/12_agents_tools_and_safety.ipynb) | — | ✅ | — | ✅ (simulated coder) | ✅ | ✅ | ✅ | D |
| Chunking, ANN (HNSW from scratch, hnswlib, FAISS IVF), hybrid search, RRF | 40 | [05.10](interview_prep/05_nlp_and_llms/10_retrieval_augmented_generation.ipynb) | — | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | D |
| Reranking, query rewriting (multi-query, HyDE), citations, agentic RAG | 40 | [05.10](interview_prep/05_nlp_and_llms/10_retrieval_augmented_generation.ipynb) | — | ✅ | — | ✅ | ✅ | ✅ | ✅ | D |
| RAG metrics: context precision/recall, faithfulness, answer relevancy | 40 | [05.10](interview_prep/05_nlp_and_llms/10_retrieval_augmented_generation.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Knowledge-graph embeddings (TransE), entity resolution, graph analytics | 42 | [05.10](interview_prep/05_nlp_and_llms/10_retrieval_augmented_generation.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| GraphRAG vs vector RAG | 42 | [05.10](interview_prep/05_nlp_and_llms/10_retrieval_augmented_generation.ipynb) | — | ✅ | — | ✅ | ✅ | ◐ | ✅ | D |
| Fine-tuning vs RAG vs prompting; hallucination measured | 41 | [05.11](interview_prep/05_nlp_and_llms/11_evaluation_and_llmops.ipynb) | — | ✅ | — | ✅ (tiny trained models) | ✅ | ✅ | ✅ | D |
| LoRA (merge) and QLoRA (NF4, double quantisation) | 17, 41 | [05.11](interview_prep/05_nlp_and_llms/11_evaluation_and_llmops.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Eval sets, paired tests, regression gates, LLM-as-judge biases and κ | 41 | [05.11](interview_prep/05_nlp_and_llms/11_evaluation_and_llmops.ipynb) | — | ✅ | ✅ | ✅ (simulated judge) | ✅ | ✅ | ✅ | D |
| Observability: tracing, OpenTelemetry GenAI conventions | 41 | [05.11](interview_prep/05_nlp_and_llms/11_evaluation_and_llmops.ipynb) | — | ✅ | — | ✅ | ◐ | — | ✅ | D |
| Guardrails, PII redaction, injection detection, OWASP LLM Top 10 (2025) | 41 | [05.11](interview_prep/05_nlp_and_llms/11_evaluation_and_llmops.ipynb) | — | ✅ | — | ✅ | ✅ | ◐ | ✅ | D |

## Deep RL, Bayesian ML and trustworthy ML

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Deadly triad (Baird's counterexample) | 48 | [06.06](interview_prep/06_reinforcement_learning/06_function_approximation_and_dqn.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| DQN: replay and target networks (ablated, 3 seeds) | 48 | [06.06](interview_prep/06_reinforcement_learning/06_function_approximation_and_dqn.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Double DQN and maximisation bias | 48 | [06.06](interview_prep/06_reinforcement_learning/06_function_approximation_and_dqn.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Actor-critic, GAE, PPO (vs A2C and unclipped) | 18, 48 | [06.07](interview_prep/06_reinforcement_learning/07_policy_gradients_actor_critic_ppo.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Imitation learning: behaviour cloning, DAgger | 48 | [06.08](interview_prep/06_reinforcement_learning/08_advanced_and_applied_rl.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Offline RL: CQL vs naive offline DQN | 48 | [06.08](interview_prep/06_reinforcement_learning/08_advanced_and_applied_rl.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Bayesian linear regression (conjugate) | 49 | [09.10](interview_prep/09_specialised_topics/10_bayesian_machine_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Gaussian processes: kernels, marginal likelihood, calibration (vs scikit-learn) | 49 | [09.10](interview_prep/09_specialised_topics/10_bayesian_machine_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| MCMC: Metropolis–Hastings, HMC, ESS, R-hat (vs emcee) | 24, 49 | [09.10](interview_prep/09_specialised_topics/10_bayesian_machine_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Variational inference (mean-field vs full) and Laplace | 21, 49 | [09.10](interview_prep/09_specialised_topics/10_bayesian_machine_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| NN uncertainty: deep ensembles, MC dropout | 49 | [09.10](interview_prep/09_specialised_topics/10_bayesian_machine_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Bayesian optimisation: GP + expected improvement (vs random, TPE) | 49 | [09.10](interview_prep/09_specialised_topics/10_bayesian_machine_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Adversarial examples (FGSM, PGD) and adversarial training | 50 | [09.11](interview_prep/09_specialised_topics/11_trustworthy_ml.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Membership inference; differential privacy; DP-SGD with RDP accounting | 50 | [09.11](interview_prep/09_specialised_topics/11_trustworthy_ml.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Federated learning: FedAvg, non-IID drift, FedProx | 50 | [09.11](interview_prep/09_specialised_topics/11_trustworthy_ml.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Fairness metrics, proxies, biased labels, post-processing, impossibility | 10, 50 | [09.11](interview_prep/09_specialised_topics/11_trustworthy_ml.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Continual learning: forgetting, replay, EWC | 50 | [09.11](interview_prep/09_specialised_topics/11_trustworthy_ml.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Calibration: ECE, temperature scaling | 09, 50 | [09.11](interview_prep/09_specialised_topics/11_trustworthy_ml.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |

## Efficient architectures, speech and classical methods

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| FlashAttention-style tiled attention, online softmax (vs `scaled_dot_product_attention`) | 51 | [04.10](interview_prep/04_deep_learning/10_efficiency_distributed_training_production.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Mixture of Experts: top-k routing, load-balancing loss, active vs total parameters | 51 | [04.10](interview_prep/04_deep_learning/10_efficiency_distributed_training_production.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| State-space models: recurrence = convolution, selectivity (Mamba), KV cache vs state | 51 | [04.10](interview_prep/04_deep_learning/10_efficiency_distributed_training_production.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Pruning: unstructured, structured, gradual; sparse-kernel caveat | 51 | [04.10](interview_prep/04_deep_learning/10_efficiency_distributed_training_production.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Knowledge distillation: temperature, transfer sets | 51 | [04.10](interview_prep/04_deep_learning/10_efficiency_distributed_training_production.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Low-rank factorisation; depthwise-separable convolutions | 45, 51 | [04.10](interview_prep/04_deep_learning/10_efficiency_distributed_training_production.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Source–filter model; pitch by autocorrelation (vs YIN) | 52 | [09.09](interview_prep/09_specialised_topics/09_speech_and_audio.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| LPC and formants (Levinson–Durbin) | 52 | [09.09](interview_prep/09_specialised_topics/09_speech_and_audio.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Mel filterbank, log-mel, MFCCs (vs librosa); cross-speaker generalisation | 52 | [09.09](interview_prep/09_specialised_topics/09_speech_and_audio.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Noise augmentation, SpecAugment | 52 | [09.09](interview_prep/09_specialised_topics/09_speech_and_audio.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Speech recognition with CTC; phone error rate | 47, 52 | [09.09](interview_prep/09_specialised_topics/09_speech_and_audio.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| ASR/TTS/speaker-recognition landscape (Whisper, wav2vec 2.0, RNN-T) | 52 | [09.09](interview_prep/09_specialised_topics/09_speech_and_audio.ipynb) | — | ✅ | ◐ | — | — | — | ✅ | I |
| Association rules: Apriori, lift (vs mlxtend, FP-growth) | 53 | [09.12](interview_prep/09_specialised_topics/12_classical_methods_roundup.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Survival analysis: Kaplan–Meier, log-rank, Cox, C-index (vs statsmodels) | 53 | [09.12](interview_prep/09_specialised_topics/12_classical_methods_roundup.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Linear-chain CRFs: forward algorithm, Viterbi, training (vs CRFsuite) | 24, 53 | [09.12](interview_prep/09_specialised_topics/12_classical_methods_roundup.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Extended Kalman and particle filters | 43, 53 | [09.12](interview_prep/09_specialised_topics/12_classical_methods_roundup.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Evolutionary algorithms: GA, evolution strategies, differential evolution | 53 | [09.12](interview_prep/09_specialised_topics/12_classical_methods_roundup.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Fuzzy logic: Mamdani inference (vs scikit-fuzzy) | 53 | [09.12](interview_prep/09_specialised_topics/12_classical_methods_roundup.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |

## Modern attention, long context and reasoning

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| KV-cache sizing; MQA/GQA (= SDPA `enable_gqa`) | 33, 54 | [04.11](interview_prep/04_deep_learning/11_modern_attention_and_long_context.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Multi-head latent attention: absorption, decoupled RoPE | 54 | [04.11](interview_prep/04_deep_learning/11_modern_attention_and_long_context.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Sliding-window attention and local/global hybrids | 54 | [04.11](interview_prep/04_deep_learning/11_modern_attention_and_long_context.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Learned sparse attention (DSA-style lightning indexer) | 54 | [04.11](interview_prep/04_deep_learning/11_modern_attention_and_long_context.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Linear attention, Mamba-2 state-space duality, DeltaNet, Gated DeltaNet, KDA | 51, 54 | [04.11](interview_prep/04_deep_learning/11_modern_attention_and_long_context.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| QSA, CSA/HCA, CSA2, causal encoder–decoder (notes only) | — | [04.11](interview_prep/04_deep_learning/11_modern_attention_and_long_context.ipynb) | — | ✅ | ◐ | — | — | — | ✅ | I |
| Gated attention, hyper-connections and mHC (Sinkhorn), looped transformers | 54 | [04.11](interview_prep/04_deep_learning/11_modern_attention_and_long_context.ipynb) | — | ✅ | ✅ | ◐ | — | ✅ | ✅ | I |
| RoPE scaling: PI, NTK-aware, YaRN; needle tests | 54 | [04.11](interview_prep/04_deep_learning/11_modern_attention_and_long_context.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| RAG in production: incremental indexing, freshness, golden sets, regression gates | 40 | [05.10](interview_prep/05_nlp_and_llms/10_retrieval_augmented_generation.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Chain of thought vs direct answers; depth and length generalisation | 55 | [05.09](interview_prep/05_nlp_and_llms/09_post_training_and_reasoning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| RLVR with GRPO: outcome vs process rewards | 31, 55 | [05.09](interview_prep/05_nlp_and_llms/09_post_training_and_reasoning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| CoT faithfulness interventions; self-consistency; adaptive thinking | 55 | [05.09](interview_prep/05_nlp_and_llms/09_post_training_and_reasoning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |
| Graph neural networks (interview notes) | 20 | [09.08](interview_prep/09_specialised_topics/08_graph_neural_networks.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | D |

## LLM application system design (notes)

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| Answer framework for LLM system-design interviews | — | [10.01](interview_prep/10_ai_system_design/01_answer_framework.ipynb) | — | ✅ | ◐ | — | ◐ | ✅ | ✅ | I |
| AI gateway, routing/cascades, context assembly, four kinds of cache | 33 | [10.02](interview_prep/10_ai_system_design/02_building_blocks.ipynb) | — | ✅ | ◐ | — | ◐ | ✅ | ✅ | I |
| Agent memory, tools/MCP, loop control, durable execution, sandboxing | 32 | [10.02](interview_prep/10_ai_system_design/02_building_blocks.ipynb) | — | ✅ | ◐ | — | ◐ | ✅ | ✅ | I |
| Guardrails, observability, eval-gated CI/CD, multi-tenancy | 40, 41 | [10.02](interview_prep/10_ai_system_design/02_building_blocks.ipynb) | — | ✅ | ◐ | — | ◐ | ✅ | ✅ | I |
| Back-of-envelope: tokens, cost, latency, KV memory | 33, 54 | [10.03](interview_prep/10_ai_system_design/03_estimation_retrieval_prompting_serving.ipynb) | — | ✅ | ◐ | — | ◐ | ✅ | ✅ | I |
| Contextual retrieval, ColBERT late interaction, ColPali multimodal RAG, query routing | 40 | [10.03](interview_prep/10_ai_system_design/03_estimation_retrieval_prompting_serving.ipynb) | — | ✅ | ◐ | — | ◐ | ✅ | ✅ | I |
| Tree of thought, DSPy-style prompt optimisation | 55 | [10.03](interview_prep/10_ai_system_design/03_estimation_retrieval_prompting_serving.ipynb) | — | ✅ | ◐ | — | ◐ | ✅ | ✅ | I |
| Diffusion LLMs, on-device models, realtime voice agents | 52 | [10.03](interview_prep/10_ai_system_design/03_estimation_retrieval_prompting_serving.ipynb) | — | ✅ | ◐ | — | ◐ | ✅ | ✅ | I |
| Ten LLM case studies (enterprise RAG, support agent, coding agents, multi-tenant LoRA, documents, voice, computer use, moderation, distillation) | — | [10.04](interview_prep/10_ai_system_design/04_case_studies.ipynb) | — | ✅ | ◐ | — | ◐ | ✅ | ✅ | I |
| Governance: EU AI Act (with 2026 amendments), NIST AI RMF, ISO 42001 | — | [10.05](interview_prep/10_ai_system_design/05_governance_frameworks_behavioural_review.ipynb) | — | ✅ | ◐ | — | ◐ | ✅ | ✅ | I |
| Framework landscape; behavioural questions for AI roles | — | [10.05](interview_prep/10_ai_system_design/05_governance_frameworks_behavioural_review.ipynb) | — | ✅ | ◐ | — | ◐ | ✅ | ✅ | I |

## Production and systems

| Topic | NB | Notes | Code | Expl. | Deriv. | Impl. | Eval. | Pract. | Maint. | Depth |
|---|---|---|---|---|---|---|---|---|---|---|
| ML system design: features, skew, registry, rollouts, drift | 22 | [07.01](interview_prep/07_ml_system_design/01_framework_and_cheat_sheet.ipynb) | mlsys | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| LLM serving: TTFT/TPOT, batching, paging, speculative decoding | 33 | [05.08](interview_prep/05_nlp_and_llms/08_llm_internals_efficiency_serving.ipynb) | — | ✅ | ✅ | ✅ | ✅ (CPU-scale) | ✅ | ✅ | D |
| Recommender systems | 19 | [03.22](interview_prep/03_classical_ml/22_recommender_systems.ipynb) | ml_part2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Reinforcement learning (bandits → PPO, RLHF) | 18 | [06.01](interview_prep/06_reinforcement_learning/01_mdps_and_dynamic_programming.ipynb) | rl | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | A |
| Multimodal: CLIP, VLMs, hallucination | 34 | [04.09](interview_prep/04_deep_learning/09_representation_and_multimodal_learning.ipynb) | — | ✅ | ✅ | ✅ | ✅ | ◐ | ✅ | D |

---

## Known gaps (planned or out of scope)

- **Real-LLM experiments.** Everything runs offline on CPUs; agents use a simulated model and post-training uses a tiny GPT. Adapter code for real APIs is shown but not executed.
- **Audio/video generation** (TTS, music, video models) is introduced in the notes only; speech *analysis* and recognition are covered in notebook 52 on synthesised audio (no speech corpus can be downloaded here). Computer-vision notebooks 45–47 use generated images and models trained from scratch (no pretrained weights or COCO/ImageNet downloads are available here); the mechanisms and metrics are real, the scale is not.
- Description-logic reasoning beyond OWL 2 RL rules (tableau reasoners for full OWL DL) is described, not run.
- **GenAI notebooks 38–42 use tiny trained models or clearly labelled simulations** (a judge, a reader, a coding agent) because no real LLM can be downloaded in the test environment; the mechanisms and measurements carry over, the magnitudes do not.
- Exercise solutions are in the notebooks themselves; there are no separate graded assessments.

Changes are recorded in [`CHANGELOG.md`](CHANGELOG.md).
