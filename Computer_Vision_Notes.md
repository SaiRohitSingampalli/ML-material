# COMPUTER VISION — ARCHITECTURES, TRANSFER LEARNING, DETECTION, SEGMENTATION, OCR, POSE, TRACKING, DEPTH, 3-D AND VIDEO

Interview-track companion to notebooks 45–47 (image processing foundations: `Signal_and_Image_Processing_Notes.md`). Numbers quoted come from the notebooks' small CPU experiments on generated data; they illustrate mechanisms, not benchmark results.

| Part | Topic | Notebook |
|---|---|---|
| 1 | Architectures, transfer learning, attribution | 45 |
| 2 | Detection and segmentation | 46 |
| 3 | OCR, pose, tracking, depth, 3-D, video | 47 |
| 4 | Rapid-fire questions | — |

<!-- toc -->
**Contents**

- [PART 0 — CHEAT SHEET](#part-0--cheat-sheet)
- [PART 1 — ARCHITECTURES, TRANSFER LEARNING AND ATTRIBUTION](#part-1--architectures-transfer-learning-and-attribution)
  - [1.1 The degradation problem and residual connections](#11-the-degradation-problem-and-residual-connections)
  - [1.2 ResNet anatomy](#12-resnet-anatomy)
  - [1.3 Vision Transformers](#13-vision-transformers)
  - [1.4 Transfer learning](#14-transfer-learning)
  - [1.5 Attribution and shortcut learning](#15-attribution-and-shortcut-learning)
  - [1.6 Architecture map](#16-architecture-map)
- [PART 2 — DETECTION AND SEGMENTATION](#part-2--detection-and-segmentation)
  - [2.1 Boxes, IoU and box losses](#21-boxes-iou-and-box-losses)
  - [2.2 Non-maximum suppression](#22-non-maximum-suppression)
  - [2.3 Detection metrics](#23-detection-metrics)
  - [2.4 Anchors](#24-anchors)
  - [2.5 One-stage vs two-stage detectors](#25-one-stage-vs-two-stage-detectors)
  - [2.6 Semantic segmentation](#26-semantic-segmentation)
  - [2.7 Instance and panoptic segmentation](#27-instance-and-panoptic-segmentation)
- [PART 3 — OCR, POSE, TRACKING, DEPTH, 3-D AND VIDEO](#part-3--ocr-pose-tracking-depth-3-d-and-video)
  - [3.1 OCR and CTC](#31-ocr-and-ctc)
  - [3.2 Pose estimation](#32-pose-estimation)
  - [3.3 Multi-object tracking](#33-multi-object-tracking)
  - [3.4 Depth](#34-depth)
  - [3.5 Camera geometry and point clouds](#35-camera-geometry-and-point-clouds)
  - [3.6 Video](#36-video)
- [PART 4 — RAPID-FIRE QUESTIONS](#part-4--rapid-fire-questions)
<!-- /toc -->

---

# PART 0 — CHEAT SHEET

| Concept | One line |
|---|---|
| Residual block | $x + F(x)$: identity path keeps gradients alive; made 100+ layers trainable |
| BatchNorm | normalise per channel over the batch; `eval()` uses running stats |
| ViT | patches → tokens (= strided conv) + [CLS] + positions → transformer; data-hungry |
| Transfer | linear probe ↔ fine-tune; backbone learning rate ≪ head |
| Grad-CAM | feature maps × averaged gradients → class heat map; sanity-check it |
| IoU / GIoU | overlap / union; GIoU adds a term for disjoint boxes |
| NMS | keep best, drop overlapping same-class boxes |
| AP | area under precision envelope; mAP@0.5 vs COCO mAP@[.5:.95] |
| Anchors | reference boxes + offsets; k-means anchors; anchor-free CenterNet/FCOS |
| Focal loss | $-(1-p_t)^\gamma\log p_t$ for dense, imbalanced predictions |
| U-Net | encoder–decoder + skips; mIoU/Dice, not pixel accuracy |
| Instance seg. | detect-then-mask (Mask R-CNN) or centre + offset grouping |
| CTC | sum over alignments with blanks; CER |
| Pose | keypoint heatmaps; PCK |
| SORT | Kalman + Hungarian + gating; MOTA, ID switches |
| Stereo | $Z = fB/d$, error ∝ $Z^2$ |
| Camera | $x \sim K[R \mid t]X$; triangulate with DLT |
| PointNet | shared MLP + max-pool = permutation invariance |
| Video | motion needs time: 3-D convs, optical flow, space–time attention |

---

# PART 1 — ARCHITECTURES, TRANSFER LEARNING AND ATTRIBUTION

## 1.1 The degradation problem and residual connections
Past ~20 layers, plain CNNs train *worse* (higher **training** loss) — an optimisation failure, not overfitting. Backprop multiplies one Jacobian per layer, so gradients vanish or explode geometrically unless initialisation is exactly right (notebook 45: at 0.8× He init the input gradient after 50 random ReLU layers is ~2·10⁻⁵, at 1.2× ~10⁴). A residual block $x \mapsto x + F(x)$ has Jacobian $I + \partial F/\partial x$: the identity path means the gradient never vanishes (it can still grow, hence BatchNorm and near-zero initialisation of each residual branch — zero-init last BN γ, Fixup, ReZero). Measured: 22 layers, no BatchNorm, 500 steps — plain net stuck at loss ln 6 = 1.79 (chance accuracy), residual net 99.7%. The same residual stream runs through every transformer.

## 1.2 ResNet anatomy
Stem → stages (each halves resolution with stride 2 and doubles channels; 1×1 projection on the skip when shapes change) → global average pool → linear. Basic block: two 3×3 convs; bottleneck: 1×1 reduce → 3×3 → 1×1 expand (ResNet-50: 3-4-6-3 bottleneck blocks, ~25 M parameters). BatchNorm: per-channel batch normalisation + learned scale/shift; train vs eval behaviour differs (`model.eval()`); small batches → GroupNorm/LayerNorm. Ensemble view: many paths of different lengths (Veit et al. 2016).

## 1.3 Vision Transformers
Patchify ($P \times P$), linear projection (= stride-$P$ convolution, verified), prepend [CLS], add learned position embeddings, transformer encoder, classify [CLS]. Weak inductive bias (no locality or translation equivariance built in) → data-hungry: 600 images — CNN 99.9% vs ViT 74.2% test (ViT 100% train); 6,000 images — 100% vs 88.3%. Fewer, larger patches (8×8 → 16 tokens) were faster and more accurate at this scale (94.1%). DeiT (distillation + augmentation) trains ViTs on ImageNet-1k; Swin adds local windows and stages; ConvNeXt modernises CNNs with transformer-era choices.

## 1.4 Transfer learning
Reuse a pretrained backbone. Linear probe (frozen features) → fine-tune all → discriminative learning rates (backbone ≪ head) → gradual unfreezing; adapters/LoRA for large models. Notebook 45, new shape classes, pretrained on a different shape set: with 5 labels/class — scratch 65.2%, linear probe 94.2%, fine-tune all at the head's learning rate 77.2% (the random head's early gradients damage the features), backbone lr ÷ 100 94.4%; with 20/class — 94.8 / 96.8 / 98.4 / 99.8%. Match pretraining preprocessing; more data or more domain shift → fine-tune more layers.

## 1.5 Attribution and shortcut learning
Saliency $|\partial y/\partial x|$ (noisy), SmoothGrad (average over noisy inputs), integrated gradients, **Grad-CAM** (ReLU of feature maps weighted by spatially averaged gradients — coarse, class-specific). **Shortcut learning**: a class-specific 4×4 watermark in training images → 97.6% when the watermark matches, 63.2% when shuffled; Grad-CAM put 20.2% of its mass on corners covering 6.2% of the image (clean model: 0.9%). Sanity check (Adebayo et al. 2018): maps from a random-weight copy correlated only 0.10 (Grad-CAM) with the trained model's — the method passes here; always run it. Attribution shows *where*, not *why*.

## 1.6 Architecture map
AlexNet/VGG → ResNet/ResNeXt/DenseNet → MobileNet/EfficientNet (depthwise-separable convs, compound scaling) → ViT/DeiT → Swin → ConvNeXt; self-supervised backbones (MAE, DINOv2), vision–language (CLIP, SigLIP), promptable foundation models (SAM). Choose a pretrained backbone by accuracy vs latency on the target hardware, then fine-tune.

---

# PART 2 — DETECTION AND SEGMENTATION

## 2.1 Boxes, IoU and box losses
Formats: corners $(x_1, y_1, x_2, y_2)$, COCO/OpenCV $(x, y, w, h)$, centre $(c_x, c_y, w, h)$ — convert explicitly. IoU = intersection / union; match threshold usually 0.5. IoU is 0 for all disjoint pairs (no gradient), so losses use GIoU (subtract the empty share of the enclosing box: −0.68 vs −0.84 for boxes at two distances, both IoU 0), DIoU (centre distance), CIoU (+ aspect ratio).

## 2.2 Non-maximum suppression
Greedy: sort by score, keep the best, drop same-class boxes with IoU > threshold, repeat (ours = OpenCV `NMSBoxes`). Soft-NMS decays scores instead (crowds). CenterNet uses a 3×3 max-pool on the heatmap; DETR needs none (one-to-one Hungarian matching in training). In notebook 46, removing suppression only cost 0.926 → 0.910 mAP@0.5 — duplicates rank below the peak, so AP is forgiving — but at a fixed score threshold they are false alarms.

## 2.3 Detection metrics
TP = matches an unmatched GT of the same class at IoU ≥ t; duplicates are FPs; unmatched GT are FNs. AP = area under the precision envelope of the PR curve (COCO: 101 recall points). mAP@0.5 (VOC) vs COCO mAP@[.5:.95] (localisation-sensitive: 0.864 vs 0.461 for the same ±1.2 px-jittered boxes). COCO also reports small/medium/large AP and AR. Validate custom evaluators against `pycocotools` (ours matched to 3 decimals).

## 2.4 Anchors
Reference boxes (scales × ratios) at every feature-map location; predict class + offsets $(t_x, t_y, t_w, t_h)$ with $w = a_w e^{t_w}$; match GT to anchors by IoU (≥ 0.5 positive, < 0.4 negative). YOLOv2: k-means on box shapes with 1 − IoU distance (3 k-means anchors: mean best IoU 0.84 vs 0.70 for 9 generic ones). Downsides: hyperparameters, many negatives, class imbalance (→ focal loss). Anchor-free: FCOS (distances to the four sides), CenterNet (centre heatmap + size), recent YOLOs.

## 2.5 One-stage vs two-stage detectors
Two-stage: region proposals (RPN) → RoI pooling/align → classify + refine (Faster R-CNN): accurate, slower. One-stage: dense predictions in one pass (SSD, YOLO, RetinaNet with focal loss $-(1-p)^\gamma\log p$ to down-weight easy negatives): fast. Feature pyramids (FPN) for scale. Our CenterNet-style detector (195 k params, 169 s CPU training): mAP@0.5 0.926, COCO mAP 0.725; recall 0.88 on small vs 0.99 on larger objects. Transformers: DETR (set prediction, bipartite matching, no NMS/anchors), Deformable DETR, RT-DETR.

## 2.6 Semantic segmentation
Per-pixel classification. FCN, U-Net (encoder–decoder + skip connections), DeepLab (atrous/dilated convs, ASPP), SegFormer. Metrics: pixel accuracy is misleading (all-background = 0.852 in our scenes); use per-class IoU, mIoU, Dice = $2|A\cap B|/(|A|+|B|)$. U-Net with vs without skips: mIoU 0.923 vs 0.898, boundary-pixel accuracy 0.987 vs 0.980. Dice/focal losses for imbalance (CE + Dice gave 0.918 here — no gain on a balanced-enough task). Upsampling: transposed conv (checkerboard risk) or interpolate + conv.

## 2.7 Instance and panoptic segmentation
Separate masks per object. Top-down: Mask R-CNN (detector + per-RoI mask head, RoIAlign). Bottom-up: predict centres and per-pixel offsets to the centre, group pixels by the centre they point to (Panoptic-DeepLab). Query-based: Mask2Former. Notebook 46: on scenes with touching same-class objects, connected components of a semantic mask recovered 62.5% of objects (mask IoU ≥ 0.5), centre-offset grouping 91.2%; COCO mask AP 0.566 vs 0.823. Panoptic = semantic "stuff" + instance "things" (PQ metric). Promptable: SAM.

---

# PART 3 — OCR, POSE, TRACKING, DEPTH, 3-D AND VIDEO

## 3.1 OCR and CTC
CRNN: CNN → column features → BiLSTM → per-column softmax over characters + blank → **CTC** loss: −log of the summed probability of all alignments that collapse (merge repeats, drop blanks) to the label; computed by a forward (α) recursion over the blank-extended label (our 🐍 version matched `F.ctc_loss` to 5 decimals). Needs $T \ge |\ell|$ + number of repeated adjacent characters. Greedy or beam decoding (+ language model). Metric: **CER** = edit distance / characters (0% on in-distribution 3–7-digit strings; 18.9% on 10-digit strings — length and spacing extrapolation is hard). Pipeline: text detection → recognition; modern: TrOCR, end-to-end document VLMs.

## 3.2 Pose estimation
Heatmap per keypoint (Gaussian target, MSE or focal loss, argmax/soft-argmax decode) vs direct coordinate regression. On seen positions both were precise (PCK@3px 1.00 vs 0.999); on figures shifted to unseen positions regression collapsed (0.055, 8.7 px mean error) while heatmaps held (0.999) — translation equivariance of a fully convolutional output. Metrics: PCK@threshold, OKS-based AP (COCO keypoints). Multi-person: top-down (detector + single-person pose; HRNet, ViTPose) vs bottom-up (OpenPose part affinity fields). Left/right ambiguity; flip testing.

## 3.3 Multi-object tracking
Tracking-by-detection (SORT): Kalman constant-velocity predict → cost matrix (distance or 1 − IoU, + appearance in DeepSORT) → Hungarian assignment with gating → update / birth / deletion (`max_missed`), confirm after N hits. ByteTrack also associates low-score detections. Metrics: MOTA = 1 − (FN + FP + IDSW)/GT; ID switches; IDF1; HOTA. Notebook 47: slow objects (1.2/frame) — the motion model adds nothing (MOTA 0.84 either way); fast objects (2.5/frame) — Kalman + Hungarian 0.776 vs 0.655, ID switches 40 vs 89; with 30% misses, keeping tracks alive longer (`max_missed` 5) helped the Kalman tracker most (0.464 → 0.555).

## 3.4 Depth
Stereo: rectify → disparity search along rows (SAD block matching; SGM adds smoothness; learned cost volumes) → $Z = fB/d$; depth error ∝ $Z^2/(fB)$ (1 px at d = 4 → 5 m error; at d = 16 → 0.25 m). Failure cases: occlusions (7.1% of pixels), textureless regions, depth edges (window straddles depths: 14–20% bad pixels near edges vs ~0% elsewhere). Report coverage *and* accuracy (OpenCV StereoBM: 75% coverage, 1.1% bad; ours: 100%, 1.8%). Monocular: learned cues (perspective, ground contact, known sizes), scale-ambiguous → relative depth (MiDaS, Depth Anything); metrics abs-rel, δ < 1.25 (ours 0.018, 98.5% vs a row-wise baseline 0.047, 96.4%; on boxes 0.284 vs 1.378).

## 3.5 Camera geometry and point clouds
$\mathbf x \sim K[R|\mathbf t]\mathbf X$; intrinsics ($f_x, f_y, c_x, c_y$, distortion) from calibration; extrinsics = pose. Epipolar geometry: fundamental/essential matrix; triangulation by DLT + SVD (matched `cv2.triangulatePoints`; 3-D error 3.9 / 8.4 / 14.8 cm at 3–5 / 5–7 / 7–9 m with 0.5 px noise). Structure from motion / SLAM: features → matching → RANSAC pose → triangulation → bundle adjustment. Point clouds: PointNet (shared per-point MLP + max-pool → permutation invariant: 99.4% vs 46.8% for an order-dependent MLP), PointNet++ (local groups), point transformers, voxel/BEV methods for LiDAR. NeRF / Gaussian splatting for novel-view synthesis.

## 3.6 Video
Per-frame 2-D CNN + temporal averaging can't see motion direction (32.7% on six motion classes: right/down never recognised); 3-D convolutions (C3D, I3D, (2+1)D) 100%; optical-flow features (Farnebäck: mean dx, dy, divergence) + logistic regression 80.7%. Two-stream networks (RGB + flow), SlowFast, video transformers (TimeSformer, ViViT, VideoMAE). Tasks: action recognition, temporal localisation, video object segmentation, tracking.

---

# PART 4 — RAPID-FIRE QUESTIONS

**Why do very deep plain nets train worse?** Optimisation: gradients vanish/explode through many Jacobians; residual identity paths fix it.

**What does a residual block compute?** $\mathrm{ReLU}(x + F(x))$; $F$ = two 3×3 convs (basic) or 1×1–3×3–1×1 (bottleneck); 1×1 projection when shapes change.

**How does a ViT tokenise an image?** Non-overlapping $P\times P$ patches → linear projection (= stride-$P$ conv) + [CLS] + position embeddings.

**Why do ViTs need more data than CNNs?** No built-in locality/translation equivariance; they must learn it.

**Linear probe vs fine-tuning?** Probe: frozen features + new head (cheap, robust with few labels). Fine-tune: update the backbone with a smaller learning rate than the head.

**How does Grad-CAM work?** Weight the last conv feature maps by the spatially averaged gradient of the class score, sum, ReLU, upsample.

**What is shortcut learning, and how do you catch it?** The model uses a spurious cue correlated with labels; test with the cue broken and inspect attribution maps.

**IoU vs GIoU?** IoU = overlap/union (0 for all disjoint boxes); GIoU subtracts the empty share of the enclosing box, so it still gives a gradient.

**Why NMS?** Dense detectors fire several times per object; duplicates are false positives.

**mAP@0.5 vs COCO mAP?** COCO averages AP over IoU 0.50–0.95; it rewards precise boxes and is much lower.

**What are anchors? Why anchor-free?** Reference boxes per location; anchor-free (CenterNet, FCOS) avoids anchor hyperparameters and matching.

**Focal loss?** $-(1-p_t)^\gamma \log p_t$: down-weights easy (mostly background) examples in dense detection.

**Why does U-Net have skip connections?** To restore fine spatial detail lost by downsampling; boundaries improve.

**Semantic vs instance vs panoptic?** Class per pixel / mask per object / both (stuff + things).

**Why not count objects with connected components?** Touching objects of the same class merge.

**What is CTC?** A loss summing over all alignments of a label to a longer sequence with blanks; no per-character positions needed.

**Why heatmaps for keypoints?** Fully convolutional (generalise across positions), dense supervision, uncertainty.

**What does the Kalman filter add to tracking?** Prediction of where each object should be, velocity through misses, uncertainty for gating.

**Stereo depth formula and its error?** $Z = fB/d$; $\delta Z \approx Z^2 \delta d / (fB)$.

**Why is monocular depth scale-ambiguous?** Scaling the scene and its distance together gives the same image.

**Why is PointNet permutation-invariant?** Shared per-point MLP + symmetric max-pool.

**Why can't per-frame models classify motion direction?** Averaging appearance over time discards order; use 3-D convs, flow, or temporal attention.
