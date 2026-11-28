# SIGNAL AND IMAGE PROCESSING — SAMPLING, FOURIER, FILTERS, WAVELETS, KALMAN, IMAGE FILTERING, FEATURES, RESTORATION AND COMPRESSION

Interview-track companion to notebooks 43–44. Dense on purpose: learn each topic in its notebook, then revise here. Numbers quoted from the notebooks come from small CPU experiments on synthetic signals and the standard scikit-image test images.

| Part | Topic | Notebook |
|---|---|---|
| 1 | Digital signal processing | 43 |
| 2 | Digital image processing | 44 |
| 3 | Rapid-fire questions | — |

<!-- toc -->
**Contents**

- [PART 0 — CHEAT SHEET](#part-0--cheat-sheet)
- [PART 1 — DIGITAL SIGNAL PROCESSING](#part-1--digital-signal-processing)
  - [1.1 Sampling, aliasing and quantisation](#11-sampling-aliasing-and-quantisation)
  - [1.2 Convolution and LTI systems](#12-convolution-and-lti-systems)
  - [1.3 DFT and FFT](#13-dft-and-fft)
  - [1.4 Windowing and leakage](#14-windowing-and-leakage)
  - [1.5 Filters, z-transform, poles and zeros](#15-filters-z-transform-poles-and-zeros)
  - [1.6 STFT and spectrograms](#16-stft-and-spectrograms)
  - [1.7 Correlation and matched filtering](#17-correlation-and-matched-filtering)
  - [1.8 Resampling](#18-resampling)
  - [1.9 Wavelets](#19-wavelets)
  - [1.10 Wiener and Kalman filtering](#110-wiener-and-kalman-filtering)
- [PART 2 — DIGITAL IMAGE PROCESSING](#part-2--digital-image-processing)
  - [2.1 Images and colour spaces](#21-images-and-colour-spaces)
  - [2.2 Point operations and histograms](#22-point-operations-and-histograms)
  - [2.3 Spatial filtering](#23-spatial-filtering)
  - [2.4 Edges](#24-edges)
  - [2.5 Frequency domain](#25-frequency-domain)
  - [2.6 Segmentation by thresholding, morphology, components](#26-segmentation-by-thresholding-morphology-components)
  - [2.7 Geometry and interpolation](#27-geometry-and-interpolation)
  - [2.8 Features and matching](#28-features-and-matching)
  - [2.9 Hough transform](#29-hough-transform)
  - [2.10 Restoration](#210-restoration)
  - [2.11 Compression](#211-compression)
  - [2.12 Pyramids and scale space](#212-pyramids-and-scale-space)
- [PART 3 — RAPID-FIRE QUESTIONS](#part-3--rapid-fire-questions)
<!-- /toc -->

---

# PART 0 — CHEAT SHEET

| Concept | One line |
|---|---|
| Nyquist | sample at $f_s > 2 f_{max}$; above $f_s/2$ a tone aliases to $\lvert f - k f_s\rvert$ |
| Quantisation | SQNR ≈ $6.02\,b + 1.76$ dB for a full-scale sine |
| LTI system | fully described by its impulse response; output = convolution |
| Convolution theorem | convolution in time = multiplication in frequency; FFT makes it $O(N\log N)$ |
| DFT resolution | $\Delta f = f_s/N = 1/\text{duration}$; zero-padding interpolates, doesn't resolve |
| Windowing | taper before the FFT to cut leakage (Hann default) |
| FIR vs IIR | FIR: stable, linear phase, many taps; IIR: few coefficients, stable iff poles inside the unit circle |
| Zero phase | `filtfilt` (forward + backward) offline |
| STFT | windowed FFTs over time; window length sets the time–frequency trade-off |
| Matched filter | correlate with the known pulse; optimal linear detector in white noise |
| Wavelets | localised in time and frequency; shrinkage denoises while keeping edges |
| Wiener | $G = S/(S+N)$; MSE-optimal linear filter given spectra |
| Kalman | predict ($F, Q$) / update ($K = PH^\top(HPH^\top+R)^{-1}$); optimal for linear-Gaussian systems |
| Colour | YCbCr: eye resolves luma detail far better than chroma → chroma subsampling |
| Equalisation | map levels through the CDF; CLAHE = tiled, clipped, blended |
| Filters | Gaussian (separable) for Gaussian noise; median for impulse noise; bilateral keeps edges |
| Canny | smooth → Sobel → non-maximum suppression → hysteresis |
| Otsu | threshold maximising between-class variance |
| Morphology | erosion, dilation; opening removes specks, closing fills gaps |
| Features | Harris ($\det M - k\,\mathrm{tr}^2 M$), HOG, SIFT + ratio test + RANSAC |
| Hough | each edge pixel votes for all lines $\rho = x\cos\theta + y\sin\theta$ through it |
| Deblurring | Wiener deconvolution $H^*/(\lvert H\rvert^2 + K)$, not $G/H$ |
| JPEG | YCbCr → 8×8 DCT → perceptual quantisation → entropy coding |

---

# PART 1 — DIGITAL SIGNAL PROCESSING

## 1.1 Sampling, aliasing and quantisation
Sampling at $f_s$ represents frequencies up to the **Nyquist frequency** $f_s/2$ (Nyquist–Shannon: a band-limited signal with $f_{max} < f_s/2$ is exactly recoverable). A component at $f > f_s/2$ appears at $|f - k f_s|$ — indistinguishable from a real tone (notebook 43: 3, 7 and 13 Hz all read as 3 Hz at $f_s$ = 10 Hz). Prevent with an analogue anti-aliasing filter before the ADC, or a digital low-pass before decimation. Quantisation to $b$ bits adds noise with SQNR ≈ $6.02b + 1.76$ dB (measured 98.1 dB at 16 bits); dither trades distortion for noise at low levels.

## 1.2 Convolution and LTI systems
Linear + time-invariant ⇒ $y = x * h$ with $h$ the impulse response. Convolution theorem: $\mathcal F\{x*h\} = XH$, so long convolutions are done by FFT ($O(N\log N)$; 100,000-sample signals: ~2 s direct vs ~16 ms by FFT in the notebook). Circular vs linear convolution: pad to $\ge N_x + N_h - 1$ to avoid wrap-around. Overlap-add/overlap-save stream long signals through FFT filters.

## 1.3 DFT and FFT
$X[k] = \sum_n x[n]e^{-2\pi i kn/N}$; magnitude = amplitude, angle = phase; real signals have conjugate-symmetric spectra (`rfft`). Cooley–Tukey recursion splits into even/odd halves: $O(N\log N)$. Resolution $1/T$: only a longer record separates close tones (0.5 s couldn't separate 100 and 101.5 Hz; 2 s could). Amplitude scaling: $2|X[k]|/N$ for a sine.

## 1.4 Windowing and leakage
A non-integer number of cycles in the frame leaks energy into all bins (rectangular window sidelobes fall slowly). Hann/Hamming/Blackman windows cut leakage by tens of dB at the cost of a wider main lobe; in the notebook the rectangular window's leakage hid a tone 60 dB below a strong one, Hann and Blackman revealed it. Welch's method averages windowed, overlapping segments for a low-variance power-spectrum estimate.

## 1.5 Filters, z-transform, poles and zeros
Difference equation $y[n] = \sum b_k x[n-k] - \sum_{k\ge1} a_k y[n-k]$; transfer function $H(z) = B(z)/A(z)$; frequency response on $z = e^{i\omega}$. **Zeros** null frequencies, **poles** boost them; stable iff all poles satisfy $|p| < 1$ (pole at 1.05 → impulse response grows). FIR design: windowed sinc (matches `firwin`), Parks–McClellan (equiripple); sharper transitions need more taps; linear-phase delay $(M-1)/2$. IIR: Butterworth (maximally flat), Chebyshev (ripple for sharpness), elliptic (sharpest); implement as second-order sections. Causal filters delay (28 ms in the notebook's example); `filtfilt` gives zero phase and squared magnitude response. Notch filters remove one frequency (mains hum).

## 1.6 STFT and spectrograms
Frames of length $L$ hopped by $H$, windowed, FFT'd; magnitude (often in dB, often on a mel scale for audio) is the spectrogram. Time resolution ~$L/f_s$, frequency resolution ~$f_s/L$ (64 samples at 8 kHz: 8 ms, 125 Hz; 1024: 128 ms, 7.8 Hz). Invertible with overlap-add when the window satisfies the COLA condition; phase reconstruction (Griffin–Lim) when only magnitude is kept.

## 1.7 Correlation and matched filtering
Cross-correlation finds delays; the matched filter (correlate with the known template) maximises output SNR in white noise, with processing gain growing with pulse energy — the notebook detects three chirps at −7.3 dB per-sample SNR. Autocorrelation estimates periods (pitch, heart rate). Normalised cross-correlation for template matching under gain changes.

## 1.8 Resampling
Decimation by $M$: low-pass at $f_s/2M$ then keep every $M$-th sample (naive subsampling created a fake 900 Hz tone). Interpolation by $L$: insert zeros, low-pass to remove images. Rational $L/M$ with polyphase filters (`resample_poly`). Same principle in images (anti-aliased resize) and CNNs (blur-pool).

## 1.9 Wavelets
Scaled, shifted short waves; DWT = repeated low-pass/high-pass split with downsampling, $O(N)$; perfect reconstruction with orthogonal (Haar, Daubechies) or biorthogonal filters. Denoising by shrinkage: threshold detail coefficients (universal threshold $\sigma\sqrt{2\ln N}$, $\sigma$ = median absolute finest detail / 0.6745). Choose the wavelet to match the features: Haar kept steps best; db4 was best on smooth parts but rang at jumps (fix: cycle spinning / stationary wavelet transform). Uses: JPEG 2000, ECG/EEG, transient detection.

## 1.10 Wiener and Kalman filtering
Wiener: $G(f) = S(f)/(S(f)+N(f))$, MSE-optimal LTI estimator given signal and noise spectra (matched the best hand-picked cut-off in the notebook). Kalman: recursive Bayesian estimator for $x_{t+1} = Fx_t + w$, $z_t = Hx_t + v$ with Gaussian $w \sim (0,Q)$, $v \sim (0,R)$; predict then update with gain $K$; estimates unmeasured states (velocity from positions). $Q$ too small → lags manoeuvres; too large → follows noise. Offline: RTS smoother. Non-linear: EKF, UKF, particle filters.

---

# PART 2 — DIGITAL IMAGE PROCESSING

## 2.1 Images and colour spaces
Arrays indexed (row, column), origin top-left, $y$ down (OpenCV point lists use $(x, y)$). Luma $Y = 0.299R + 0.587G + 0.114B$ (Rec. 601; Rec. 709 uses 0.2126/0.7152/0.0722). HSV separates hue from brightness (colour selection); YCbCr separates luma from chroma — 4× chroma subsampling cost 35.9 dB PSNR, the same on luma 25.2 dB. Lab is approximately perceptually uniform (colour differences).

## 2.2 Point operations and histograms
Brightness, contrast, gamma $x^\gamma$ ($\gamma<1$ brightens shadows). Histogram equalisation maps through the CDF (full range, but amplifies noise in flat regions); CLAHE equalises tiles with clipped histograms and bilinear blending — natural-looking local contrast. Histogram matching maps one image's distribution onto another's.

## 2.3 Spatial filtering
Correlation with a kernel (CNNs' "convolution"); border modes matter. Gaussian: smooth in space and frequency, separable ($k^2 \to 2k$ per pixel: 249 ms vs 6.5 ms for σ = 4). Box: cheap (integral images), but sidelobes. Median: non-linear, removes salt-and-pepper (29.8 dB vs ~24 dB for linear filters). Bilateral: weights by spatial distance and intensity difference — edge-preserving (best edge-region PSNR on Gaussian noise). Unsharp masking: $x + \lambda(x - \text{blur}(x))$.

## 2.4 Edges
Gradient via Sobel/Scharr/Prewitt; magnitude and orientation. LoG / difference of Gaussians: zero crossings = edges, extrema = blobs. Canny: Gaussian smoothing, gradients, non-maximum suppression along the gradient, double-threshold hysteresis; σ trades noise rejection against detail (at heavy noise, σ = 1 gave precision 0.07, σ = 4 gave 1.00). Evaluate against ground-truth boundaries with a distance tolerance.

## 2.5 Frequency domain
2-D DFT: centre = low frequencies (after `fftshift`); orientation of a grating ↔ direction of its spectral peak. Periodic noise = isolated spikes → notch filter (19.8 → 31.3 dB; blur only reached 24.7). Ideal (brick-wall) masks ring (sinc in space); use Gaussian/Butterworth masks. Phase carries most structural information.

## 2.6 Segmentation by thresholding, morphology, components
Otsu maximises between-class variance $\omega_0\omega_1(\mu_0-\mu_1)^2$; fails under uneven illumination (use local thresholds or flatten the background). Morphology: erosion/dilation, opening/closing, top-hat, skeletonisation; structuring element sets the scale. Connected-component labelling (4- vs 8-connectivity), then `regionprops`. Watershed floods the gradient from markers to split touching objects. Check region sizes, not just counts — a global Otsu threshold gave the right count of 24 coins with one region several coins large.

## 2.7 Geometry and interpolation
Inverse mapping (output → input) + interpolation: nearest (labels, masks), bilinear (default), bicubic (sharper). Chained resampling accumulates error — compose transforms (12 × 30° rotations: bilinear 25.6 dB, nearest 27.8, bicubic 30.4). Downscaling without low-pass causes moiré/aliasing. Affine (6 DOF) vs homography (8 DOF, planar scenes / camera rotation).

## 2.8 Features and matching
Harris: structure tensor $M$; $R = \det M - k(\mathrm{tr} M)^2$; Shi–Tomasi uses $\min(\lambda_1,\lambda_2)$. HOG: cell-wise orientation histograms with block normalisation (+ linear SVM: Dalal–Triggs pedestrian detector). SIFT: DoG scale-space extrema, orientation assignment, 128-D descriptor; scale- and rotation-invariant. ORB: fast binary alternative. Matching: nearest neighbour + Lowe's ratio test (< 0.75) + RANSAC model fitting (notebook: 222 inliers; rotation 25.0°, scale 0.700 recovered exactly). Learned successors: SuperPoint, LoFTR, DINO features.

## 2.9 Hough transform
Vote in parameter space ($\rho, \theta$ for lines; centre + radius for circles); peaks are shapes. Robust to gaps and clutter; resolution and threshold choices matter (a rasterised slanted line's votes spread across cells). Alternatives for model fitting with outliers: RANSAC.

## 2.10 Restoration
Noise models: Gaussian, Poisson (shot), impulse. Denoisers: Gaussian/median/bilateral, TV (Rudin–Osher–Fatemi), non-local means (best in the notebook: 28.9 dB, SSIM 0.754), wavelet shrinkage, BM3D, learned (DnCNN, diffusion). Deblurring: $g = h*f + n$; inverse filter explodes (7.3 dB); Wiener deconvolution with $K$ ≈ noise-to-signal (27.4 dB at $K$ = 0.01); Richardson–Lucy for Poisson noise, needs early stopping; blind deconvolution estimates $h$. Metrics: PSNR, SSIM (structure), and perceptual metrics (LPIPS).

## 2.11 Compression
JPEG: YCbCr + chroma subsampling, 8×8 DCT (energy compaction: ~99% of energy in the 4 lowest coefficients per block on average), quantisation table scaled by quality (the only lossy step), zig-zag + run-length + Huffman. Our DCT-and-quantise matched Pillow's PSNR at qualities 90/50/10 (40.4/32.6/28.4 dB) — the file-size savings come from entropy coding the zeros. Blocking artefacts at low quality. JPEG 2000 (wavelets), WebP/AVIF (intra prediction), learned codecs.

## 2.12 Pyramids and scale space
Gaussian pyramid: blur + downsample. Laplacian pyramid: band-pass differences + coarsest level; exact reconstruction; sparse (70–77% of coefficients < 0.02); used for blending, compression, multi-scale enhancement. Scale space (σ continuum) underlies SIFT; CNN feature pyramids (FPN) are the learned analogue.

---

# PART 3 — RAPID-FIRE QUESTIONS

**Why low-pass before downsampling?** Components above the new Nyquist frequency alias into false low frequencies and can't be separated afterwards.

**Does zero-padding improve frequency resolution?** No — it interpolates the spectrum; resolution is set by the observation length.

**Why window before an FFT?** To reduce spectral leakage from the discontinuity at the frame edges.

**FIR or IIR?** FIR when you need linear phase or guaranteed stability; IIR when you need a sharp response cheaply and can accept non-linear phase (or use filtfilt offline).

**When is an IIR filter unstable?** When any pole lies on or outside the unit circle.

**What does the STFT window length control?** The time–frequency trade-off: longer = finer frequency, coarser time.

**What is a matched filter?** Correlation with the known signal; maximises SNR at its output for white noise.

**Why wavelets over Fourier for transients?** Wavelets are localised in time, so a brief event affects few coefficients.

**What does the Kalman gain do?** Weights the measurement against the prediction according to their uncertainties ($P$ vs $R$).

**Why is the Gaussian filter separable and why does it matter?** $e^{-(x^2+y^2)/2\sigma^2} = e^{-x^2/2\sigma^2}e^{-y^2/2\sigma^2}$; a $k\times k$ filter becomes two 1-D passes ($O(k)$ instead of $O(k^2)$).

**Median vs Gaussian filter?** Median for impulse (salt-and-pepper) noise and edge preservation; Gaussian for Gaussian noise.

**Steps of Canny?** Smooth, gradient, non-maximum suppression, hysteresis thresholding.

**What does Otsu maximise?** Between-class variance of the two intensity classes.

**Opening vs closing?** Opening (erode → dilate) removes small bright objects; closing (dilate → erode) fills small holes.

**Why is SIFT scale-invariant?** Keypoints are detected as extrema across a scale space and described relative to their scale and orientation.

**Why RANSAC?** To fit a model when many correspondences are outliers: fit to random minimal subsets, keep the model with most inliers.

**Why not invert a blur by dividing by $H$?** $H$ is near zero at high frequencies, so noise is amplified enormously; regularise (Wiener).

**Where does JPEG lose information?** Only in quantisation of the DCT coefficients (and chroma subsampling).

**Nearest-neighbour interpolation — when is it right?** For label maps and masks, where averaging classes would be meaningless.
