# CS336 Assignment 3 — Written Answers

## 2.1 Problem (chinchilla_isoflops): IsoFLOPs scaling laws

**(a)**

![compute_optimal_model.png](assets/compute_optimal_model.png)

By fitting linear function into minima of constant compute sweeps my optimal model sizes are:

- 9.114e+10 params for 1e23 FLOPs
- 2.981e+11 params for 1e24 FLOPs

**(b)**

![compute_optimal_data.png](assets/compute_optimal_data.png)

By approximating D ≈ C / 6N and fitting a linear function I received:

- 1.829e+11 tokens for 1e23 FLOPs
- 5.592e+11 tokens for 1e24 FLOPs

## 3 Problem (scaling_laws): Constructing scaling laws

Self-study setup: 3 A100-80GB hours for experiments, 12 for the final run. Recipe: DeepSeek-style (L11 p30), standard
parametrization, warmup-cosine.

### 3.0 Ground rules

- [x] What counts against the 3 h budget
  - Training-loop time only, as timed by `run.py` (excludes startup, data copy, compile)
  - Every run counts, including smoke tests and failed runs
  - Timed-out runs count their full `max_runtime_seconds`
  - Modal cost tracked separately
- [x] Compute definition
  - C = 6·N·D, N = non-embedding params = 12·n_layer·d_model², D = training tokens
- [x] Sweep axis
  - IsoFLOP sweeps at equal C, not equal wall-clock
  - Hardware efficiency handled once, at final-model scale (3.6)

### 3.1 Fixed choices

- [x] Model shape rule: one family scaled by d_model
  - d_model: multiple of 64, min 256
  - n_layer = d_model / 64 (aspect ratio 64)
  - head_dim = 64, n_heads = d_model / 64
  - d_ff = 8/3 · d_model, rounded to a multiple of 64
- [x] Hyperparameters kept at handout defaults (only peak LR and batch size are swept, 3.3)
  - AdamW β1 0.9, β2 0.95, eps 1e-8, weight decay 0.01, grad clip 1.0
  - Warmup 5%, cosine to 10% of peak
  - bf16, untied embeddings, no attention bias, rope_theta 1e6

### 3.2 Time → compute

- [x] Throughput vs model size (and batch size): C-rate = 6·N·D / training_seconds

| Run                  | d_model | Batch | Train s | C-rate (C/s) | MFU   |
|----------------------|---------|-------|---------|--------------|-------|
| throughput-d256-b128 | 256     | 128   | 177.3   | 1.32e13      | 0.152 |
| throughput-d384-b128 | 384     | 128   | 151.7   | 2.57e13      | 0.178 |
| throughput-d512-b64  | 512     | 64    | 130.1   | 3.92e13      | 0.208 |
| throughput-d512-b128 | 512     | 128   | 121.1   | 4.21e13      | 0.223 |
| throughput-d512-b256 | 512     | 256   | 115.7   | 4.39e13      | 0.233 |
| throughput-d768-b128 | 768     | 128   | 94.5    | 6.89e13      | 0.285 |
| throughput-d1024-b64 | 1024    | 64    | 81.4    | 8.85e13      | 0.330 |

### 3.3 LR and batch size

- [x] Approach: own power laws LR_opt(C) and B_opt(C), DeepSeek-style (L11 p20–21)
  - Budgets C₁ = 1.07e15 (d256), C₂ = 3.39e15 (d320), C₃ = 1.07e16 (d384); D = C / (6·N)
  - Per budget: bracket the best batch at LR 8e-3, then LR ×½ and ×2 at that batch (C₃: batch only)
  - Revised after the batch check: batch matters far more than expected (L9 p39, L11 p36)
  - Best per budget = lowest-loss run (noise not measured; all seeds 0)
  - C₃ LR not bracketed (best at the largest LR tried); 1.6e-2 used as a lower bound, so the LR slope is likely
    underestimated
- [x] Best LR vs C (power-law fit): LR_opt ∝ C^0.30 (log10 coef −6.574, R² 0.75); C₃ point is a lower bound
- [x] Best batch vs C (power-law fit): B_opt ∝ C^0.60 (log10 coef −7.749, R² 0.75)
  - Best per budget: C₁ b16 / LR 8e-3, C₂ b64 / 1.6e-2, C₃ b64 / 1.6e-2; low-high-high pattern, a line fits it poorly
  - DeepSeek for comparison (L11 p21): batch C^0.33, LR C^−0.125
  - Plain extrapolation to the final run gives batch ~2,300 (exceeds memory) and LR ~0.1 (likely unstable), so both are
    capped in 3.6

![LR and batch laws](assets/a3_lr_batch_laws.png)

Sweep results (final val loss):

| C       | d   | Batch | LR 4e-3 | LR 8e-3 | LR 1.6e-2 | LR 3.2e-2 |
|---------|-----|-------|---------|---------|-----------|-----------|
| 1.07e15 | 256 | 8     |         | 4.320   |           |           |
| 1.07e15 | 256 | 16    | 4.418   | 4.280   | 4.322     |           |
| 1.07e15 | 256 | 32    |         | 4.315   |           |           |
| 1.07e15 | 256 | 64    |         | 4.338   |           |           |
| 1.07e15 | 256 | 128   | 4.815   | 4.614   | 4.633     | 4.694     |
| 1.07e15 | 256 | 256   |         | 5.107   |           |           |
| 3.39e15 | 320 | 32    |         | 4.078   |           |           |
| 3.39e15 | 320 | 64    | 4.190   | 4.071   | 4.069     |           |
| 3.39e15 | 320 | 128   | 4.352   | 4.190   | 4.199     | 4.256     |
| 1.07e16 | 384 | 32    |         | 3.899   |           |           |
| 1.07e16 | 384 | 64    | 3.962   | 3.883   | 3.840     |           |
| 1.07e16 | 384 | 128   |         | 3.905   |           |           |

(C₁ at batch 128 also: LR 5e-4 → 6.167, 1e-3 → 5.611, 2e-3 → 5.120)

### 3.4 IsoFLOPs

- [x] Budgets and model sizes per budget: C₂, C₃ (½-decade apart, as in 3.3) and C₄ = 3.39e16
  - C₂, C₃: measured best LR / batch (1.6e-2, 64); C₄: from the 3.3 fits (LR 0.0254, batch 128)
  - The 3.3 best runs (★) double as IsoFLOP points
- [x] N_opt(C), D_opt(C): minimum per budget = vertex of a parabola in log10 N (Chinchilla method, as in 2.1); D = C / (
  6·N)
  - N_opt ∝ C^0.514 (log10 coef −1.325, R² 0.966)
  - D_opt ∝ C^0.486 (log10 coef 0.547, R² 0.962)
  - Vertices: C 3.39e15 → N 4.2M, D 134M (32 tok/param); 1.07e16 → 9.3M, 193M (21); 3.39e16 → 13.8M, 409M (30)
  - The 3.39e15 vertex is shaky: flat left side (d256 ≈ d320), so the parabola dips below both points
  - For comparison, lowest-run minima give N_opt ∝ C^0.438 (R² 0.998)

| C       | d   | N (M) | D (M) | Tokens/param | Final val loss |
|---------|-----|-------|-------|--------------|----------------|
| 3.39e15 | 256 | 3.1   | 179.5 | 57           | 4.071          |
| 3.39e15 | 320 | 6.1   | 91.9  | 15           | 4.069 ★        |
| 3.39e15 | 384 | 10.6  | 53.2  | 5            | 4.312          |
| 3.39e15 | 448 | 16.9  | 33.5  | 2            | 4.608          |
| 1.07e16 | 320 | 6.1   | 290.7 | 47           | 3.866          |
| 1.07e16 | 384 | 10.6  | 168.2 | 16           | 3.840 ★        |
| 1.07e16 | 448 | 16.9  | 105.9 | 6            | 3.907          |
| 1.07e16 | 512 | 25.2  | 70.9  | 3            | 4.095          |
| 3.39e16 | 384 | 10.6  | 531.9 | 50           | 3.660          |
| 3.39e16 | 448 | 16.9  | 335.0 | 20           | 3.653          |
| 3.39e16 | 512 | 25.2  | 224.4 | 9            | 3.734          |

![IsoFLOP curves](assets/a3_isoflop_curves.png)

### 3.5 Loss prediction

- [x] L_opt(C): through the parabola-vertex losses (4.041, 3.824, 3.643)
  - No floor: L ∝ C^−0.045 (R² 0.999)
  - With floor (L9 p14, p43): L = 2.736 + 1.100·(C / 1e16)^−0.158 (3 parameters from 3 points: exact fit, so E is
    uncertain)

![Scaling laws with the final run](assets/a3_scaling_laws_prediction.png)

### 3.6 Final run

- [x] Throughput at the final size (d896): batch 64 → 41.5 GiB, 7.39e13 C/s; batch 96 → 61.5 GiB, 7.95e13 C/s (=
  interpolated 3.2 value)
- [x] C_target for 12 h: solved together with N, since C_target depends on the model's speed
  - C_target = 12 h × 0.90 (safety) × 0.92 (in-timer data loading, checkpoints) × C-rate(N), with N = N_opt(C_target)
  - → d896, C_target = 2.84e18
- [x] Config: d896 (14 layers, 14 heads, d_ff 2368), N 135M (≈191M with embeddings), D 3.51B, batch 92, peak LR 1.6e-2,
  n_evals 16, 74,496 steps, max_runtime 12 h
  - Checkpoint after every eval chunk, automatic retry on preemption
- [x] Predicted loss (recorded before the run): **3.19** with floor, **2.98** without
  - LR and batch are capped below the laws, so the actual loss is likely somewhat higher
- [ ] Actual loss: running (submitted 2026-12-02)

| Quantity at C = 2.84e18 | Scaling law | Final run                  |
|-------------------------|-------------|----------------------------|
| N (non-embedding)       | 143M        | 135M (nearest family size) |
| D (tokens)              | 3.31B       | 3.51B                      |
| Tokens / param          | 23          | 26                         |
| Batch (sequences)       | ~2,300      | 92 (memory cap)            |
| Peak LR                 | ~0.097      | 0.016 (LR cap)             |
| Loss                    | 2.98 / 3.19 | running                    |

### Budget ledger

| Phase                  | Planned h | Used h        |
|------------------------|-----------|---------------|
| 3.2 (incl. smoke test) |           | 0.25          |
| 3.3                    | 1.0       | 1.29          |
| 3.4                    | 1.4       | 1.36          |
| 3.6 checks (d896)      |           | 0.03          |
| Reserve                | 0.35      | (used by 3.3) |
| **Total experiments**  | **3.0**   | **2.93**      |
| Final                  | 12        | running       |
