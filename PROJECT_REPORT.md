# Báo cáo dự án: Adaptive-K Fuzzy Pooling

**Bối cảnh:** Mở rộng bài báo *"TSP_CMC_74033"* (DOI 10.32604/cmc.2025.074033, tạp chí *Computers, Materials & Continua*), phần **PHẦN 1 — ADAPTIVE K** trong mục Limitations của bài báo.

**Ngày tổng hợp:** 2026-08-06
**Codebase:** `c:\DACN\cnn_poolings`
**Môi trường chạy thật (GPU):** WSL2 Ubuntu-22.04, venv `~/venvs/fcm-pooling`, TensorFlow 2.21 (Keras 3), NVIDIA RTX 3050 Laptop 4GB, CUDA qua WSL2 passthrough.

---

## Mục lục

1. [Bài báo gốc](#1-bài-báo-gốc)
2. [Vấn đề được xác định](#2-vấn-đề-được-xác-định)
3. [Đề xuất PHẦN 1 — Adaptive K (đặc tả ban đầu)](#3-đề-xuất-phần-1--adaptive-k-đặc-tả-ban-đầu)
4. [Triển khai V1 — `AdaptiveKFzooling`](#4-triển-khai-v1--adaptivekfzooling)
5. [Hạ tầng thực nghiệm](#5-hạ-tầng-thực-nghiệm)
6. [Kết quả V1 và phát hiện vấn đề K bão hoà](#6-kết-quả-v1-và-phát-hiện-vấn-đề-k-bão-hoà)
7. [Điều tra nguyên nhân gốc rễ](#7-điều-tra-nguyên-nhân-gốc-rễ)
8. [Triển khai V2 — `AdaptiveKFzoolingV2`](#8-triển-khai-v2--adaptivekfzoolingv2)
9. [Soát lỗi code (code review)](#9-soát-lỗi-code-code-review)
10. [Kết quả cuối cùng V2](#10-kết-quả-cuối-cùng-v2)
11. [Tổng hợp so sánh toàn bộ các lần chạy](#11-tổng-hợp-so-sánh-toàn-bộ-các-lần-chạy)
12. [Kết luận và hạn chế còn tồn tại](#12-kết-luận-và-hạn-chế-còn-tồn-tại)
13. [Tham chiếu file / cách tái lập](#13-tham-chiếu-file--cách-tái-lập)

---

## 1. Bài báo gốc

**Nguồn:** `TSP_CMC_74033.pdf`, DOI `10.32604/cmc.2025.074033`, tạp chí CMC (Computers, Materials & Continua). Liên hệ tác giả: `kimjd@pusan.ac.kr` (Đại học Pusan).

### 1.1 Ý tưởng cốt lõi

Bài báo đề xuất một họ pooling layer dựa trên **Fuzzy C-Means (FCM)**, thay cho Max/Average pooling truyền thống. Mỗi cửa sổ pooling 2×2 được xử lý qua các bước:

1. **Eq. 3 — Khoảng cách:** với mỗi vị trí không gian, tính khoảng cách Euclid từ vector đặc trưng `x` tới `K` tâm cụm học được `c_k`:
   ```
   d_k = ||x - c_k||
   ```

2. **Eq. 4 — Membership FCM chuẩn:**
   ```
   u_k = [ Σ_l (d_k/d_l)^(2/(m-1)) ]^-1  =  d_k^-q / Σ_l d_l^-q,   q = 2/(m-1)
   ```
   với `m` là **fuzzifier**, bài báo cố định `m = 2.0` (⇒ `q = 2`).

3. **Eq. 5 — Số mũ Lp theo từng cụm** (tham số hoá qua sigmoid để giữ trong khoảng `[p_min, p_max]`):
   ```
   p_k = p_min + sigmoid(p_raw_k) · (p_max - p_min)
   ```

4. **Eq. 6 — Membership Averaging (Mavg):** số mũ pooling tại mỗi cửa sổ output là trung bình có trọng số của `p_k` theo membership đã pooling:
   ```
   p_map = Σ_k u_pooled_k · p_k
   ```

5. **Eq. 7 — Membership Maxing (Mmax):** chọn cụm có membership pooled lớn nhất, dùng `p_k` của cụm đó:
   ```
   k* = argmax_k(u_pooled_k);   p_map = p_{k*}
   ```

6. **Eq. 8 — Lp Pooling chuẩn hoá:** với `p_map` dùng chung cho mọi phần tử trong cửa sổ:
   ```
   pooled = mean(|x|^p_map)  trên cửa sổ
   output = pooled^(1/p_map)
   ```

7. **Section 3.5:** sau pooling, áp dụng Batch-Normalization-style rescaling để ổn định huấn luyện.

### 1.2 Quy ước siêu tham số của bài báo (Section 4.1)

| Tham số | Giá trị |
|---|---|
| K (số cụm) | **= số lớp của dataset** (CIFAR-10 → K=10, CIFAR-100 → K=100) |
| m (fuzzifier) | **2.0 cố định**, dùng chung mọi pooling layer |
| Optimizer | Adam, `lr = 4e-4` |
| LR schedule | `ReduceLROnPlateau(factor=0.1, patience=3, cooldown=4)` |
| Label smoothing | 0.25 |
| Epochs | 100 (không early-stopping) |
| Protocol đánh giá | *Repeated Hold-out with convergence filtering*: chạy nhiều split ngẫu nhiên độc lập tới khi đủ N run hội tụ (10 run cho Experiment 1, 5 cho Experiment 2), loại bỏ run phân kỳ (NaN loss hoặc val_acc cuối < 1.5×chance) |
| Split | 0.6 / 0.2 / 0.2 (train/val/test) |

### 1.3 Kết quả tốc độ được bài báo báo cáo (đo lại trong repo, LeNet-5)

`benchmark_speed_results.csv` (đo trong repo, khớp với con số bài báo trích dẫn 9.72ms/4.05ms):

| Batch | Mmax (ms) | Mavg (ms) | Chênh lệch |
|---|---|---|---|
| 1 | 9.80 | 9.89 | ~1.0× |
| 32 | 17.53 | 17.32 | ~1.0× |
| 128 | 30.54 | 30.30 | ~1.0× |

*(Ghi chú: con số 9.72ms vs 4.05ms — Mavg chậm gấp 2.4× Max — được trích trong đặc tả PHẦN 1 ban đầu là so sánh với **MaxPooling chuẩn**, không phải so Mavg với Mmax.)*

### 1.4 Hạn chế do chính tác giả nêu (Limitations)

> *"moderate sensitivity to hyperparameters such as the number of clusters K and the fuzzifier m... further work could explore adaptive or data-driven tuning schemes"*

Đây chính là điểm khởi đầu của dự án này.

---

## 2. Vấn đề được xác định

Ba điểm bất hợp lý trong quy ước `K = num_classes`, `m = 2.0` cố định:

| Bất hợp lý | Giải thích |
|---|---|
| **K không nên bằng số lớp** | K là số cụm trong không gian đặc trưng của một cửa sổ pooling 2×2 — không liên quan gì tới số lớp đầu ra. |
| **K không nên giống nhau ở mọi layer** | Layer nông (cạnh/màu) cần ít cụm; layer sâu (ngữ nghĩa phức tạp) cần nhiều cụm hơn. |
| **K cố định → chi phí tính toán cố định** | Độ phức tạp O(N·C·K); K thừa ở layer nông gây lãng phí. |

---

## 3. Đề xuất PHẦN 1 — Adaptive K (đặc tả ban đầu)

### 3.1 Ý tưởng: entropy làm "cảm biến độ khó"

Từ membership `u_{b,ij,k}` (Eq. 4) đã có sẵn, tính entropy Shannon miễn phí:

```
H(u_{b,ij}) = − Σ_k u_{b,ij,k} · log(u_{b,ij,k} + ε)     ∈ [0, log K_max]
```

| Giá trị H | Diễn giải | K cần |
|---|---|---|
| H ≈ 0 | Membership gần one-hot — vùng nền phẳng | K nhỏ |
| H ≈ log K_max | Membership gần đều — biên vật thể/texture | K lớn |

### 3.2 Công thức điều chỉnh K (mức layer)

```
H_layer = mean_{b,i,j} H(u_{b,ij})
K(t) = K_min + (K_max − K_min) · H_layer / log(K_max)
```

Với `K_min=2, K_max=10`.

### 3.3 Ba cạm bẫy kỹ thuật đã lường trước

1. **`round()` không có gradient** → dùng **soft mask** thay vì cắt cứng:
   ```
   mask_k = sigmoid((K(t) − offset − k) / T),  k = 0..K_max−1
   u ← normalize(u ⊙ mask)
   ```
   Nhiệt độ `T` được anneal từ 1.0 → 0.1 trong quá trình train (curriculum).

2. **Vẫn phải cấp phát K_max tâm cụm** — bộ nhớ tham số không giảm, chỉ giảm tính toán khi hard-gating lúc inference.

3. **Đóng băng K lúc inference** — đo `H_layer` trung bình trên tập train (kiểu BatchNorm running stats), chốt K cố định cho mỗi layer khi deploy: *"adaptive khi train, static khi deploy"*.

---

## 4. Triển khai V1 — `AdaptiveKFzooling`

**File:** [`cnn_poolings/pooling_layers/adaptive_k_pooling.py`](cnn_poolings/pooling_layers/adaptive_k_pooling.py)

### 4.1 Tham số layer

```python
AdaptiveKFzooling(
    k_min=2, k_max=10,
    pool_size=(2,2), strides=None, padding='VALID',
    p_min=1e-4, p_max=2e1, m=2.0,
    fzool_type='wavgf',       # 'wavgf' = Mavg (Eq.6), 'maxf' = Mmax (Eq.7)
    temperature=0.5,          # nhiệt độ soft-mask ban đầu
    mask_offset=0.5,          # sao cho Σmask_k ≈ K(t)
    ema_momentum=0.99,        # EMA của H_layer cho inference
)
```

### 4.2 Cơ chế nội bộ

- **`_memberships()`** — Eq. 3-4, dạng `d_k^-q / Σd_l^-q` với `q = 2/(m-1)`.
- **`_resolve_h_layer()`** — EMA kiểu BatchNorm: lúc train dùng batch statistic + cập nhật EMA; lúc inference dùng EMA (rơi về batch statistic nếu layer chưa từng train).
- **`_k_soft()`** — công thức tuyến tính `K_min + (K_max-K_min)·H/log(K_max)`, clip vào `[K_min, K_max]`.
- **`_soft_mask()`** — sigmoid gate, `mask_offset=0.5` đảm bảo `Σmask_k ≈ K(t)` đúng như bảng ví dụ trong đặc tả.
- **`freeze_k(k=None)`** — chốt K nguyên (Python int) từ EMA, cắt tensor tâm cụm/`p_raw` tại trace time → **compute thực sự giảm** ở inference. `unfreeze_k()` trả lại chế độ adaptive.

### 4.3 Callbacks đi kèm

**File:** [`cnn_poolings/callbacks.py`](cnn_poolings/callbacks.py)

| Hàm/Class | Vai trò |
|---|---|
| `TemperatureAnnealing` | Anneal `T` theo lịch mũ (`t_start → t_end`) trong suốt epoch. |
| `AdaptiveKMonitor` | Ghi log `H_layer, K(t), K_effective` mỗi epoch cho mọi layer adaptive-K trong model. |
| `initialize_centers_from_data()` | Khởi tạo tâm cụm theo dữ liệu thật (quantile/sample) thay vì `glorot_uniform` — xử lý lần lượt từng layer vì reseed layer i làm thay đổi phân phối input của layer i+1. |
| `freeze_adaptive_k()` | Gọi `freeze_k()` cho mọi layer, xoá cache `tf.function` để buộc re-trace theo graph đã đóng băng. |

### 4.4 Unit test

**File:** [`cnn_poolings/scripts/test_adaptive_k.py`](cnn_poolings/scripts/test_adaptive_k.py) — **15/15 test pass.**

Các test đáng chú ý:
- `test_gradient_flows_through_the_soft_mask` — chứng minh soft-mask cho gradient (`|dL/dK|` khác 0), trong khi `round()` cứng cho gradient **đúng bằng 0**.
- `test_freeze_k_matches_the_annealed_soft_gate` — output sau khi freeze khớp với soft path tại T→0 (sai số <1e-4).
- `test_frozen_matches_fzooling_baseline` — layer đã freeze tái tạo chính xác `Fzooling(K=k)` gốc của bài báo.
- `test_parameter_count_vs_baseline` — số tham số trainable **bằng đúng** `Fzooling(K_max)`.
- `test_data_center_init_unsaturates_the_sensor` — khởi tạo theo dữ liệu làm giảm entropy so với glorot (cơ chế hoạt động).

### 4.5 Wiring vào model builders

Thêm `pool_type='adaptivek'` vào `create_lenet5`, `create_mini_alexnet`, `create_alexnet`, `create_vgg16` (`cnn_poolings/models/*.py`), và tích hợp vào `evaluate_with_cv_metrics_using_splits()` trong `training.py` (tự động thêm `TemperatureAnnealing`, `AdaptiveKMonitor`, gọi `freeze_adaptive_k()` trước khi evaluate).

---

## 5. Hạ tầng thực nghiệm

### 5.1 Vấn đề GPU trên Windows

- Conda env gốc trên Windows (`fcm-pooling`, TF 2.12.1) **không có build CUDA** (`is_cuda_build: False`) — TensorFlow ≥2.11 bỏ hỗ trợ GPU native trên Windows.
- Thử `fcm-pooling-directml` (TF 2.10 + DirectML plugin) — thấy GPU nhưng hiệu năng không ổn định trên model nhỏ nhiều op.
- **Giải pháp cuối:** dùng **WSL2 Ubuntu-22.04**, venv có sẵn `~/venvs/fcm-pooling` với **TF 2.21, `cuda_build=True`**, GPU thật qua CUDA passthrough. Đây là env dùng cho **mọi thực nghiệm thật** trong dự án.
- Lưu ý: TF 2.21 đi kèm **Keras 3** — khác Keras 2 (`tf.keras` legacy trên Windows) nhưng toàn bộ code tương thích, xác nhận qua test suite chạy sạch trên cả 2 phiên bản.

### 5.2 Vấn đề WSL VM tự tắt (idle shutdown)

WSL2 tự tắt lightweight VM sau một khoảng rảnh không có phiên gắn vào (attached session) — giết chết tiến trình training đang chạy nền, kể cả khi launch qua cơ chế `run_in_background` của tool. Biểu hiện: job "hoàn tất" chỉ sau ~15 phút thay vì nhiều giờ, log file trống, `/tmp` (tmpfs) mất sạch dữ liệu sau restart VM.

**Giải pháp (2 lớp):**
1. `C:\Users\Hello\.wslconfig`:
   ```ini
   [wsl2]
   vmIdleTimeout=-1
   networkingMode=mirrored
   ```
2. Chạy job qua `setsid nohup ... &` để tiến trình tách hẳn khỏi phiên shell cha, độc lập với việc gắn/tháo session.

Đồng thời phát hiện: `/tmp` trong WSL là **tmpfs** (RAM-backed) — mọi output/log ghi vào đó sẽ mất khi VM restart. **Luôn ghi log/kết quả vào `/mnt/c/DACN` (ổ đĩa Windows thật)**, không dùng `/tmp`.

### 5.3 Bẫy path-mangling của Git Bash

Gọi `wsl -d Ubuntu-22.04 -- <lệnh>` trực tiếp (không bọc `bash -lc '...'`) khiến MSYS2/Git-Bash tự động dịch path kiểu `/mnt/c/DACN/...` thành `C:/Program Files/Git/mnt/c/DACN/...` (sai). **Luôn bọc lệnh WSL trong `bash -lc '...'`** (dấu nháy đơn) để tránh bị dịch path.

---

## 6. Kết quả V1 và phát hiện vấn đề K bão hoà

### 6.1 Quick demo (LeNet-5, CIFAR-10, 12 epoch, 8000 mẫu — smoke test)

`adaptive_k_summary.json`:

| Pooling | Accuracy |
|---|---|
| max | 42.95% |
| mavg K=10 | 42.65% |
| mavg K=2 | 42.50% |
| **adaptivek** | 42.45% |

K đóng băng: `[8, 10]` — **đã có dấu hiệu bão hoà gần K_max ngay ở lần chạy đầu tiên.**

### 6.2 Chẩn đoán ban đầu: khởi tạo `glorot_uniform`

`diagnose_adaptive_k.py`: tâm cụm khởi tạo `glorot_uniform` nằm trên "vỏ cầu" bán kính không liên quan gì tới cụm mây activation thật → mọi khoảng cách `d_k` gần bằng nhau → `r` (độ tản tương đối) nhỏ → membership gần đều → `H ≈ log K_max` **bất kể ảnh gì**.

Đo thực nghiệm (LeNet-5):

| Center init | r (conv1, C=6) | r (conv2, C=16) |
|---|---|---|
| glorot_uniform | 0.160 | 0.124 |
| **quantile (theo dữ liệu)** | **0.556** | **0.307–0.397** |

→ Thêm `initialize_centers_from_data()` (quantile/sample) vào callbacks.

### 6.3 Chạy đầy đủ 50 epoch: Mmax vs Mavg vs Adaptive-K (V1)

**Model:** Mini-AlexNet (3 tầng pooling, C=64/128/256) | **Dataset:** CIFAR-10 | **Seed:** 42

`three_pooling_50ep_accuracy.csv`:

| Pooling | Test Acc | Test F1 | Best Val | Train time | K |
|---|---|---|---|---|---|
| mmax | 76.63% | 76.73% | 77.89% | 1133.3s | 10 |
| **mavg** | **77.13%** | **77.20%** | 77.98% | 708.9s | 10 |
| adaptivek | 76.35% | 76.43% | **78.61%** | 747.0s | **[9, 10, 10]** |

**K trajectory cuối (`three_pooling_50ep_k_trajectory.csv`, epoch 50):**

| Stage | Kênh | K(t) cuối | K đóng băng |
|---|---|---|---|
| 1 | 64 | 9.08 | 9 |
| 2 | 128 | 9.90 | 10 |
| 3 | 256 | 9.79 | 10 |

**Kết luận lần chạy này:** dù đã có data-driven init, K **vẫn bão hoà gần K_max** ở cả 3 stage, dù có phân hoá nhẹ theo độ sâu (stage nông → K thấp hơn chút). Diễn biến không đơn điệu: K stage 1 giảm dần epoch 1→6 (9.20→8.98), tăng lại quanh lúc LR giảm (epoch 11), rồi mới ổn định — cho thấy động lực học phức tạp hơn một quá trình hội tụ đơn giản.

---

## 7. Điều tra nguyên nhân gốc rễ

Ba script chẩn đoán độc lập, mỗi script trả lời một câu hỏi cụ thể.

### 7.1 `diagnose_k_gain.py` — Độ nhạy cảm biến là tích `q·r`, không phải riêng `r`

**Suy luận giải tích:** với `u_k = d_k^-q/Σd_l^-q`, `d_k = d̄(1+δ_k)`, khai triển bậc hai:
```
log K_max − H ≈ (q·r)² / 2
```
Bài báo cố định `q = 2/(m-1) = 2` (tại m=2.0). Đo trên activation Mini-AlexNet thật:

| Stage | C | r | Gain `q·r` (q=2, bài báo) | H/log(K_max) |
|---|---|---|---|---|
| 1 | 64 | 0.469 | 0.94 | 0.839 |
| 2 | 128 | 0.388 | 0.78 | 0.913 |
| 3 | 256 | 0.363 | 0.73 | 0.924 |

**Sweep q** (giữ activation cố định, chỉ đổi q) — nâng q làm entropy tụt hẳn khỏi trần:

| q (m tương ứng) | K stage1 | K stage2 | K stage3 |
|---|---|---|---|
| 2.0 (m=2.0, bài báo) | 8.71 | 9.30 | 9.39 |
| 6.0 (m≈1.33) | 6.16 | 7.47 | 7.76 |
| 12.0 (m≈1.17) | 4.75 | 6.05 | 6.42 |

**Lưu ý quan trọng:** công thức bậc hai chỉ đúng khi `q·r` nhỏ. Tại q=24, công thức dự đoán sai lệch entropy tới hơn 1 bậc độ lớn (0.44 dự đoán vs 1.81 đo được) — **chỉ dùng để chẩn đoán điểm vận hành, không ngoại suy.**

**Kiểm tra "K theo độ sâu có phải ảo giác do số kênh":** đo `r·√C` qua 3 stage = [3.76, 4.39, 5.81] — **không hằng số** (nếu tuân theo luật `r ~ O(1/√C)` lý tưởng thì phải hằng số). Kết luận: xu hướng K tăng theo độ sâu **có thật nhưng bị nhiễu bởi hiệu ứng số kênh**, không phải hoàn toàn "ảo giác" như một giả thuyết trung gian đã nghi ngờ.

### 7.2 `diagnose_k_discrimination.py` — Entropy CÓ phân biệt được nội dung ảnh, nhưng lấy trung bình mức-layer xoá sạch tín hiệu

**Câu hỏi:** hạ m có thực sự tăng khả năng phân biệt, hay chỉ dịch H xuống đều?

**Tương quan hạng Spearman** giữa entropy mỗi vị trí và phương sai cục bộ trong cửa sổ pooling (cao ở biên vật thể/texture, thấp ở vùng phẳng):

| Stage | ρ (q=2) | ρ (q=6) | ρ (q=12) |
|---|---|---|---|
| 1 | 0.808 | 0.790 | 0.766 |
| 2 | 0.880 | 0.814 | 0.771 |
| 3 | 0.927 | 0.937 | 0.916 |

**ρ = 0.77–0.94 ở mọi cấu hình** — tín hiệu entropy là thật, không phải nhiễu.

**Dải K theo vị trí (p5→p95)** mở rộng đáng kể khi tăng q, ρ gần như không đổi → tăng q thực sự **mở rộng** cảm biến chứ không chỉ dịch chuyển:

| | q=2 (bài báo) | q=6 |
|---|---|---|
| Stage 1 | [7.19, 9.67], rộng 2.5 | [3.21, 8.42], rộng **5.2** |
| Stage 2 | [8.58, 9.85], rộng 1.3 | [5.75, 9.15], rộng **3.4** |
| Stage 3 | [8.89, 9.75], rộng 0.86 | [6.44, 8.84], rộng **2.4** |

**Phát hiện quyết định:** `H_layer` lấy trung bình trên ~10⁵–10⁶ vị trí (luật số lớn) nên gần như không đổi giữa các batch:

| Stage | std giữa các ảnh | std giữa các batch(32) | K(t) dao động |
|---|---|---|---|
| 1 | 0.169 | 0.0095 | **0.033 cụm** |
| 2 | 0.120 | 0.0165 | **0.057 cụm** |
| 3 | 0.105 | 0.0183 | **0.064 cụm** |

**Kết luận:** thiết kế mức-layer của mục 1.3 (đặc tả ban đầu) **về mặt cấu trúc không thể thích ứng theo ảnh** — dù cảm biến bên dưới hoạt động tốt. Cần chuyển sang mask **mức-vị-trí** (per-location) để khai thác tín hiệu đã đo được.

### 7.3 `diagnose_k_collapse.py` — Tại sao K bật lại lên trần sau khi train?

**Bối cảnh:** ngay cả sau khi thử mask mức-vị-trí, probe 1-epoch cho thấy stage 2-3 vẫn bão hoà (K→9.96, 9.99) dù chẩn đoán tĩnh (activation *chưa train*) dự đoán K≈7.5–7.8.

**Hai giả thuyết ban đầu và cách loại trừ:**
- *Center collapse* (tâm cụm co lại): **bị bác bỏ** — khoảng cách trung bình giữa các tâm **tăng** 20% qua 400 bước, không giảm.
- *Thiếu áp lực giảm K trong loss*: cũng không khớp hoàn toàn với dữ liệu.

**Nguyên nhân thật — activation drift:**

| Stage | r bước 0 | r bước 400 | Khoảng cách tâm cụm bước 0→400 |
|---|---|---|---|
| 1 | 0.470 | 0.295 (×0.63) | ×1.03 (tăng nhẹ) |
| 2 | 0.390 | 0.029 (×0.07) | ×1.10 (**tăng**) |
| 3 | 0.368 | 0.014 (×0.04) | ×1.20 (**tăng**) |

Tâm cụm không co lại — **activation trôi khỏi tâm cụm**. Conv/BatchNorm định cỡ lại phân phối đặc trưng mỗi bước; tâm cụm chỉ nhận gradient gián tiếp và yếu (qua `p_map`) nên không đuổi kịp. Khởi tạo theo dữ liệu chính xác ở bước 0, lỗi thời trong vòng ~50 bước.

**Fix:** chuẩn hoá activation (contrast normalization theo từng ảnh/kênh trên chiều không gian) **trước khi** đo khoảng cách tới tâm cụm — kỹ thuật này layer `MorphPooling` sẵn có trong repo đã dùng.

**Kiểm chứng đối chứng (400 bước, có/không chuẩn hoá):**

| Stage | r baseline (0→400) | r có chuẩn hoá (0→400) | Spread baseline | Spread có chuẩn hoá |
|---|---|---|---|---|
| 1 | 0.470→0.320 | 0.403→0.363 | 5.69→4.00 | 5.72→3.52 |
| 2 | 0.390→0.029 | 0.336→**0.259** (×9) | 3.65→0.07 | 3.25→**1.35** (×19) |
| 3 | 0.368→0.014 | 0.338→**0.267** (×20) | 3.05→0.02 | 2.77→**0.73** (×36) |

Fix hoạt động rõ rệt đúng chỗ nó chết trước đó (stage 2-3), dù chưa triệt tiêu hoàn toàn drift (r vẫn giảm nhẹ theo thời gian).

---

## 8. Triển khai V2 — `AdaptiveKFzoolingV2`

**File:** [`cnn_poolings/pooling_layers/adaptive_k_v2.py`](cnn_poolings/pooling_layers/adaptive_k_v2.py) (kế thừa `AdaptiveKFzooling`, **hoàn toàn tách biệt** — không sửa file V1)

Ba thay đổi độc lập, có thể bật/tắt riêng để cô lập tác động:

### Thay đổi (A) — `learnable_q`

`q` (tương đương `1/(m-1)·2`) trở thành tham số học được theo từng layer, khởi tạo `q_init=6.0` (≈m=1.33), tham số hoá qua softplus để giữ `q ≥ q_min`.

### Thay đổi (B) — `mask_mode='location'`

Soft mask áp dụng theo **từng vị trí không gian** thay vì một K(t) chung cho cả layer: mask shape từ `(K_max,)` → `(B,H,W,K_max)` — vẫn là tensor dày đặc, vector hoá hoàn toàn (không phải ragged tensor như lo ngại ban đầu trong đặc tả). Đánh đổi: **không còn hard-gate K lúc inference** được nữa (`freeze_k()` raise lỗi tường minh trong mode này) vì mỗi vị trí muốn K riêng.

### Thay đổi (C) — `normalize_input`

Chuẩn hoá activation (`(x - μ)/σ` theo từng ảnh/kênh, trên chiều không gian) **chỉ dùng cho phép tính membership**; nhánh Lp-pooling (Eq. 8) vẫn nhận activation gốc nên giá trị pooled không đổi ý nghĩa.

### Chi tiết kỹ thuật quan trọng: overflow số học

Membership tính qua `softmax(-q·log d)` thay vì `d^-q/Σd_l^-q` trực tiếp — hai công thức tương đương toán học, nhưng dạng trực tiếp **tràn float32** khi q lớn (`d^-40` tại d=1e-6 cho ra ~1e144). Test xác nhận: dạng cũ tràn số tại q=40, dạng log-domain vẫn ổn định tới q=120.

### `initialize_centers_v2()`

Hàm khởi tạo tâm cụm **riêng cho V2** (không dùng chung `initialize_centers_from_data` của V1) vì phải khớp tâm cụm trong **frame đã chuẩn hoá** — nếu dùng hàm V1 sẽ khớp sai không gian.

### Unit test

**File:** [`cnn_poolings/scripts/test_adaptive_k_v2.py`](cnn_poolings/scripts/test_adaptive_k_v2.py) — **12/12 test pass** (bao gồm `test_normalization_stabilises_the_frame`: dưới phép co giãn `7x+3` mô phỏng đúng BatchNorm, entropy bản chuẩn hoá đứng yên hoàn toàn trong khi bản thô trôi lên sát trần).

**File V1 test** (`test_adaptive_k.py`) chạy lại sau mọi thay đổi V2 — **vẫn 15/15 pass**, xác nhận nhánh gốc không bị ảnh hưởng.

---

## 9. Soát lỗi code (code review)

Sau khi hoàn thành V2, tự soát lại toàn bộ code trước khi chạy thực nghiệm chính thức — tìm được **4 lỗi thật**, cùng nguyên nhân gốc: thêm `normalize_input` vào layer nhưng chưa rà lại các nơi phụ thuộc.

| # | File | Lỗi | Hậu quả nếu không sửa |
|---|---|---|---|
| 1 | `run_three_pooling_v2.py` | `location_k_spread()` đo membership trên activation **thô**, trong khi `call()` đã chuẩn hoá | Báo cáo sai độ trải K — ra gần 0 thay vì giá trị thật |
| 2 | `run_adaptive_k_v2_experiment.py` | Cùng lỗi #1 | Như trên |
| 3 | `run_adaptive_k_v2_experiment.py` | Dùng `initialize_centers_from_data` (frame thô) thay vì `initialize_centers_v2` | Tâm cụm khớp sai không gian |
| 4 | `run_adaptive_k_v2_experiment.py` (`VARIANTS`) | Không khai báo `normalize_input` tường minh | Biến thể đối chứng "v1-equiv" **không còn tương đương V1** sau khi đổi default |

Đã sửa cả 4, chạy lại 2 bộ test (**V2 12/12, V1 15/15**), thêm `model.save_weights()` sau mỗi config để không phải huấn luyện lại nếu phát hiện lỗi đo đạc về sau.

**Bài học quan trọng:** job huấn luyện 50-epoch đầu tiên của V2 đã khởi động **trước khi** phát hiện các lỗi này. Vì chưa lưu trọng số, phải **huỷ và chạy lại từ đầu** sau khi sửa — không cứu được bằng cách đo lại.

---

## 10. Kết quả cuối cùng V2

**Model:** Mini-AlexNet | **Dataset:** CIFAR-10 | **Seed:** 42 | **50 epoch**, code đã qua soát lỗi.

### 10.1 Accuracy

`three_pooling_v2_accuracy.csv`:

| Pooling | Test Acc | Test F1 | Best Val | Train time | K |
|---|---|---|---|---|---|
| mmax | 77.03% | 77.05% | 77.65% | 1191.0s | 10 (cố định) |
| mavg | 76.97% | 76.99% | 77.67% | 747.9s | 10 (cố định) |
| **adaptive_k_v2** | **77.19%** | **77.20%** | **78.55%** | 1412.5s | trung bình [8.15, 8.59, 8.70] |

Chênh lệch (<0.3pp) nằm trong nhiễu của 1 seed — **không kết luận accuracy vượt trội**, nhưng cũng không có đánh đổi accuracy. adaptive_k_v2 chậm nhất vì tính khoảng cách cho mọi vị trí không gian (mask mức-vị-trí, không hard-gate được).

### 10.2 Độ trải K theo vị trí — kết quả chính

`three_pooling_v2_summary.json`, `loc_spread` (p5/mean/p95):

| Stage | Kênh | p5 / mean / p95 | Độ trải |
|---|---|---|---|
| 1 | 64 | 6.07 / 8.13 / 9.55 | **3.48 cụm** |
| 2 | 128 | 7.35 / 8.59 / 9.51 | **2.16 cụm** |
| 3 | 256 | 7.49 / 8.70 / 9.42 | **1.93 cụm** |

**Tiến trình sửa lỗi qua 3 lần đo:**

| | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|
| Đo sai frame (lỗi #1, đã loại bỏ) | 3.32 | 0.08 | 0.03 |
| Chẩn đoán 400 bước, đúng frame | 3.52 | 1.35 | 0.73 |
| **50 epoch, đúng frame (kết quả chính thức)** | 3.48 | **2.16** | **1.93** |

Độ trải tăng theo thời gian train ở các stage sâu — cơ chế **cải thiện** chứ không suy giảm khi train lâu hơn. Cả 3 stage giờ đều thích ứng thật theo nội dung ảnh.

### 10.3 `q` có học được không?

`three_pooling_v2_k_trajectory.csv`, cột `q_s1, q_s2, q_s3`:

```
q per stage: [6.036, 5.963, 5.992]  →  [6.039, 6.683, 6.596]   (drift tối đa 0.72)
```

Ở probe 1-epoch ban đầu, gradient tới `q_raw` rất yếu (~1e-8 đến 5e-5) khiến dự đoán ban đầu là q sẽ đứng yên. **Sai** — qua đủ 50 epoch, q **tăng rõ rệt ở stage 2 và 3** (nhiều kênh, r nhỏ) trong khi gần như không đổi ở stage 1. Đúng hướng lý thuyết concentration-of-measure: layer càng nhiều kênh, mạng tự học cách nâng q để bù độ tản khoảng cách bị co lại.

**Kết luận cho phần viết luận văn:** nên trình bày thay đổi (A) là *"hiệu chỉnh q theo độ tản khoảng cách đo được, với khả năng tinh chỉnh thêm qua gradient descent"*, không phải *"q hoàn toàn tự thích ứng"* — vì phần lớn giá trị nằm ở **chọn đúng q khởi tạo** (6.0 thay vì 2.0 của bài báo), việc học thêm chỉ đóng góp một phần (drift 0.6-0.7 trên nền 6.0).

---

## 11. Tổng hợp so sánh toàn bộ các lần chạy

| Lần chạy | Model | Epoch | mmax | mavg | adaptive-K | K cuối (adaptive-K) | Độ trải K theo vị trí |
|---|---|---|---|---|---|---|---|
| Quick demo (V1) | LeNet-5 | 12 | — (chỉ có max=42.95%) | 42.65% (K=10) / 42.50% (K=2) | 42.45% | [8, 10] | N/A (mức-layer) |
| **3-way 50ep (V1)** | Mini-AlexNet | 50 | 76.63% | 77.13% | 76.35% | [9, 10, 10] | ~0 (mức-layer, cấu trúc không cho phép) |
| **3-way 50ep (V2, đã sửa lỗi)** | Mini-AlexNet | 50 | 77.03% | 76.97% | **77.19%** | trung bình [8.15, 8.59, 8.70] | **[3.48, 2.16, 1.93] cụm** |

**Diễn giải xuyên suốt:** V1 chứng minh được entropy là cảm biến hợp lệ nhưng thiết kế mức-layer về cấu trúc không thể thích ứng theo ảnh. V2 (3 thay đổi A+B+C) giải quyết đúng vấn đề K "gần như cố định" mà không đánh đổi accuracy, với chi phí là mất khả năng hard-gate K lúc inference (tức mất phần "tăng tốc khi deploy" mà thiết kế mức-layer V1 có được).

---

## 12. Kết luận và hạn chế còn tồn tại

### 12.1 Điều đã chứng minh được

1. Entropy của membership FCM **là** cảm biến độ khó hợp lệ — tương quan hạng với phương sai cục bộ đạt ρ = 0.77–0.94, xuyên suốt mọi cấu hình q.
2. K "gần như cố định" trong đặc tả gốc (mục 1.3) là **hệ quả cấu trúc** của việc lấy trung bình entropy trên toàn layer (luật số lớn), không phải lỗi triển khai.
3. Ba nguyên nhân định lượng được và có fix tương ứng: (a) độ nhạy cảm biến `q·r` quá yếu với q=2 cố định của bài báo, (b) mức trung bình theo layer xoá tín hiệu, (c) activation trôi khỏi tâm cụm trong lúc train làm hỏng cảm biến dù đã khởi tạo đúng.
4. Sau khi sửa cả 3, K thực sự thích ứng theo nội dung ảnh ở mọi độ sâu (1.93–3.48 cụm dao động), accuracy không đổi so với baseline cố định K.

### 12.2 Hạn chế / đánh đổi chưa giải quyết

- **Mất khả năng tăng tốc lúc deploy.** Thiết kế mức-vị-trí (B) không cho phép `freeze_k()` — mọi vị trí cần K riêng nên vẫn phải tính đủ K_max mọi lúc. Đây là đánh đổi trực tiếp với lợi ích "adaptive khi train, static khi deploy" mà đặc tả gốc (mục 1.4c) đặt ra như mục tiêu chính.
- **`q` học được đóng góp khiêm tốn.** Phần lớn lợi ích đến từ *giá trị khởi tạo* q=6, không phải từ việc để gradient tự học — nên gọi là "hiệu chỉnh" hơn là "thích ứng" khi viết báo cáo.
- **Chuẩn hoá activation (C) làm chậm chứ không triệt tiêu drift** — r vẫn giảm nhẹ theo thời gian train dù chậm hơn 9-36 lần so với không chuẩn hoá.
- **Một seed duy nhất.** Mọi so sánh accuracy trong báo cáo này (<1pp) nằm trong biên độ nhiễu — đúng theo yêu cầu ban đầu ("1 model, 1 dataset, 1 seed"), nhưng để công bố kết luận về accuracy cần protocol *repeated hold-out* như bài báo gốc (10 run độc lập).
- **Chưa thử trên CIFAR-100/backbone khác.** Toàn bộ thực nghiệm định lượng giới hạn ở Mini-AlexNet + CIFAR-10.
- **`exp(H)` reparametrization** (được đề xuất giữa chừng, chưa triển khai) — chuẩn hoá tuyến tính `H/log(K_max)` chỉ dùng được ~20% phần trên của thang đo; đổi sang perplexity `exp(H)` có thể khai thác tín hiệu tốt hơn nhưng chưa được kiểm chứng thực nghiệm.

### 12.3 Gợi ý hướng tiếp theo (chưa làm)

1. Kiểm chứng V2 trên nhiều seed (repeated hold-out) để có kết luận accuracy đáng tin cậy.
2. Thử `exp(H)` thay vì `H/log(K_max)` tuyến tính.
3. Tìm cơ chế cho phép "static-at-deploy" ngay cả với mask mức-vị-trí (ví dụ: lượng tử hoá K theo vùng ảnh thay vì từng pixel).
4. Chạy trên CIFAR-100 để kiểm tra K có phân hoá mạnh hơn khi bài toán khó hơn (100 lớp).

---

## 13. Tham chiếu file / cách tái lập

### 13.1 Code chính

| File | Vai trò |
|---|---|
| `cnn_poolings/pooling_layers/fzooling.py` | `Fzooling` — layer Mavg/Mmax gốc của bài báo (K, m cố định) |
| `cnn_poolings/pooling_layers/adaptive_k_pooling.py` | `AdaptiveKFzooling` — V1, mask mức-layer |
| `cnn_poolings/pooling_layers/adaptive_k_v2.py` | `AdaptiveKFzoolingV2` — V2, learnable q + mask mức-vị-trí + normalize_input |
| `cnn_poolings/callbacks.py` | `TemperatureAnnealing`, `AdaptiveKMonitor`, `initialize_centers_from_data`, `freeze_adaptive_k` (dùng cho V1) |
| `cnn_poolings/models/*.py` | Model builders (LeNet-5, Mini-AlexNet, AlexNet, VGG16), có `pool_type='adaptivek'` |
| `cnn_poolings/training.py` | `evaluate_with_cv_metrics_using_splits()` — tích hợp adaptive-K vào pipeline train/eval chuẩn của repo |

### 13.2 Script chẩn đoán

| File | Câu hỏi trả lời |
|---|---|
| `scripts/diagnose_adaptive_k.py` | Tại sao entropy bão hoà (khởi tạo glorot_uniform)? |
| `scripts/diagnose_k_gain.py` | Độ nhạy cảm biến `q·r`; q* cần thiết để thoát bão hoà |
| `scripts/diagnose_k_discrimination.py` | Entropy có phân biệt nội dung ảnh không? Vì sao mức-layer không đủ? |
| `scripts/diagnose_k_collapse.py` | Vì sao K bật lại lên trần sau khi train? (activation drift) |

### 13.3 Script test

| File | Kết quả |
|---|---|
| `scripts/test_adaptive_k.py` | 15/15 pass (V1) |
| `scripts/test_adaptive_k_v2.py` | 12/12 pass (V2) |

### 13.4 Script thực nghiệm chính + kết quả

| Script | Output prefix | Mô tả |
|---|---|---|
| `scripts/run_adaptive_k_experiment.py` | `adaptive_k_*` | V1, LeNet-5, quick mode |
| `scripts/run_three_pooling_comparison.py` | `three_pooling_50ep_*` | V1, Mini-AlexNet, 50 epoch, 3-way |
| `scripts/run_adaptive_k_v2_experiment.py` | `adaptive_k_v2_*` | V2, ablation A/B/C (chưa chạy đầy đủ) |
| `scripts/run_three_pooling_v2.py` | `three_pooling_v2_*` | **V2 chính thức**, Mini-AlexNet, 50 epoch, 3-way (kết quả mục 10) |

### 13.5 Cách chạy lại (WSL Ubuntu-22.04, GPU thật)

```bash
wsl -d "Ubuntu-22.04" -- bash -lc '
  source ~/venvs/fcm-pooling/bin/activate
  cd /mnt/c/DACN
  export TF_CPP_MIN_LOG_LEVEL=2
  python3 -m cnn_poolings.scripts.test_adaptive_k          # 15/15
  python3 -m cnn_poolings.scripts.test_adaptive_k_v2       # 12/12
  python3 -m cnn_poolings.scripts.run_three_pooling_v2 --epochs 50
'
```

Trọng số 3 model của lần chạy V2 chính thức đã lưu tại `three_pooling_v2_{mmax,mavg,adaptive_k_v2}.weights.h5` (~33MB/file) — dùng để đo lại mà không cần train lại.

### 13.6 Môi trường

| | Windows (không GPU thật) | WSL Ubuntu-22.04 (dùng cho mọi kết quả trong báo cáo) |
|---|---|---|
| Python | conda `fcm-pooling` | venv `~/venvs/fcm-pooling` |
| TensorFlow | 2.12.1 (CPU-only) | **2.21.0 (cuda_build=True)** |
| Keras | 2 (tf.keras legacy) | 3 |
| GPU | Không khả dụng | RTX 3050 Laptop 4GB qua CUDA passthrough |

`C:\Users\Hello\.wslconfig`:
```ini
[wsl2]
vmIdleTimeout=-1
networkingMode=mirrored
```
