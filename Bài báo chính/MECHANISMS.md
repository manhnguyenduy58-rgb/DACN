# Cơ chế đăng ký trước

Lập ngày 2026-08-18, **trước** mọi sweep. Theo `PROMPT.md` §4a: tối đa 6 cơ chế,
mỗi cơ chế ghi nghẽn nhắm tới, công thức + shape, số tham số thêm, FLOPs, VRAM,
và **dự đoán định lượng**. Dự đoán trong tài liệu này **không được sửa** sau khi
nhìn kết quả; sai thì ghi nhận là sai.

Backbone chuẩn: Mini-AlexNet (64/128/256), Imagenette 32×32, `batch_norm=True`,
3 tầng pooling, mỗi tầng một instance. `K = 10`. Split official
(`split_id=7e29fb75a869` cho CIFAR-10; Imagenette ghi khi chạy).

---

## 0. Số đo nền — đo ngày 2026-08-18, tại khởi tạo, 1 batch

`python -m cnn_poolings.scripts.diagnose_mechanism` (§8.3 của kế hoạch). Đây là
mốc mọi dự đoán bên dưới được neo vào. **Không phải kết quả accuracy.**

Mini-AlexNet / Imagenette / batch 64 / `p_k = geomspace(1,4)`:

| arm | stage | `out_delta` | `H(u)/logK` | CV `p_map` | ‖grad centers‖ | ‖grad λ_raw‖ |
|---|---|---:|---:|---:|---:|---:|
| `mavg` | 1/2/3 | 0.041 / 0.073 / 0.066 % | 0.998 / 0.998 / 0.999 | 0.30 / 0.58 / 0.13 % | 6.8e-6 / 7.7e-6 / 4.6e-5 | — |
| `dfkm` | 1/2/3 | 0.041 / 0.066 / 0.060 % | 0.998 / 0.999 / 0.999 | 0.28 / 0.53 / 0.15 % | 6.5e-6 / 7.4e-6 / 4.5e-5 | 2.6e-8 / 6.8e-7 / 2.0e-6 |
| `dfkm_aux` (β=0.1) | 1/2/3 | như trên | như trên | như trên | **0.091 / 0.089 / 0.090** | **0.222 / 0.204 / 0.206** |

LeNet-5 / CIFAR-10 / batch 128 / `p_k = geomspace(1,4)`:

| arm | stage | `out_delta` | `H(u)/logK` | CV `p_map` | ‖grad centers‖ |
|---|---|---:|---:|---:|---:|
| `mavg` | 1 | 0.182 % | 0.921 | 1.82 % | 2.6e-4 |
| `mavg[m=1.25]` | 1 | **0.770 %** | 0.431 | 9.92 % | 9.8e-4 |
| `dfkm` | 1 | 0.325 % | 0.949 | 0.85 % | 1.4e-4 |

Ba điều đọc được ngay, đều **trước** khi tiêu GPU-hour nào:

1. **`out_delta` < 1% ở mọi arm, mọi tầng, kể cả khi `p_k` đã giãn `[1,4]`.**
   Ngưỡng dừng của §8.3 là 1%. Membership — FCM hay DFKM — gần như không tới
   được đầu ra. Đây là trần §8.3 tái hiện trên chính backbone chuẩn.
2. **‖grad λ_raw‖ = 2.6e-8 … 2.0e-6 khi β=0.** Theo §8.3, `≈0` nghĩa là `λ` chỉ
   là hằng số trá hình. `λ` học được **không tự nó** là một cơ chế.
3. **Aux loss sửa đúng chỗ nó hứa.** β=0.1 nâng ‖grad centers‖ từ ~7e-6 lên
   ~9e-2 (≈1.3e4 lần) và ‖grad λ_raw‖ lên ~0.2. §3.3 được xác nhận về cơ chế —
   nhưng đầu ra vẫn đi qua `p_map`, nên chưa nói gì về accuracy.

---

## E1 — Membership entropy thuần (DFKM Eq. 31)

**Nghẽn nhắm tới:** V1/V2 ở §1 — `m` fix cứng 2.0, và ánh xạ `m→q=2/(m−1)` có cực
tại `m=1` nên không học được bằng gradient.

**Công thức.** `u = softmax(−D/(λ·mean_k D + ε))`, `D_k = ‖x−c_k‖²`, shape
`(B,H,W,K)`; `λ = clip(exp(λ_raw), 1e-3, 1e3)`.

**Tham số thêm:** +1/tầng (`λ_raw`) → **+3** toàn mạng. Đo thật: 25.338 →
25.340 params trên LeNet-5 (2 tầng).

**FLOPs thêm:** ~0 (thay `log` bằng phép chia; cùng bậc `O(H·W·K)`).

**VRAM:** không đổi so với `mavg` (cùng tensor `(B,H,W,K)`).

**Dự đoán định lượng:**
- Δ val accuracy so với `mavg`: **trong `[−0.5, +0.5]` pp**, CI 95% chứa 0.
- `H(u)/logK` cuối train: **> 0.9** (không suy biến).
- ‖grad λ_raw‖ giữ mức **< 1e-4** nếu β=0 → `λ` gần như đứng yên (< 5% dịch).
- Số siêu tham số phải quét: `m` (1) → `λ_min, λ_max` (2 hằng số clamp, không
  quét) + `λ` học được. **Phát biểu đúng: đổi bản chất, không giảm về 0.**

**Endpoint:** số siêu tham số + tỷ lệ phân kỳ. **Không** bán như cải thiện accuracy.

---

## E2 — Aux clustering loss J2 (DFKM Eq. 14)

**Nghẽn:** §3.3 — centers bị bỏ đói gradient (đo tại đây: 6.5e-6…4.5e-5).

**Công thức.** `L_aux = β·mean[Σ_k u_k D_k/λ + Σ_k u_k log u_k]`, cộng qua
`add_loss`. β ∈ {0.01, 0.1}.

**Tham số thêm:** 0. **FLOPs thêm:** ~3·H·W·K/tầng (≈0.3% pooling). **VRAM:** 0.

**Dự đoán định lượng:**
- ‖grad centers‖ tăng **≥ 100×** (đã đo 1.3e4× tại init — dự đoán giữ ≥100× sau
  10 epoch).
- `H(u)/logK` **giảm** xuống dải `[0.6, 0.95]` (entropy term kéo về, distortion
  term đẩy sắc).
- Δ val accuracy: **trong `[−1.0, +0.5]` pp**. Rủi ro âm là thật: aux loss cạnh
  tranh với CE trên cùng ngân sách tối ưu hoá.
- `out_delta` sau train: **vẫn < 2%** — vì đầu ra vẫn qua `p_map`.

---

## M1 — Affine theo cụm sau pooling

**Nghẽn:** §4 — cần một kênh **không phải số mũ**. `out_delta < 1%` đo được ở §0
là bằng chứng trực tiếp cho nghẽn này.

**Công thức.** `out = γ(u)·M_p(x) + β(u)`, `γ(u) = Σ_k u_k γ_k`,
`β(u) = Σ_k u_k β_k`; `γ_k, β_k` shape `(K, C)` (per-channel) hoặc `(K,)`.

**Tham số thêm:** `2·K·C`/tầng nếu per-channel → Mini-AlexNet
`2·10·(64+128+256) = 8.960`; hoặc `2K = 20`/tầng nếu vô hướng.

**FLOPs thêm:** `2·oH·oW·C` + `oH·oW·K·C` (trộn) — <1% chi phí tầng.

**VRAM đỉnh:** `O(C)` thêm cho tham số; activation không đổi. An toàn với 1.72 GB.

**Rủi ro đã biết** (`PROMPT.md` §3b): BN ngay sau pooling **hấp thụ phần lớn phép
affine**. → **bắt buộc** chạy arm không-BN để tách.

**Dự đoán định lượng:**
- Có BN: Δ val accuracy **trong `[−0.3, +1.0]` pp** (BN hấp thụ).
- Không BN: Δ **`[0, +2.5]` pp** so với `mavg` không-BN.
- `out_delta` (định nghĩa lại: đổi output khi thay `u` bằng uniform) **> 5%** —
  nếu vẫn < 1% thì cơ chế không hoạt động, dừng arm.

---

## M2 — Trọng số không gian theo cụm, cho phép ÂM

**Nghẽn:** mọi `M_p` đều nằm trong `[min(x), max(x)]`. Trọng số âm thoát hẳn.

**Công thức.** `out_n = Σ_n w(u)_n · x_n`, `w(u)_n = Σ_k u_k w_{k,n}`,
`w` shape `(K, |Ω|)` = `(10, 4)` với cửa sổ 2×2. Không ràng buộc dấu, không
chuẩn hoá tổng về 1 (đó chính là điểm khác `M_p`).

**Tham số thêm:** `K·|Ω|` = 40/tầng → **120** toàn mạng (rẻ hơn M1 nhiều).

**FLOPs thêm:** `oH·oW·(K·|Ω| + |Ω|·C)` — cùng bậc với chính phép pooling.

**VRAM đỉnh:** patches `(B,oH,oW,|Ω|,C)` đã tồn tại trong `Fzooling`; **không**
thêm tensor bậc `K·|Ω|·C`. Ước tính +0 MB. **Vẫn pre-flight 1 batch** trước khi
cam kết (`PROMPT.md` §4a).

**Xuất xứ:** đây là biến thể bài gốc §3.4 **có nhắc nhưng chưa từng đánh giá**
("a membership-weighted variant replaces the uniform average with normalized
weights w_mn"), làm với membership kiểu DFKM.

**Dự đoán định lượng:**
- Δ val accuracy so với `mavg`: **`[0, +3.0]` pp**, point estimate kỳ vọng +1.0 pp.
- Đây là arm **duy nhất** trong ba arm có cửa đạt điều kiện chấp nhận.
- Nếu `w` hội tụ về gần `1/|Ω|` đều và dương → cơ chế tự thoái hoá về `mavg`,
  ghi nhận và dừng.

---

## Dự đoán cho cổng chặn §6/G1 (đăng ký trước, không sửa)

**G1.1 — trần oracle** (`oracle_global`, `oracle_conv`):
- `oracle_conv` − `mavg` trên validation: **< +1.0 pp**.
- Nếu **≥ +1 pp** thì trần §8.3 không tổng quát sang backbone này và hướng
  `p_map` được mở lại.

**G1.2 — quét `m ∈ {1.1, 1.25, 1.5, 2.0, 3.0, 5.0}`** (đóng V3):
- Accuracy dao động **< 1 pp** trên `m ∈ [1.5, 5]`.
- **Tỷ lệ phân kỳ tăng rõ rệt tại `m ≤ 1.25`.**
- `H(u)/logK` giảm đơn điệu theo `m` giảm — đã xác nhận tại init trên bench:
  0.085 (m=1.05) → 0.793 (m=2) → 0.978 (m=5).

**Đính chính một dự đoán trong kế hoạch (§8.1 test 9):** kế hoạch dự đoán
`m→1 ⇒ ‖grad centers‖→0`. Đo được **ngược lại**: ‖grad centers‖ giảm đơn điệu
theo `m` **tăng** (2.83e-1 tại m=1.05 → 1.10e-1 tại m=2 → 3.45e-2 tại m=5).
Bỏ đói gradient nằm ở **`m` lớn**, không phải `m` nhỏ. Điều thật sự hỏng ở
`m→1` là **điều kiện số học**: bước 1% của `m` tại m=1.05 làm `u` đổi 4.3e-2,
cùng bước 1% của `λ` chỉ đổi 2.7e-3 (**16×**). Test
`test_fcm_membership_saturates_and_is_ill_conditioned_at_small_m` khoá đúng
phát biểu này.

---

## Đối chiếu dự đoán ↔ kết quả — cổng chặn G1 (2026-08-19)

`PROMPT.md` §4a: *"Đối chiếu dự đoán ↔ kết quả trong nhật ký, kể cả khi sai."*

| Dự đoán đăng ký | Kết quả đo | |
|---|---|---|
| `oracle_conv` − `mavg` **< +1.0 pp** | **+0.42 pp**, CI `[-5.64, +6.48]` | ✅ Đúng |
| (`oracle_global` không đăng ký riêng) | +0.14 pp, CI `[-4.35, +4.63]` | — |
| Accuracy dao động **< 1 pp** trên `m ∈ [1.5, 5]` | **0.54 pp** | ✅ Đúng |
| **Tỷ lệ phân kỳ tăng rõ rệt tại `m ≤ 1.25`** | **0/5 ở mọi `m`**, kể cả `m=1.1` | ❌ **Sai** |
| `H(u)/logK` giảm đơn điệu khi `m` giảm | (đã xác nhận tại init trên bench §0) | ✅ Đúng |

**Dự đoán sai và bài học rút ra.** Dự đoán phân kỳ dựa trên `PROMPT.md` §4.1 —
bài gốc tự thú nhận *"several traditional pooling baselines occasionally
exhibited numerical instability or convergence failure"*. Nhưng repo này **đã
sửa xong đúng hai nguồn bất ổn đó trước khi đo**: membership tính bằng
`softmax(−q·log d)` thay vì `d^−q` (né tràn float32), và Lp pool tính trong miền
log thay vì `pow(mean + eps, 1/p)` (né sàn `ε^(1/p)`). Nói cách khác, endpoint
"tỷ lệ phân kỳ" của §3.2 được thiết kế để đo một hiện tượng mà **chính codebase
này đã loại bỏ** — nên `0/5` không phải bằng chứng rằng DFKM ổn định hơn FCM, mà
là bằng chứng rằng **cả hai đều đã ổn định** sau các bản sửa số học.

Hệ quả cho §3.2 của kế hoạch: đích "ổn định số học / tỷ lệ phân kỳ" — vốn được
kỳ vọng là *"endpoint tốt nhất trong cả kế hoạch"* — **mất cơ sở thực nghiệm**
trên backbone này. Muốn theo tiếp thì phải hoặc (a) đo trên mã **trước** khi sửa
log-domain, điều này không trung thực khi báo cáo như một ưu điểm của DFKM;
hoặc (b) tìm chế độ stress khác thật sự còn phân kỳ. Ghi nhận và không theo tiếp
trong ngân sách hiện tại.

CI Clopper-Pearson của `0/5` là `[0, 0.522]` — cỡ mẫu quá nhỏ để **loại trừ**
tỷ lệ phân kỳ dương. Phát biểu đúng: *không quan sát được phân kỳ nào trong 30
run*, không phải *"tỷ lệ phân kỳ bằng 0"*.

## Hạn mức

3/6 cơ chế đã dùng (E1, M1, M2) + E2 tính là biến thể của E1 (cùng layer, cờ
`aux_loss_weight`) → **4/6**. Còn 2 khe. Thêm cơ chế ngoài danh sách phải hỏi
trước và ghi lý do (`PROMPT.md` §0 điều kiện dừng).
