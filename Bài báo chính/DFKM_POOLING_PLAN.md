# Kế hoạch: port cơ chế DFKM vào FCM pooling

Ngày lập: 2026-08-17
Nguồn: `TSP_CMC_74033.pdf` (bài gốc) + `zhang2020.pdf` (DFKM, IEEE TFS,
DOI 10.1109/TFUZZ.2019.2945232)
Ràng buộc: tuân thủ `PROMPT.md` (giao thức) và `ADAPTIVE_V2_REVIEW.md` (kết quả đã đo)

---

## 0. Đọc trước — kết luận quan trọng nhất

**Bản port ngây thơ của DFKM (thay `m` cố định bằng `λ` học được) được dự đoán
là KHÔNG cải thiện accuracy, và lý do đã được đo trong chính repo này.**

Chuỗi nhân quả trong `Fzooling`:

```
x → d_k (khoảng cách tới centers) → u_k (membership, do m điều khiển)
  → p_map = Σ_k u_k·p_k  →  số mũ Lp  →  output
```

`ADAPTIVE_V2_REVIEW.md` §8.3 đã kết luận, kèm số đo:

- `p_map` là **tổ hợp lồi** của `p_k`, nên luôn nằm trong `[min p_k, max p_k]`.
- Quét số mũ **cố định** (§8.2, LeNet-5/CIFAR-10): `p=1→57.95`, `2→57.63`,
  `3→57.28`, `4→57.57`, `6→54.76`. Tức accuracy **phẳng trong `[1,4]`**
  (chênh 0.67 pp, nằm trong nhiễu) rồi mới sụp ở `p=6`.
- Kết luận nguyên văn: *"dù routing chính xác đến đâu, nó cũng chỉ đang điều
  chỉnh một đại lượng mà mạng không nhạy cảm. Đây là trần thật, không phải lỗi
  cài đặt."*

Thay `m` bằng `λ` chỉ làm **`u` tốt hơn**. Mà `u` chỉ tác động ra ngoài qua
`p_map`. Nên bản port ngây thơ đâm vào đúng bức tường đã hạ `adaptive_k_v2`.

**Hệ quả cho kế hoạch này:** DFKM vẫn đáng port, nhưng phải nhắm vào ba đích
**không** đi qua `p_map` (§4), và phải kèm một lối thoát khỏi kênh số mũ (§5).
Giai đoạn 1 (§6) là một **cổng chặn rẻ tiền** để xác nhận điều trên trước khi
tiêu ngân sách.

---

## 1. Vấn đề `m` — phát biểu chính xác

Bài gốc, Eq. 4, membership FCM chuẩn:

```
u_k = [ Σ_ℓ (d_k/d_ℓ)^(2/(m-1)) ]^(-1)     ⟺     u = softmax(−q·log d),  q = 2/(m−1)
```

Ba vấn đề tách bạch — đừng gộp:

| # | Vấn đề | Bằng chứng |
|---|---|---|
| V1 | `m` bị **fix cứng 2.0**, không thích nghi | §4.1: *"The fuzzifier was fixed at m = 2.0 in all experiments, following common practice"* — chọn theo thông lệ, không theo tối ưu |
| V2 | Ánh xạ `m → q = 2/(m−1)` có **cực tại `m=1`** | `dq/dm = −2/(m−1)²`; điều kiện số học tệ khi `m→1`, không thể học `m` trực tiếp bằng gradient |
| V3 | Chưa từng có ai **quét `m`** để biết độ nhạy thật | Bài gốc chỉ *khẳng định* "moderate sensitivity" ở Limitations, không kèm số |

Dấu vết V2 nằm ngay trong code, [fzooling.py:74-79](cnn_poolings/pooling_layers/fzooling.py#L74-L79):
`d^-q` tràn float32 khi `q` lớn (`2.3e36` tại `m=1.33`, `+inf` tại `m=1.25`),
phải viết lại thành `softmax(-q·log d)` để né. Nghĩa là dạng ổn định số học của
FCM **chính là một softmax** — đây là cầu nối sang DFKM.

Bài gốc tự đưa V1/V3 vào Future work: *"Systematic study of K, fuzzifier m, and
exponent-composition rules"*.

---

## 2. DFKM đưa ra gì

DFKM **không dùng fuzzifier `m`**. Thay vào đó dùng **entropy regularization**
(Eq. 8) rồi giải ra nghiệm dạng đóng (Eq. 31):

```
Eq. 8   min_U  Σ_ij u_ij·‖x_i − c_j‖²  +  λ·Σ_ij u_ij·log u_ij ,   Σ_j u_ij = 1
Eq. 31  u_ij = exp(−‖x_i − c_j‖²/λ) / Σ_j exp(−‖x_i − c_j‖²/λ)
```

So sánh cấu trúc — đây là điểm mấu chốt kỹ thuật:

| | Bài gốc (FCM) | DFKM |
|---|---|---|
| Công thức | `softmax(−q·log d)` | `softmax(−d²/λ)` |
| Tham số sắc nét | `q = 2/(m−1)`, có cực tại `m=1` | `λ`, tuyến tính, không cực |
| Miền softmax | **log**-khoảng cách | khoảng cách **thô** |
| Bất biến tỉ lệ | **Có** (nhân mọi `d` với α → `u` không đổi) | **Không** (α² đi thẳng vào nhiệt độ) |
| Xuất xứ | công thức FCM kinh điển | nghiệm của một bài toán tối ưu có entropy |
| `d=0` | cần `eps` dưới căn, đạo hàm vô hạn nếu xử sai | `d²=0` cho argument `0`, an toàn tự nhiên |

**Cảnh báo thiết kế:** DFKM mất bất biến tỉ lệ. Trong CNN, biên độ feature trôi
theo tầng và theo epoch — đó chính là lý do bài gốc phải gắn BN sau pooling
(§3.5). Với `λ` cố định, `u` sẽ tự sắc lên hoặc nhòe đi chỉ vì scale trôi. Nên
bản port **bắt buộc** có cờ chuẩn hóa (§7), và đây là một sai khác có chủ ý so
với DFKM, phải ghi rõ khi báo cáo.

---

## 3. Ba đích KHÔNG bị chặn bởi trần §8.3

Đây là phần trả lời câu hỏi "DFKM có thật sự giải quyết được vấn đề không".
Câu trả lời: **có, nhưng không phải ở accuracy.**

### 3.1. Loại bỏ siêu tham số `m` — đích về phương pháp

`λ` học được qua backprop thay vì chọn tay. Trực tiếp đóng Future work của bài
gốc. **Endpoint: số siêu tham số phải tinh chỉnh, không phải accuracy.**

Trung thực: ta bỏ `m` nhưng thêm `β` (trọng số aux loss) và cặp clamp
`[λ_min, λ_max]`. Số siêu tham số không về 0 — nó **đổi bản chất**: từ một hằng
số phải quét sang một tham số được học. Phải phát biểu đúng như vậy.

### 3.2. Ổn định số học và **tỷ lệ run phân kỳ** — đích mạnh nhất

Bài gốc §4.1 tự thú nhận: *"several traditional pooling baselines occasionally
exhibited numerical instability or convergence failure... Runs that do not
converge are discarded and retried"*. Repo đã có sẵn máy đo:
[`is_converged_run`](cnn_poolings/training.py#L144) và
[`run_repeated_holdout`](cnn_poolings/training.py#L161) đếm đúng đại lượng này.

Đây là endpoint tốt nhất trong cả kế hoạch vì:

- **Không bị trần `p_map` chặn** — phân kỳ là hiện tượng số học, không phải hiệu
  ứng của số mũ.
- **Tỷ số nhiễu tốt hơn accuracy nhiều.** Hiệu accuracy cần ~71 seed (§8.5); một
  hiệu về *tỷ lệ* trên biến nhị phân đo được với ít run hơn nhiều.
- **DFKM có lý do cơ học để thắng**: không có cực `2/(m−1)`, `d²=0` an toàn.

### 3.3. Aux clustering loss → gradient cho `centers`

`ADAPTIVE_V2_REVIEW.md` §8.1 đo được `centers` gần như **bị bỏ đói gradient**:
`1.1e-4` với `p_inits` mặc định (`4.0±0.1`), `out_delta` chỉ `0.36%`. Nguyên
nhân giải tích cũng nêu ở đó: `dp_map = Σ_k du_k·(p_k − p̄)`, tỉ lệ với **độ
lệch** của `p_k`, nên `std(p_k)≈0.1` là trần cứng.

DFKM cho `U` và `C` một mục tiêu **riêng** (số hạng `J2` trong Eq. 14). Port
sang đây là thêm `add_loss`:

```
L_aux = β · mean_locations [ Σ_k u_k·d²_k / λ  +  Σ_k u_k·log u_k ]
```

Centers khi đó nhận gradient trực tiếp, không phụ thuộc `p_k` có giãn hay không.
**Lưu ý:** việc này sửa được *nguyên nhân gradient*, nhưng đầu ra vẫn đi qua
`p_map` — nên nó chỉ chuyển thành accuracy khi ghép với §4.

---

## 4. Lối thoát: đưa membership ra kênh không phải số mũ

`ADAPTIVE_V2_REVIEW.md` §10 mục 3 đã chỉ đúng hướng: *"cần một cơ chế mà đầu ra
không phải là số mũ Lp — ví dụ gating trực tiếp trên feature"*. `PROMPT.md` §4a
đã đăng ký sẵn các ứng viên. Hai ứng viên rẻ nhất về VRAM (ràng buộc 1.72 GB):

**M1 — Affine theo cụm sau pooling** (`PROMPT.md` §4a #1)
```
out = γ(u)·M_p(x) + β(u) ,   γ(u) = Σ_k u_k·γ_k ,  β(u) = Σ_k u_k·β_k
```
`+2K` tham số/tầng, bộ nhớ `O(C)`. Membership giờ điều khiển **biên độ**, một
đại lượng nằm ngoài `[min(x), max(x)]` — thoát ràng buộc mà mọi `M_p` đều chịu.

*Rủi ro đã biết:* `PROMPT.md` §3b cảnh báo BN và conv ngay sau đó **có thể hấp
thụ phần lớn một phép affine**. Bắt buộc chạy kèm arm **không** có BN sau pooling
để tách.

**M2 — Trọng số không gian theo cụm, cho phép ÂM** (`PROMPT.md` §4a #3)
```
out = Σ_n w(u)_n · x_n ,   w(u)_n = Σ_k u_k·w_{k,n}
```
`+K·|Ω|` tham số/tầng. Cho phép trọng số âm ⇒ toán tử thoát hẳn khỏi
`[min(x), max(x)]`, khác về chất so với mọi biến thể `M_p`.

Đây cũng chính là biến thể mà **bài gốc có nhắc nhưng chưa bao giờ đánh giá**
(§3.4: *"Optionally, a membership-weighted variant replaces the uniform average
(1/|Ω|) with normalized weights w_mn"*). Làm nó với membership kiểu DFKM là một
đóng góp sạch sẽ, có gốc từ cả hai bài.

---

## 5. Ánh xạ đóng góp → endpoint (bảng quyết định)

| Đóng góp DFKM | Cơ chế port | Bị trần §8.3 chặn? | Endpoint đo |
|---|---|---|---|
| Entropy regularization thay `m` | `membership_mode='entropy'` | **Có** (nếu chỉ nuôi `p_map`) | Số siêu tham số; ổn định |
| Softmax không cực | `λ` học được, log-space | Không | **Tỷ lệ phân kỳ**, dải `m` dùng được |
| `J2` (clustering vào loss) | `add_loss` aux | Không (cho gradient) | ‖grad centers‖, entropy `u` |
| — (không có trong DFKM) | M1/M2 gating | **Không** — đây là lối thoát | Accuracy / F1 |

Đọc bảng: **accuracy chỉ có cửa qua hàng cuối.** Ba hàng trên là đóng góp về
phương pháp và độ tin cậy — vẫn đáng báo cáo, nhưng không được bán như cải thiện
accuracy.

---

## 6. Kế hoạch triển khai theo giai đoạn

### Giai đoạn 0 — Tiền đề bắt buộc (chặn mọi thứ khác)

`PROMPT.md` §1-§2 chưa hoàn tất, và hạ tầng đã bị xoá trong lần tổ chức lại thư
mục. Không được chạy thí nghiệm nào trước khi xong bước này.

**0.1. Khôi phục hạ tầng từ git** (các file còn nguyên trong commit `0a9427a`):

```bash
cd "/d/DACN/Bài báo chính"
git show HEAD:cnn_poolings/scripts/run_three_pooling_v2_lenet5.py > cnn_poolings/scripts/run_three_pooling_v2_lenet5.py   # 694 dòng
git show HEAD:cnn_poolings/scripts/run_three_pooling_v2.py        > cnn_poolings/scripts/run_three_pooling_v2.py          # 293 dòng
git show HEAD:cnn_poolings/pooling_layers/test_adaptive_k_v2_regressions.py > /tmp/old_tests.py                            # 321 dòng, 13 test
```

Bộ test cũ **không chạy nguyên trạng** (nó import `adaptive_k_v2` đã bị xoá).
Dùng làm **khuôn**: các bất biến `permutation_invariant`, `underflow`,
`config_round_trip`, `forward_and_backward_stay_finite_at_a_center`,
`parent_frozen_path_still_matches_fixed_fzooling` đều tái dụng được nguyên ý.

**0.2. Sửa giao thức chia dữ liệu** (`PROMPT.md` §1b) — **lỗi vẫn còn nguyên**,
đã xác minh: [data.py:41-44](cnn_poolings/data.py#L41-L44) ghép CIFAR train+test,
[data.py:76-94](cnn_poolings/data.py#L76-L94) ghép Imagenette train+validation.
Thêm `--split-mode {legacy,official}`, mặc định `official`. Kèm test chứng minh
official test không lọt vào train/val, và hai seed cho cùng một split.

**0.3. Đo sàn nhiễu** (`PROMPT.md` §2): `σ_nondet`, `σ_seed`, `σ_paired` tách
bạch. Tính lại bảng power bằng `σ_paired` đo thật, **chốt `n` trước khi chạy**.
Ước lượng pilot hiện có: `σ_paired = 1.46 pp` (§8.5), `σ_nondet ≈ 0.72 pp` (§8.4).

**0.4. Cắt epoch** (`PROMPT.md` §6.2): §0e cho thấy mọi tham số đứng yên từ
epoch 37/50 → 28% compute vô ích. Ablation này nhân vào mọi thí nghiệm sau.

### Giai đoạn 1 — CỔNG CHẶN: kênh số mũ còn giá trị không? (~3 GPU-h)

Hai thí nghiệm rẻ, quyết định có nên đầu tư vào hướng `p_map` hay không.

**1.1. Trần oracle của số mũ** (`PROMPT.md` §3c)
Cho `p` tự do tối ưu theo loss, **không** qua FCM — đây là chặn trên của *mọi*
routing dựa trên số mũ, kể cả routing hoàn hảo.

**1.2. Quét `m` — thí nghiệm bài gốc chưa từng làm** (đóng V3 ở §1)
Arms: `mavg` với `m ∈ {1.1, 1.25, 1.5, 2.0, 3.0, 5.0}`, 5 seed sàng.
Đo đồng thời: val accuracy, **tỷ lệ phân kỳ**, entropy của `u`, ‖grad centers‖.

**Dự đoán đăng ký trước** (ghi vào `MECHANISMS.md`, không sửa sau):
accuracy dao động **< 1 pp** trên `m ∈ [1.5, 5]`, nhưng tỷ lệ phân kỳ **tăng rõ
rệt tại `m ≤ 1.25`**.

**Luật quyết định:**

| Kết quả | Hành động |
|---|---|
| Trần oracle `< +1 pp` **và** accuracy phẳng theo `m` | Xác nhận trần §8.3. **Không** theo hướng `p_map`. Đóng góp DFKM tái định khung thành ổn định + bỏ siêu tham số (§3). Đi thẳng M1/M2. |
| Trần oracle `≥ +1 pp` | Trần §8.3 không tổng quát sang backbone này. Mở lại hướng `p_map`; `λ` học được trở thành ứng viên accuracy chính đáng. |
| Accuracy biến thiên mạnh theo `m` | **Bất ngờ có giá trị** — mâu thuẫn §8.3, phải điều tra trước khi đi tiếp. |

### Giai đoạn 2 — Layer mới + unit test (0 GPU-h)

File riêng `cnn_poolings/pooling_layers/dfkm_pooling.py`, **không sửa
`fzooling.py`** (giữ baseline bất khả xâm phạm). Đặc tả ở §7, test ở §8.

### Giai đoạn 3 — Đăng ký cơ chế + lối thoát

Tạo `MECHANISMS.md` theo `PROMPT.md` §4a: mỗi cơ chế ghi nghẽn nhắm tới, công
thức + shape, số tham số thêm, FLOPs, VRAM đỉnh, **dự đoán định lượng**.

Đăng ký 3 trong hạn mức 6: `E1` (membership entropy thuần), `M1` (affine cụm),
`M2` (trọng số không gian âm). Chạy trên **seed sàng, chỉ nhìn validation**.

### Giai đoạn 4 — Control + xác nhận

Control bắt buộc (`PROMPT.md` §4b), matched params/FLOPs — **không có phần này
thì không được quy công cho FCM**: routing ngẫu nhiên cố định; routing đều
(uniform); SE thuần sau avg-pool; conv stride-2 cùng ngân sách tham số.

Xác nhận theo `PROMPT.md` §5c: seed `200..219` chưa từng dùng, test set đã khóa,
mở **đúng một lần**. Báo CI, p, Wilcoxon, **McNemar**, train–test gap, params, FLOPs.

---

## 7. Đặc tả layer `DFKMPooling`

Kế thừa `Fzooling`; chỉ thay khối tính membership và thêm aux loss.

```python
DFKMPooling(
    num_clusters=3, pool_size=(2,2), strides=None, padding='VALID',
    p_inits=None, p_min=1e-4, p_max=2e1,
    membership_mode='entropy',   # 'fcm' (tương thích ngược) | 'entropy' (DFKM Eq. 31)
    m=2.0,                       # chỉ dùng khi mode='fcm'
    lambda_init=None,            # None → hiệu chỉnh từ batch đầu
    lambda_learnable=True,
    lambda_min=1e-3, lambda_max=1e3,
    scale_norm='mean',           # 'none' (trung thành DFKM) | 'mean' (khôi phục bất biến tỉ lệ)
    aux_loss_weight=0.0,         # β; 0.0 để ablation sạch
    fzool_type='wavgf',
)
```

**Membership.** `D_k = ‖x − c_k‖²` (bình phương, khớp DFKM Eq. 8).

```
scale_norm='none' :  u = softmax(−D / λ)
scale_norm='mean' :  u = softmax(−D / (λ · mean_k(D) + ε))
membership_mode='fcm' : u = softmax(−q·log d),  q = 2/(m−1)   [đường cũ, giữ nguyên]
```

**Tham số hoá `λ`.** Học trong log-space để đi qua nhiều bậc độ lớn:
`λ = clip(exp(λ_raw), λ_min, λ_max)`. Khởi tạo `λ_init = mean_k(D)` trên batch
đầu ⇒ argument softmax cỡ `O(1)`, và layer **xuất phát gần điểm vận hành `m=2`**
của bài gốc thay vì một chỗ ngẫu nhiên.

**Aux loss** (chỉ khi `β > 0`), đúng dạng `J2` của DFKM Eq. 14:
```python
self.add_loss(beta * tf.reduce_mean(
    tf.reduce_sum(u * D, -1) / lam + tf.reduce_sum(u * tf.math.log(u + eps), -1)))
```

**Bất biến phải giữ:** dùng lại `normalised_lp_pool` và `window_validity` của
[lp_core.py](cnn_poolings/pooling_layers/lp_core.py) nguyên trạng — miền log đã
sửa lỗi sàn `ε^(1/p)`, không được viết lại.

---

## 8. Kế hoạch kiểm thử

### 8.1. Unit test / bất biến

`PROMPT.md` §5d: *"Cơ chế mới phải có test riêng cho bất biến của nó, và phải
chứng minh test đó fail trên mã trước khi thêm."* Cột cuối đánh dấu test nào
phải chứng minh fail trước.

| # | Test | Bất biến được bảo vệ | Fail trên mã cũ? |
|---|---|---|---|
| 1 | `fcm_mode_matches_fzooling_exactly` | Cùng trọng số, mode `fcm` ⇒ output trùng `Fzooling`. **Chốt chặn hồi quy.** | — |
| 2 | `memberships_sum_to_one` | `Σ_k u_k = 1`, `u ∈ [0,1]`, cả 2 mode | — |
| 3 | `fcm_is_scale_invariant` | `x → αx` ⇒ `u` không đổi (tính chất FCM) | — |
| 4 | `entropy_raw_is_not_scale_invariant` | **Khẳng định `u` CÓ đổi** — ghi nhận hazard §2 bằng test, không bằng lời | — |
| 5 | `entropy_normalised_restores_invariance` | `scale_norm='mean'` khôi phục bất biến | ✔ cơ chế mới |
| 6 | `permutation_invariance` | Hoán vị đồng thời `(c_k, p_k, γ_k, β_k)` ⇒ output không đổi. Đây là **lỗi P0 cũ** của v2 | ✔ |
| 7 | `forward_backward_finite_at_a_center` | Pixel nằm đúng trên center (`d=0`) không sinh NaN | — |
| 8 | `finite_at_lambda_clamps` | `λ` tại cả hai biên clamp vẫn hữu hạn | ✔ cơ chế mới |
| 9 | `fcm_membership_saturates_at_small_m` | Khi `m→1`: entropy của `u`→0 và ‖grad centers‖→0; mode `entropy` **không** bị. Test hoá V2 §1 | ✔ |
| 10 | `lambda_is_learnable` | Sau 1 bước, `λ` đổi giá trị và gradient khác 0 | ✔ cơ chế mới |
| 11 | `uniform_membership_reduces_to_fixed_lp` | `λ→λ_max` ⇒ `u` đều ⇒ output = Lp cố định với `p = mean(p_k)`. **Ablation sạch** | ✔ |
| 12 | `aux_loss_zero_when_beta_zero` | `β=0` ⇒ `layer.losses` rỗng; ablation không rò rỉ | ✔ cơ chế mới |
| 13 | `aux_loss_feeds_centers_gradient` | `β>0` ⇒ ‖grad centers‖ tăng bậc độ lớn so với `β=0`. Định lượng hoá §3.3 | ✔ |
| 14 | `config_round_trip` | `get_config`/`from_config` + `save`/`load` giữ mọi khoá mới | — |
| 15 | `padding_same_matches_valid_on_interior` | Biên `SAME` không làm lệch phần trong | — |
| 16 | `shapes_across_pool_configs` | Nhiều `pool_size`/`strides`/`C` | — |

Chạy sau **mỗi** thay đổi layer, kèm bộ test split ở §0.2.

### 8.2. Integration / smoke

- Layer cắm được vào `create_lenet5` và `create_mini_alexnet` qua
  `pool_type='dfkm'` (thêm nhánh vào cả hai builder + export ở
  `pooling_layers/__init__.py`).
- Train 2-3 epoch trên ~500 mẫu MNIST: loss giảm, không NaN.
- **Pre-flight VRAM 1 batch** trước khi cam kết M2 (`PROMPT.md` §4a: ràng buộc
  cứng 1.72 GB, STL-10 đã OOM ở cả batch 8).
- `λ` thật sự dịch chuyển trong lúc train — log qua callback kiểu
  [`PMonitorCallback`](cnn_poolings/callbacks.py), mở rộng để bắt cả `lambda_raw`.

### 8.3. Đo cơ chế (rẻ, tín hiệu cao — làm TRƯỚC khi đo accuracy)

Bài học lớn nhất từ `ADAPTIVE_V2_REVIEW.md`: accuracy chìm trong nhiễu
(`σ_paired = 1.46 pp`, cần ~71 seed), còn **phép đo cơ chế thì không**. §8.1 dùng
`out_delta` phát hiện nghẽn chỉ trong vài phút, trong khi sweep accuracy 20 seed
vẫn cho CI chứa 0.

Đo trên **một** batch thật, vài phút:

| Đại lượng | Cách đo | Ngưỡng đáng đi tiếp |
|---|---|---|
| `out_delta` | Đổi output khi thay `u` bằng **uniform** | `< 1%` ⇒ membership vô nghĩa, dừng arm |
| `H(u)/log K` | Entropy chuẩn hoá của membership | Sập về 0 hoặc bám 1 đều là suy biến |
| ‖grad centers‖ | GradientTape | So với mốc `1.1e-4` / `9.9e-4` ở §8.1 |
| ‖grad λ_raw‖ | GradientTape | `≈0` ⇒ `λ` chỉ là hằng số trá hình |
| dải `p_map` + CV | Như §8.1 | CV `< 1%` ⇒ lặp lại nghẽn cũ |

### 8.4. Giao thức thực nghiệm

Theo `PROMPT.md` §5 — không có ngoại lệ:

- **Sàng**: seed `100..119`, **chỉ nhìn validation**; runner phải **không tính**
  test ở chế độ sàng (bịt bằng mã, không bằng kỷ luật).
- **Xác nhận**: seed `200..219`, test đã khóa, mở **một lần**.
- Lịch LR **cố định** cho mọi arm (cùng ngân sách tối ưu hoá) — đây đúng là lỗi
  đã bẩn kết quả v2 (§2: `ReduceLROnPlateau` cắt LR của V2 sớm hơn baseline 7 epoch).
- Mỗi lần đổi **một** yếu tố.
- Mọi CSV có `dataset/backbone/seed/split_id/config_hash/n_params/flops`, ghi
  tăng dần, không ghi đè.

**Endpoint tỷ lệ phân kỳ (§3.2)** cần thống kê riêng, không dùng t-test:
tỷ lệ + CI Clopper–Pearson, so sánh bằng **Fisher exact**. Điều kiện để đo được:
phải có vùng thực sự phân kỳ ⇒ dùng chính sweep `m ∈ {1.1, 1.25}` ở §6/1.2 làm
điều kiện stress.

---

## 9. Ngân sách

Mốc thật (`PROMPT.md` §0b), Mini-AlexNet / Imagenette 32×32 / 50 epoch / batch 32:
`mavg` 709 s/seed. Sau khi cắt epoch (§0.4) ước ~525 s ≈ 8.75 phút.

| Hạng mục | Arm × seed | Ước tính |
|---|---:|---:|
| G0.3 sàn nhiễu | 2 × 5 + 3 lặp | ~2 h |
| G1.1 trần oracle | 3 × 5 | ~2 h |
| G1.2 quét `m` | 6 × 5 | ~4.5 h |
| G3 sàng E1/M1/M2 | 3 × `n` (chốt ở §0.3) | ~4-11 h |
| G4 control §4b | 4 × `n` | ~6-15 h |
| G4 xác nhận | 8 × 20 | ~24 h |
| | **Tổng** | **~43-59 h** |

Vừa khít hạn mức `B = 60 GPU-hours`. **Giữ vòng lặp seed trong một tiến trình** —
XLA compile 4 phút 4 giây/tiến trình, 80 tiến trình riêng lẻ tốn thêm ~5.3 h thuần.

Nếu §0.3 chốt `n` cho `Δ = 5 pp` (`n ≈ 4-5`) thì compute dư nên dồn vào
**control**, không vào seed (`PROMPT.md` §2).

---

## 10. Tiêu chí quyết định và điều kiện dừng

**Điều kiện chấp nhận** (`PROMPT.md`, không được nới): hiệu paired so với **cả**
`mmax` **và** `mavg`, **lower bound CI 95% > 0** cho cả hai, trên test đã khóa
với seed xác nhận.

**Không được** nói "tăng ít nhất 5 pp" trừ khi lower bound CI `> +5 pp`.

**Kết quả âm là kết thúc hợp lệ.** Hết ngân sách mà không arm nào vượt: báo arm
tốt nhất kèm CI và dừng. Không tự mở rộng phạm vi.

Riêng kế hoạch này có một kết cục âm **vẫn đáng báo cáo**: nếu §6/1.1 xác nhận
trần oracle `< +1 pp`, thì phát biểu đúng là:

> Cơ chế entropy regularization của DFKM loại bỏ được siêu tham số `m` và cải
> thiện ổn định số học của FCM pooling, nhưng **không** chuyển thành cải thiện
> accuracy, vì trong kiến trúc này membership chỉ tác động qua số mũ Lp — một
> đại lượng đã đo được là mạng không nhạy cảm trong dải dùng được.

Đây là một đóng góp khoa học thật, có bằng chứng, và trung thực hơn nhiều so với
việc bán một cải thiện +0.5 pp có CI chứa 0.

---

## 11. Rủi ro

| Rủi ro | Mức | Giảm thiểu |
|---|---|---|
| Port ngây thơ đâm trần §8.3 | **Cao** — đã đo | Cổng chặn §6/G1 trước khi tiêu ngân sách |
| DFKM mất bất biến tỉ lệ, `u` suy biến khi feature trôi | Cao | `scale_norm='mean'` mặc định; test #3-#5 |
| BN sau pooling hấp thụ hiệu ứng affine M1 | Trung bình (`PROMPT.md` §3b) | Bắt buộc arm không-BN để tách |
| M2 vượt VRAM 1.72 GB | Trung bình | Pre-flight 1 batch trước khi cam kết |
| Nhiễu phi tất định nuốt hiệu | **Cao** — `σ_nondet` tới 0.72 pp | Đo §0.3 trước; ưu tiên endpoint cơ chế (§8.3) và tỷ lệ phân kỳ (§3.2) |
| Thắng nhờ thêm tham số, không nhờ FCM | Cao | Control §4b matched params/FLOPs — bắt buộc |
| `λ` học được hội tụ về đúng điểm `m=2` | Trung bình | Vẫn là kết quả có giá trị: chứng minh `m=2` của bài gốc là lựa chọn tốt, bằng dữ liệu thay vì thông lệ |

---

## 12. Thứ tự bắt đầu

1. **§0.2** — sửa split (lỗi nặng nhất, còn nguyên trong `data.py`)
2. **§0.1** — khôi phục runner từ git
3. **§0.3** — sàn nhiễu, chốt `n`, báo trước khi sweep
4. **§0.4** — cắt epoch
5. **§6/G1** — cổng chặn: trần oracle + quét `m`
6. Chỉ khi qua cổng: **§7** layer + **§8.1** test, rồi mới tới sweep

Báo sàn nhiễu, `n` đã chốt và kết quả cổng chặn **trước** khi chạy bất kỳ sweep
tìm kiếm nào.
