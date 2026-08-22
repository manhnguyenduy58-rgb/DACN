# Đối chiếu bản port với bài báo DFKM gốc

**Ngày:** 2026-08-21. **Nguồn:** `Bài báo cải tiến/zhang2020.pdf` — Rui Zhang,
Xuelong Li, Hongyuan Zhang, Feiping Nie, *"Deep Fuzzy K-Means with Adaptive Loss
and Entropy Regularization"*, IEEE TFS, DOI 10.1109/TFUZZ.2019.2945232.

Văn bản được trích bằng script tự viết (`zlib` + regex, không cài thêm gói).
Ký hiệu toán bị mất trong quá trình trích; các trích dẫn dưới đây là văn xuôi
nguyên văn, còn công thức đối chiếu theo số hiệu phương trình.

---

## 1. DFKM dùng cho lớp nào của CNN

**Không lớp nào. DFKM không phải phương pháp CNN.**

Bằng chứng đếm từ khoá trên toàn văn:

| từ khoá | số lần xuất hiện |
|---|---|
| `clustering` | 216 |
| `auto-encoder` | 48 |
| `entropy` | 30 |
| **`convolutional`** | **0** |
| **`pooling`** | **0** |
| **`fuzzifier`** | **0** |

Index Terms của bài: *"unsupervised embedded clustering, deep neural network,
**auto-encoder**, robust fuzzy k-means, image segmentation."*

Kiến trúc thực tế (§III-C, §V-F):
- Auto-encoder **kết nối đầy đủ**, 5 lớp, kích hoạt `tanh`
- Tiền huấn luyện theo kiểu stacked: sub-network `500-300-500`
- Phân cụm diễn ra trên **mã tiềm ẩn** (bottleneck của encoder) — một vector cho
  mỗi ảnh, tại **đúng một vị trí** trong mạng

Bài có nhắc tới convolution đúng một lần, như một khả năng chưa dùng:
> *"Note that we can apply any layers to our model such as convolution layer,
> dropout layer, long short term memory(LSTM) and etc."*

Nghĩa là: đưa cơ chế DFKM vào tầng pooling của CNN **là việc của kế hoạch này**,
không phải điều DFKM đã làm. Không có kết quả nào trong bài gốc bảo chứng cho
việc đó.

---

## 2. Bốn khác biệt cấu trúc giữa DFKM và bản port

| | DFKM (bài gốc) | Bản port `DFKMPooling` |
|---|---|---|
| **Nhiệm vụ** | phân cụm **không giám sát** | phân loại **có giám sát** |
| **Thước đo** | ACC, Purity, NMI (chỉ số phân cụm) | val accuracy |
| **Kiến trúc** | auto-encoder FC 5 lớp | CNN `mini_alexnet` |
| **Vị trí cơ chế** | mã tiềm ẩn, **1 vị trí**, 1 vector/ảnh | **mọi tầng pooling**, mỗi cửa sổ 2×2 |
| **Hàm mục tiêu** | `J1` tái tạo + `γ·J2` phân cụm + chính quy | cross-entropy (+ `β·J2` khi bật) |
| **Cập nhật `U`** | **nghiệm dạng đóng** (Eq. 31) | gradient, end-to-end |
| **Cập nhật `C`** | **nghiệm dạng đóng** (Eq. 28) | gradient, end-to-end |
| **Cập nhật `W`** | SGD, xen kẽ với hai bước trên | gradient, đồng thời |
| **`λ` (nhiệt độ entropy)** | **siêu tham số cố định, dò lưới** | **học được qua backprop** |
| **Adaptive loss** | **đóng góp cốt lõi** (nội suy ℓ21 ↔ Frobenius) | **không cài đặt** |

Trích nguyên văn xác nhận:
> *"the corresponding membership and centroid matrices are updated by
> **close-form solutions rather than SGD**"* (Abstract)

> *"We use **grid search** to determine the values of these parameters."* (§V-F)

> *"In sum, there are **6 tuning hyper-parameters**"* (§V-F)

---

## 3. Ba tuyên bố trong kế hoạch bị bài gốc phản bác

### 3.1. "λ học được qua backprop → đóng Future work về `m` cố định" — SAI

`DFKM_POOLING_PLAN.md` §3.1 viết: *"`λ` học được qua backprop thay vì chọn tay.
Trực tiếp đóng Future work của bài gốc."*

**DFKM không học `λ`.** Nó là tham số đầu vào của Algorithm 2, chọn bằng dò lưới,
và còn *giảm dần theo lịch* trong lúc huấn luyện để bảo đảm hội tụ. Việc cho `λ`
học được là **sáng kiến của kế hoạch này**, không phải của DFKM.

Hệ quả: đo được `‖grad λ_raw‖ ≈ 1e-7` (§8.3) — "λ là hằng số trá hình" — thực ra
**trùng với thiết kế của bài gốc**, nơi λ đúng là hằng số. Đây không phải lỗi cài
đặt; đó là dấu hiệu rằng giả định "λ học được" chưa bao giờ có cơ sở từ bài gốc.

### 3.2. "DFKM bỏ siêu tham số" — SAI theo hướng ngược lại

DFKM có **6 siêu tham số** phải dò lưới, nhiều hơn FCM pooling (chỉ có `m` và `K`).
DFKM thay `m` bằng `γ`, chứ không loại bỏ việc tinh chỉnh.

### 3.3. "Đóng góp DFKM = entropy regularization" — THIẾU một nửa

Tiêu đề bài là *"**Adaptive Loss** and Entropy Regularization"*. Adaptive loss
(§III-A) là đóng góp được liệt kê **trước**, dùng để chống nhiễu ngoại lai bằng
cách nội suy giữa ℓ21-norm và Frobenius-norm. Bản port **không cài phần này**.

Nghĩa là bản port lấy một nửa cơ chế của DFKM, bỏ nửa còn lại.

---

## 4. Bản port có đúng không

**Công thức membership: ĐÚNG.**

Eq. 31 của bài: `u_ij = exp(−‖x_i − c_j‖²/λ) / Σ_j exp(−‖x_i − c_j‖²/λ)`
Bản cài: `softmax(−d²/λ)` trong [dfkm_pooling.py](cnn_poolings/pooling_layers/dfkm_pooling.py#L183)
Có 23/23 test kiểm chứng, gồm cả tính đúng ở `d²=0`.

**Aux loss `J2`: đúng về nghiệm, khác về thang.**

Eq. 8:      `Σ u·d² + λ·Σ u·log u`
Bản cài:    `Σ u·d²/λ + Σ u·log u`

Hai vế chênh nhau đúng hệ số `1/λ` nên **cùng một nghiệm cực tiểu** — softmax vẫn
đúng.

**Nhưng có một mâu thuẫn thật sự về thang.** Dưới `scale_norm='mean'` (cấu hình
của mọi arm DFKM), membership dùng mẫu số `λ·mean(d²)`:

```python
denom = lam * (tf.reduce_mean(sq, axis=-1, keepdims=True) + eps)   # membership
```

còn aux loss lại chia cho `λ` trần:

```python
tf.reduce_sum(u * sq, axis=-1) / lam                                # aux loss
```

Nghĩa là `scale_norm='mean'` khôi phục bất biến tỉ lệ cho **membership** nhưng
**không** cho aux loss. Số hạng khoảng cách của aux loss tỉ lệ với **bình phương
biên độ kích hoạt**, trong khi entropy bị chặn bởi `log K`. Đo trên dữ liệu ngẫu
nhiên (K=3, β=0.1):

| biên độ | `mean(d²)` | aux loss | tỉ lệ aux/CE |
|---|---|---|---|
| 1 | 13.5 | 1.21 | 0.5× |
| 5 | 305.8 | 30.4 | **13.2×** |
| 20 | 4786.8 | 478.5 | **207.8×** |

**Giả thuyết này đã được kiểm chứng và BÁC BỎ.** Tôi dự đoán biên độ sẽ tăng
trong lúc huấn luyện khiến aux loss áp đảo cross-entropy. Đo 12 epoch trên
`mini_alexnet` + Imagenette thật:

| epoch | CE | aux | \|aux\|/CE | `act_std` | `mean(d²)` | val_acc |
|---|---|---|---|---|---|---|
| 1 | 2.542 | −0.473 | 0.19× | 0.028 | 0.77 | 10.08 |
| 4 | 2.822 | −0.614 | 0.22× | 0.035 | 0.27 | 33.06 |
| 8 | 1.455 | −0.641 | 0.44× | 0.030 | 0.19 | 47.55 |
| 12 | 0.907 | −0.633 | 0.70× | 0.035 | 0.22 | 55.02 |

**Biên độ không hề tăng** — `act_std` giữ nguyên 0.026–0.041 suốt quá trình, vì
BatchNorm sau mỗi tầng pooling giữ nó lại. `mean(d²)` cũng đứng yên ở 0.19–0.77.
`|aux|/CE` tăng từ 0.19× lên 0.70× **chỉ vì CE giảm** (2.54 → 0.91), không phải
vì aux tăng — aux đứng yên quanh −0.63.

Kết luận: mâu thuẫn thang là **lỗi có thật trong mã** (aux loss không bất biến
tỉ lệ trong khi membership thì có), nhưng **không phải nguyên nhân** của −8.95 pp
trong cấu hình này. Ghi lại để không ai kết luận nhầm từ bảng mô phỏng ở trên.

### 4.1. Phát hiện thật: membership gần như ĐỀU

Cùng phép đo trên lại lộ ra điều quan trọng hơn. Số hạng entropy trong aux loss
chính là `Σ_k u_k·log u_k = −H(u)`. Đo được:

| | giá trị |
|---|---|
| số hạng entropy (mỗi tầng, lúc khởi tạo) | −2.297, −2.299, −2.301 |
| số hạng entropy (trung bình, suốt 12 epoch) | ≈ −2.30 |
| `log K` với `K = 10` | **2.3026** |
| **`H/log K`** | **≈ 0.997** |

Membership đạt **99.7% entropy cực đại** — tức là gần như **đều tuyệt đối**
(`u_k ≈ 1/10` với mọi `k`), và **giữ nguyên như vậy suốt quá trình huấn luyện**.

Hệ quả trực tiếp: `p_map = Σ_k u_k·p_k ≈ (1/K)·Σ_k p_k = mean(p_k)`, một **hằng
số**. Nghĩa là tầng `DFKMPooling` thoái hoá thành **Lp pooling với số mũ cố
định**. Toàn bộ cơ chế DFKM — khoảng cách tới tâm cụm, entropy, `λ` — không
truyền được thông tin nào ra đầu ra.

**Vì sao đều đến vậy.** Dưới `scale_norm='mean'`, đối số softmax là
`−d²_k / (λ·mean_k(d²))`, trung bình bằng −1 với mọi vị trí. Độ tản của nó phụ
thuộc `d²_k` biến thiên bao nhiêu giữa `K = 10` tâm. Trong không gian nhiều
chiều (C = 96, 256 kênh), khoảng cách tới các tâm ngẫu nhiên **tập trung** —
mọi điểm gần như cách đều mọi tâm. Đối số softmax do đó gần như bằng nhau, và
softmax của các giá trị bằng nhau là phân bố đều.

Đây là hiện tượng cổ điển của số chiều cao, và nó giải thích **cả ba** kết quả
cùng lúc:

- **`dfkm` chỉ +0.88 pp** — vì nó gần như là Lp pooling số mũ cố định. Không phải
  cơ chế thất bại, mà là cơ chế **không được kích hoạt**.
- **`‖grad λ_raw‖ ≈ 1e-7`** — `λ` chỉ đổi độ sắc của một softmax vốn đã phẳng và
  bị hằng-số-hoá ở đầu ra; không có gradient nào tới được nó.
- **`out_delta < 1%`** cho mọi arm — hệ quả tất yếu khi `p_map` gần như hằng.

Và giải thích luôn vì sao **`dfkm_aux` thua**: aux loss cộng thêm số hạng
`Σ u_k·d²_k` kéo đặc trưng về phía tâm cụm — một mục tiêu **nén** — trong khi
membership đều nghĩa là việc nén đó **không đổi lại được lợi ích nào** ở đầu ra.
Trả giá mà không nhận được gì.

**Thiếu sót thực sự: không có số hạng tái tạo `J1`.**

Đây là điểm quan trọng nhất. Trong DFKM, `J2` (kéo đặc trưng về tâm cụm) luôn bị
`J1` (tái tạo được dữ liệu gốc) **giữ đối trọng**. Bài nói rõ:

> *"if we set [γ] large value, i.e., small [reconstruction weight], then the
> proposed model will have unsatisfactory performance due to poor reconstruction"*

> *"The term [J1] is also able to prevent the auto-encoder generate a trivial map."*

Bản port cộng `J2` lên cross-entropy mà **không có `J1`**. Đối trọng biến mất.

---

## 5. Vì sao kết quả ra như đã đo

### 5.1. `dfkm_aux` thua −8.95 pp (0/12 seed)

Ba nguyên nhân cộng dồn, xếp theo mức độ chắc chắn:

1. **Mất đối trọng `J1`.** `J2` là mục tiêu *nén*: nó kéo đặc trưng về tâm cụm,
   giảm phương sai trong cụm. Trong DFKM điều đó vô hại vì `J1` bắt biểu diễn
   phải tái tạo được dữ liệu. Bỏ `J1` đi thì không còn gì ngăn biểu diễn co lại
   theo hướng không phục vụ phân loại. Quan sát khớp: overfit gap 45.0 so với
   ~35 của mọi arm khác — train 98.9% mà val 53.6%.

2. **Tối ưu đồng thời thay vì xen kẽ.** DFKM bảo đảm hàm mục tiêu **giảm đơn
   điệu** nhờ block coordinate descent: `U`, `C` nhảy thẳng tới cực tiểu dạng
   đóng, rồi `W` mới đi một bước SGD. Bản port cho cả ba cùng trôi theo gradient
   nên không có bảo đảm giảm trên bất kỳ mục tiêu nào; `C` đuổi theo đặc trưng
   trong khi đặc trưng đuổi theo `C`, đồng thời cả hai bị cross-entropy kéo đi
   hướng khác.

3. **Phân cụm cửa sổ 2×2 không có nghĩa như phân cụm mã tiềm ẩn.** DFKM phân cụm
   một vector biểu diễn **cả ảnh** — các cụm tương ứng với lớp ngữ nghĩa. Bản port
   phân cụm từng cửa sổ 2×2 của feature map. Không có lý do gì để các mảnh cục bộ
   đó tạo thành cụm có ý nghĩa, nên `J2` tối ưu một cấu trúc không tồn tại.

Chẩn đoán §8.3 đã thấy `‖grad centers‖` tăng từ ~7e-6 lên ~9e-2 (~1.3e4×) khi bật
aux loss. Lúc đó tôi đọc là "cơ chế được kích hoạt". Đối chiếu với bài gốc cho
cách đọc đúng: gradient từ nhánh phụ lớn hơn nhánh chính **bốn bậc độ lớn**, và
trong DFKM sự chênh lệch đó được `J1` cùng lịch cập nhật xen kẽ kiềm chế — ở đây
thì không.

### 5.2. `dfkm` (E1) chỉ +0.88 pp, CI chứa 0

Trong DFKM, **membership CHÍNH LÀ đầu ra** — ma trận `U` là kết quả phân cụm, là
thứ được chấm điểm bằng ACC/Purity/NMI. Cơ chế entropy tác động trực tiếp lên
đại lượng cần đo.

Trong FCM pooling, membership chỉ dùng để **chọn số mũ**: `p_map = Σ_k u_k·p_k`,
rồi `p_map` vào Lp pooling. Trần §8.3 chặn ở đây: `p_map` là tổ hợp lồi nên kẹt
trong `[min p_k, max p_k]`, và mọi `M_p(x)` kẹt trong `[min(x), max(x)]`. Dù
membership có tốt đến đâu, ảnh hưởng lên đầu ra vẫn bị chặn — đo được `out_delta
< 1%` cho mọi arm.

Nói gọn: cơ chế được port vào một vị trí mà nó **không thể làm việc nó vốn làm**.

### 5.3. Vì sao `λ` không học được (`‖grad‖` ~1e-7)

Với `β=0`, `λ` chỉ ảnh hưởng đầu ra qua `u → p_map = Σ u_k p_k`. Đạo hàm
`dp_map = Σ_k du_k·(p_k − p̄)` tỉ lệ với **độ lệch** của `p_k`. Với `p_inits =
4.0 ± 0.1`, độ lệch ≈ 0.1 nên gradient gần như triệt tiêu trước khi tới `λ`.

Đây là hệ quả trực tiếp của trần §8.3, và nó cũng cho thấy vì sao bài gốc không
cần học `λ`: trong DFKM `λ` điều khiển trực tiếp độ sắc của kết quả cuối, nên dò
lưới là đủ và tự nhiên.

---

## 6. Kết luận

**Bản port đúng ở mức công thức, sai ở mức phương pháp.**

Cụ thể:
- Membership `softmax(−d²/λ)` cài đúng Eq. 31 ✅
- `J2` đúng nghiệm cực tiểu, lệch thang `1/λ` ⚠️
- Thiếu adaptive loss (một nửa đóng góp của bài) ❌
- Thiếu `J1` tái tạo — mất đối trọng cho `J2` ❌
- Thay cập nhật dạng đóng xen kẽ bằng gradient đồng thời ❌
- Cho `λ` học được, trong khi bài gốc cố định nó ❌

Kết quả âm đo được **không bác bỏ DFKM**. Nó cho thấy: lấy một công thức
membership ra khỏi bài toán phân cụm không giám sát trên mã tiềm ẩn, rồi đặt vào
tầng pooling của CNN phân loại có giám sát, thì cơ chế mất đi thứ làm nó hoạt
động — và bị trần §8.3 chặn phần còn lại.

### Điều này có cứu được kết quả không

Không, và không nên cố. Ba lý do:

1. **Trần §8.3 độc lập với chất lượng membership.** Đã đo `oracle_global` và
   `oracle_conv` (bộ định tuyến số mũ lý tưởng) chỉ cho +0.14 và +0.42 pp. Kể cả
   membership hoàn hảo cũng không vượt được trần. Sửa cho giống DFKM hơn không
   chạm tới ràng buộc này.

2. **`PROMPT.md` §10 cấm mở rộng phạm vi** để săn kết quả dương sau khi đã có kết
   quả âm. Thêm `J1`, adaptive loss, hay lịch cập nhật xen kẽ là bốn cơ chế mới —
   vượt hạn mức 6 khe (đã dùng 4).

3. **Giá trị khoa học nằm ở chính phát hiện này.** Câu trả lời cho *"port cơ chế
   DFKM vào FCM pooling có giải quyết được vấn đề `m` cố định không"* là: **không,
   và lý do là `m` không phải nút thắt** — cộng thêm lý do thứ hai vừa tìm ra:
   **cơ chế DFKM không chuyển được sang vị trí này** vì nó vốn được thiết kế cho
   một bài toán khác hẳn.

### Nếu vẫn muốn theo tiếp (ngoài phạm vi hiện tại)

Hướng trung thực duy nhất là port DFKM **đúng như bài gốc**: auto-encoder, phân
cụm không giám sát trên mã tiềm ẩn, có `J1`, có adaptive loss, cập nhật xen kẽ
dạng đóng, đo bằng ACC/Purity/NMI trên các tập của bài (COIL20, ORL, USPS...).
Đó là **tái lập bài gốc**, không phải cải tiến bài gốc FCM pooling — và phải báo
cáo đúng như vậy.
