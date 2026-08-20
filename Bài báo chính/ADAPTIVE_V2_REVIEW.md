# Review và chẩn đoán Adaptive-K V2

Ngày rà soát: 2026-08-10

## 1. Kết luận ngắn

`adaptive_k_v2` chưa được chứng minh là kém hơn baseline về mặt thống kê, nhưng
phiên bản dùng trong các lần huấn luyện LeNet-5 có hai lỗi triển khai nghiêm
trọng và một cấu hình tối ưu hóa không phù hợp:

1. Mask cắt cluster theo **index** trong khi centers bị shuffle. Cluster mạnh
   nhất có thể bị loại chỉ vì mang index cao.
2. `u / max(sum(u), 1e-6)` không còn chuẩn hóa về tổng 1 khi mass sau mask nhỏ
   hơn `1e-6`. Khi đó `p_map` có thể gần 0 và phép lũy thừa `1/p_map` có thể trả
   `inf`.
3. `q=6` và lịch anneal `T: 1.0 -> 0.1` được hiệu chỉnh từ Mini-AlexNet nhưng
   được dùng nguyên xi cho LeNet-5 có chỉ 6/16 kênh. V2 bị giảm learning rate ở
   epoch 10, sớm hơn baseline 7 epoch.

Bản sửa hiện tại giải quyết (1), (2), và mặc định không anneal location-mode.
Các thay đổi `exp(H)`, q, center initialization và auxiliary loss chưa được trộn
vào cùng bản sửa để có thể xác định đúng tác động của từng yếu tố.

## 2. Đọc đúng các kết quả đã có

| Backbone / run | Mmax | Mavg | Adaptive V2 | Nhận xét |
|---|---:|---:|---:|---|
| Mini-AlexNet, seed 42 | 77.03% | 76.97% | **77.19%** | V2 cao nhất 0.22 pp; chỉ là nhiễu một seed |
| LeNet-5, run A | 59.15% | **59.43%** | 58.56% | V2 thấp hơn Mavg 0.87 pp |
| LeNet-5, run B | 59.81% | **59.98%** | 59.45% | V2 thấp hơn Mavg 0.53 pp |

Hai run LeNet có cùng seed danh nghĩa nhưng mỗi phương pháp dao động khoảng
0.55-0.89 pp. Vì vậy khoảng thua 0.53-0.87 pp chưa vượt qua nhiễu thực nghiệm.
CSV/JSON/H5/log gốc hiện không còn trong workspace; số LeNet được khôi phục từ
lịch sử phiên chạy, còn số Mini-AlexNet nằm trong `PROJECT_REPORT.md`.

Trong run A, dấu hiệu trực tiếp nhất là bất ổn validation:

- Epoch 9-10, train accuracy V2 gần bằng Mavg: 61.90/62.86% so với
  61.87/62.83%.
- Val accuracy V2 chỉ 54.57/54.00%, so với 58.18/58.55% của Mavg.
- `ReduceLROnPlateau` giảm LR của V2 ở epoch 10; baseline đến epoch 17 mới giảm.
- Sau khi LR giảm, val accuracy V2 nhảy từ 54.00% lên 58.89%.

Đây là dấu hiệu toán tử pooling/optimization đang dịch chuyển quá mạnh, không
phải bằng chứng rằng V2 không đủ khả năng fit dữ liệu.

## 3. Nguyên nhân theo mức ưu tiên

### P0 — Mask không bất biến với hoán vị cluster

FCM clusters không có thứ tự tự nhiên. Hoán vị đồng thời `(center_k, p_k)` phải
giữ nguyên output. Mask cũ dùng `tf.range(K)` nên vi phạm invariant này.

Phản ví dụ: membership one-hot tại cluster 9, `Ksoft=2.27`, `T=0.1` cho
`mask_9 ~= 4e-32`. Mask cũ gần như xóa toàn bộ cluster mạnh nhất. Mask mới xếp
hạng membership tại từng vị trí và giữ rank 0 trước.

### P0 — Guard chuẩn hóa làm `p_map` gần 0

Trong chính phản ví dụ trên, tổng membership sau công thức cũ chỉ khoảng
`4e-26`; `p_map` có thể khoảng `4e-25`. Với float32, Eq. 8 sau đó trả `inf` do
`1/p_map ~= 2.5e24`.

Helper mới chỉ chuẩn hóa khi mass đủ lớn; nếu mass bị underflow thì quay về
membership gốc. Membership luôn có tổng 1 và `p_map` vẫn là convex combination
của `p_k`.

### P1 — q quá sắc và bị lẫn với tác động adaptive-K

Baseline dùng `m=2` tương đương `q=2`; V2 dùng `q=6`, learnable q, normalization,
mask theo vị trí, center-init riêng và annealing. So sánh hiện tại vì vậy không
cô lập được tác động của adaptive K.

`q=6` làm membership sắc hơn, entropy/K thấp hơn và gradient qua softmax dễ bão
hòa. Giá trị này được chọn từ Mini-AlexNet 64/128/256 kênh, không nên mặc định
chuyển sang LeNet 6/16 kênh.

### P1 — Gradient tới q/centers gần như bị bỏ đói

Với Mavg, `p_map = sum(u_k * p_k)`. Các `p_k` khởi tạo quanh `4 +/- 0.1`; nếu
chúng bằng nhau, gradient từ `p_map` tới memberships, q và centers bằng 0. Số đo
cũ `CV(p_map)=0.6-4.2%` và output chỉ đổi khoảng 2-3% khi thay `p_map` bằng trung
bình không gian cho thấy routing FCM gần như trơ.

### P1 — Quantile initialization không phải clustering đa chiều

Center kiểu quantile có dạng
`(Q_k(x_1), Q_k(x_2), ..., Q_k(x_C))`. Đây thường là vector tổng hợp không tồn
tại trong dữ liệu và ép centers lên một đường đồng phân vị. Nên thử
`method='sample'` trước, sau đó mới thêm k-means++ và kiểm tra occupancy.

### P2 — Mapping H sang K bị đẩy cao

Mapping tuyến tính hiện tại cho effective support 2/3/5 thành K xấp xỉ
4.41/5.82/7.59. Mapping tự nhiên hơn là perplexity `exp(H)`, lần lượt cho đúng
2/3/5. Chỉ thử thay đổi này sau khi bản sửa rank-mask đã được kiểm chứng; nếu áp
dụng với index-mask cũ, K thấp hơn sẽ làm lỗi loại dominant cluster nặng hơn.

## 4. Đánh giá các phương án trong `tong_hop_loi_v2.docx`

- **Top-K theo membership:** đúng và đã áp dụng.
- **Bỏ chuẩn hóa lại membership:** không đúng. Eq. 6 cần weights tổng bằng 1;
  công thức chia lại ngay trong `p_map` thực chất tương đương renormalization.
- **Loại dead channels để sửa entropy:** chưa có bằng chứng. Khoảng cách được
  tính trên toàn vector C chiều; một channel chết không tự làm mọi khoảng cách
  bằng nhau.
- **Không anneal location-mode:** đúng và đã áp dụng mặc định.
- **`current_q()` clamp sai:** code hiện tại đã dùng `np.logaddexp`, lỗi này đã
  được sửa trước lần rà soát này.

## 5. Những thay đổi đã áp dụng

- `AdaptiveKFzoolingV2(mask_order='membership')` là mặc định mới;
  `mask_order='index'` chỉ để tái lập hành vi cũ.
- Thêm chuẩn hóa mask an toàn dùng chung cho V1/V2.
- `TemperatureAnnealing` bỏ qua location-mode mặc định;
  `include_location=True` chỉ dùng cho ablation có chủ ý.
- Thêm `mask_mode='none'` để giữ nguyên q/normalization/centers/p nhưng loại riêng
  adaptive mask khỏi thí nghiệm.
- Center quantile không còn bị shuffle trong rank-mask mode.
- Thêm 8 regression tests, gồm permutation invariance, dominant retention,
  underflow, config round-trip, no-mask exactness, forward/backward finite và V1
  frozen-path khớp Fzooling cố định.

## 6. Protocol huấn luyện lại theo thứ tự

Không nên thay q, K mapping, center-init và mask cùng lúc.

1. **Xác minh bản sửa P0:** cùng q=6, normalization và quantile-init; so
   `mask_mode='none'` với rank-mask ở `T=0.5` hoặc `1.0`, không anneal.
2. **Sweep q cố định trên LeNet:** `q in {2, 3, 4, 6}`, `learnable_q=False`.
   Chỉ bật learnable q sau khi chọn được vùng ổn định.
3. **Center-init:** so quantile với `method='sample'`; chỉ giữ run có occupancy
   hợp lý cho mọi center.
4. **K mapping:** sau cùng mới so linear-H với `exp(H)`.
5. **Tối thiểu 5 paired seeds/splits.** Báo mean, standard deviation, paired
   differences và confidence interval; không xếp hạng dựa trên một seed.
6. Dùng lịch LR cố định cho ablation hoặc restore best validation checkpoint.
   Không để `ReduceLROnPlateau` cấp ngân sách tối ưu hóa khác nhau mà không báo.
7. Không gộp CIFAR-10 test chính thức vào train/val nếu muốn so với benchmark.
8. Mỗi run phải có prefix chứa timestamp/seed/config hash để không ghi đè CSV,
   JSON, H5 và log.

Log thêm mỗi epoch: LR, q, K, temperature, min/max `p_map`, std `p_k`, gradient
norm của q/centers/p, center occupancy, và tỷ lệ output/gradient không hữu hạn.

## 7. Tiêu chí quyết định

Location-mode vẫn tính đủ K_max distances và còn thêm sort theo rank; nó không
tạo speed-up inference. Nếu sau paired multi-seed V2 không tăng accuracy/F1 có ý
nghĩa hoặc không cải thiện robustness/calibration, nên báo đây là kết quả âm tính
có bằng chứng thay vì gọi là cải tiến hiệu năng. Khi đó đóng góp đáng tin hơn là
phân tích vì sao entropy-adaptive masking không đem lại lợi ích cho FCM pooling.

## 8. Kết quả thực nghiệm (2026-08-12)

Protocol mục 6 đã được chạy trên LeNet-5 + CIFAR-10, 15 epoch, lịch LR cosine cố
định (không dùng `ReduceLROnPlateau`, để mọi arm nhận cùng ngân sách tối ưu hóa).
Kết luận: **không cấu hình `adaptive_k_v2` nào vượt `mavg` có ý nghĩa thống kê.**
Đây là kết quả âm tính đúng như mục 7 dự liệu, nhưng nay có các phép đo giải
thích nguyên nhân.

### 8.1. Nút thắt `p_k` — xác nhận và định lượng mục 3-P1

Mục 3-P1 dự đoán routing FCM gần như trơ. Phép đo trực tiếp xác nhận, và chỉ ra
cơ chế chính xác: `p_map = sum_k u_k p_k` là **tổ hợp lồi**, nên nó không bao giờ
ra khỏi `[min p_k, max p_k]`. Init mặc định đặt mọi `p_k` ở `4.0 +/- 0.1`, tức
toàn bộ cơ chế adaptive bị nhốt trong `+/-0.2` số mũ bất kể membership, K(t) hay
q làm gì.

Đo tại stage 1 (`out_delta` = mức output đổi khi thay `p_map` bằng trung bình
không gian của chính nó, tức "routing đáng giá bao nhiêu"):

| `p_inits` | dải `p_map` | CV | `out_delta` | grad centers | grad q_raw |
|---|---|---:|---:|---:|---:|
| mặc định `4.0 +/- 0.1` | 3.95 – 4.16 | 0.9% | **0.36%** | 1.1e-4 | 2e-6 |
| `geomspace(1, 10)` | 1.00 – 8.56 | 48.6% | **19.1%** | 9.9e-4 | 1.0e-4 |

Giãn `p_k` làm routing "sống dậy" gấp 53 lần, gradient tới centers tăng 9 lần,
tới q tăng 52 lần. Về mặt giải tích, độ nhạy là `dp_map = sum_k du_k (p_k - pbar)`
— tỉ lệ với **độ lệch** của `p_k` quanh trung bình, nên `std(p_k) ~ 0.1` chính là
trần cứng.

### 8.2. Vùng `p > 4` gây hại — kết quả có ý nghĩa thống kê duy nhất

Quét số mũ **cố định** (dùng `mavg` với mọi `p_k` bằng nhau, khi đó `p_map = p`
đúng bằng Lp pooling cố định), 15 epoch, 1 seed:

| p cố định | 1 | 2 | 3 | ~4 (`mavg`) | 6 |
|---|---:|---:|---:|---:|---:|
| test acc | 57.95 | 57.63 | 57.28 | 57.57 | **54.76** |

Độ chính xác **phẳng trong `[1, 4]`** (chênh 0.67 pp, nằm trong nhiễu) rồi sụp
2.8 pp ở p=6. Hệ quả: `geomspace(1, 10)` đặt 4/10 cluster vào vùng có hại
(4.64, 5.99, 7.74, 10.0), nên lợi ích của việc giãn bị triệt tiêu. Nhóm đối
chứng xác nhận: `mavg[geomspace(1,10)]` đạt 56.98 so với `mavg` 57.57 — giãn
`p_k` làm hại cả Fzooling, không riêng V2.

Trên 5 seed paired, `v2_rank[geomspace(1,10)]` kém `mavg` **-0.94 pp**, CI 95%
`[-1.63, -0.26]`, `p = 0.019`. Đây là kết quả duy nhất trong toàn bộ sweep vượt
ngưỡng ý nghĩa — và nó là kết quả âm tính về dải `p_k`, không phải về V2.

Thu dải về `[1, 4]` đảo ngược hoàn toàn: cùng cấu hình, chỉ đổi `p_hi` từ 10
xuống 4, hiệu đi từ -0.84 lên +0.17 pp.

### 8.3. Trần của cơ chế

`adaptive_k_v2` có đúng **một** đầu ra: số mũ `p_map` cho mỗi cửa sổ pooling.
Mục 8.2 cho thấy độ chính xác gần như không phụ thuộc vào số mũ đó trong vùng
dùng được. Nghĩa là dù routing chính xác đến đâu, nó cũng chỉ đang điều chỉnh
một đại lượng mà mạng không nhạy cảm. Đây là trần thật, không phải lỗi cài đặt.

Đã thử hai cách mở rộng không gian đầu ra, cả hai đều không thoát được:

- `pool_mode='mixture'`: đổi `M_p(x)` với `p = sum_k u_k p_k` thành
  `sum_k u_k M_{p_k}(x)`, biến phụ thuộc vào membership thành bậc nhất. Đo được
  gradient tới centers chỉ tăng **1.12 lần**, không phải bậc độ lớn — vì khi
  `p_k` đã giãn thì `M'_p * std(p_k)` đã cùng bậc với `std_k(M_{p_k})`.
- `p_per_channel=True`: `p_raw` từ `(K,)` thành `(K, C)`, cho mỗi kênh một số mũ
  riêng. Cải thiện ~0.3 pp so với dạng vô hướng, vẫn trong nhiễu.

### 8.4. Sàn nhiễu — vấn đề phương pháp đo

Chạy lại **cùng arm, cùng seed** cho kết quả khác nhau: lệch tuyệt đối trung bình
**0.41 pp**, lớn nhất **2.32 pp**, std 0.72 pp. Nguyên nhân là bất định của GPU
(cuDNN autotuning, cộng dồn atomic); `tf.keras.utils.set_random_seed` không bật
op determinism.

Điều này **phá vỡ thiết kế paired-seed**: nhiễu tác động độc lập lên từng arm nên
đóng góp `sqrt(2) * 0.72 ~ 1.0 pp` vào hiệu paired. Bằng chứng trực tiếp:
`v2_rank[geomspace(1,4)]` cho **+0.49 pp ở một lần chạy và -0.13 pp ở lần khác**,
cùng cấu hình, cùng 5 seed.

`tf.config.experimental.enable_op_determinism()` khắc phục được (cờ
`--deterministic`), nhưng làm `mavg` chậm 6-7 lần và `v2_rank` chậm **40 lần**
(200s/epoch so với 5s) vì `argsort` trong rank-mask không có kernel deterministic.
Với cùng ngân sách, tăng số seed hiệu quả hơn nhiều.

### 8.5. Kết quả cuối — 20 seed paired

Arm tốt nhất tìm được của mỗi loại, 20 seed paired, so với `mavg` (57.22%):

| arm | mean | hiệu | CI 95% | p (t) | thắng | Wilcoxon |
|---|---:|---:|---|---:|---:|---:|
| `v2_rank[geomspace(1,4), per-channel]` | 57.71 | **+0.49** | `[-0.20, +1.17]` | 0.151 | 15/20 | 0.114 |
| `mavg[p=1]` (Lp cố định, không adaptive) | 57.60 | +0.38 | `[-0.38, +1.13]` | 0.307 | 11/20 | 0.674 |
| `v2_none[geomspace(1,4), per-channel]` | 57.57 | +0.34 | `[-0.29, +0.97]` | 0.273 | 13/20 | 0.349 |

Cả ba CI đều chứa 0. `v2_rank` có tín hiệu mạnh nhất và nhất quán qua mọi vòng
(+0.49 / +0.20 / +0.49), nhưng chưa chứng minh được.

Độ lệch của hiệu paired là **1.46 pp** — gấp 3 lần hiệu đang đo. Hiệu từng seed
trải từ -2.55 đến +4.19 pp. Để đạt 80% power cần **~71 seed** cho `v2_rank`
(~9 giờ GPU), 124-143 seed cho hai arm còn lại. Mọi so sánh một seed trong mục 2
vì vậy không có giá trị kết luận.

Dữ liệu đầy đủ: `r5_combined_20seeds.csv`.

## 9. Thay đổi code sau thực nghiệm

- `--p-hi` mặc định đổi từ **10.0 xuống 4.0**. Giá trị cũ nằm trong vùng đã đo
  được là có hại (mục 8.2), nên ai chạy runner không truyền cờ sẽ rơi vào cấu
  hình tệ nhất.
- Preset `v2_rank`, `v2_none`, `v2_layer` cùng mang `TUNED_P`
  (`geomspace(1, 4)`, `p_per_channel=True`), để `mask_mode` là khác biệt duy
  nhất giữa chúng. `v2_index` giữ nguyên `p_k` cũ để vẫn tái lập được run legacy.
- Thứ tự ưu tiên cấu hình: **preset > `--flags` > mặc định**, rồi inline
  `[override]` thắng tất cả. Preset phải thắng flags vì nó chỉ ghim vài khoá định
  nghĩa arm đó, và các khoá ấy cần sống sót qua một flag toàn cục vốn dành cho
  các arm để ngỏ khoá đó.
- Thêm `pool_mode` (`exponent` mặc định, `mixture`), `p_per_channel`,
  `--deterministic`, inline arm spec, và ghi CSV tăng dần sau mỗi seed.
- Bộ regression test lên 13 test, gồm hai bất biến mới: `mixture == exponent`
  khi mọi `p_k` bằng nhau, và per-channel tái tạo chính xác dạng vô hướng khi
  mọi kênh giữ cùng số mũ.

## 10. Nếu muốn theo tiếp

Theo thứ tự giá trị kỳ vọng giảm dần:

1. **Chạy 71 seed** cho riêng `v2_rank[geomspace(1,4), per-channel]` vs `mavg`
   để kết luận dứt điểm về hiệu +0.49 pp (~9 giờ GPU).
2. **Đổi backbone.** Trần ở mục 8.3 là đặc tính của LeNet-5/CIFAR-10, nơi độ
   chính xác phẳng theo số mũ pooling. Mini-AlexNet 64/128/256 kênh có thể nhạy
   hơn — số Mini-AlexNet cũ (V2 cao nhất 0.22 pp) chưa bao giờ được lặp lại.
3. **Bỏ hướng số mũ.** Nếu routing chỉ điều khiển được một đại lượng mà mạng
   không nhạy cảm, cần một cơ chế mà đầu ra không phải là số mũ Lp — ví dụ gating
   trực tiếp trên feature thay vì trên số mũ.
