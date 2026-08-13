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
