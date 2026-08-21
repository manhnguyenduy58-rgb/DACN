# Nhật ký thực hiện `DFKM_POOLING_PLAN.md`

Mỗi mục: việc, kết quả **thật** (output của lệnh đã chạy), quyết định, một dòng lý do.
Không có số nào trong tài liệu này được nhập tay từ trí nhớ.

Môi trường: WSL2 Ubuntu-22.04, `~/dacn-venv`, TF 2.21.0 / Keras 3.12.4,
RTX 3050 Laptop — **1763 MB VRAM** (xác minh lại 2026-08-18, khớp `PROMPT.md` §0a).

---

## G0.1 — Khôi phục hạ tầng ✅ 2026-08-18

`run_three_pooling_v2_lenet5.py` (694 dòng), `run_three_pooling_v2.py` (293 dòng)
và bộ test cũ (321 dòng) đã khôi phục từ commit `0a9427a`.

**Không dùng lại nguyên trạng** — cả hai runner `import ..pooling_layers.adaptive_k_v2`
và `..callbacks.TemperatureAnnealing`, đều đã bị xoá cùng phần mở rộng V2. Giữ
lại làm khuôn và viết mới:

| File mới | Vai trò |
|---|---|
| `scripts/run_pooling_experiment.py` | runner paired, `--backbone {lenet5,mini_alexnet}`, `--split-mode`, `--mode {screening,confirmation}` |
| `scripts/run_noise_floor.py` | §0.3 — `σ_nondet`, `σ_seed`, `σ_paired` + bảng power |
| `scripts/analyse_epoch_cut.py` | §0.4 — cắt epoch từ chính dữ liệu §0.3 |
| `scripts/diagnose_mechanism.py` | §8.3 — đo cơ chế trên 1 batch |
| `scripts/analyse_confirmation.py` | §5c — McNemar + Holm + điều kiện chấp nhận |
| `flops.py` | params/FLOPs cho control matched-budget §4b |

Runner bịt test **bằng mã**: ở `--mode screening`, test set bị `= None` ngay sau
khi load, không code path nào chạm được. Seed bị kiểm tra dải: sàng `100..119`,
xác nhận `200..219`.

## G0.2 — Sửa giao thức chia dữ liệu ✅ 2026-08-18

`--split-mode {official,legacy}`, mặc định `official`. Bằng chứng test fail trên
mã cũ (`python -m cnn_poolings.test_data_splits`, **9/9 pass**):

```
legacy: 7950/10000 official-test images trained on; its "test" set is 12000
        images drawn from the merged 60,000 pool
legacy: two seeds -> two different partitions (paired design broken)
```

**7.950/10.000 ảnh test chính thức CIFAR-10 đã bị dùng để huấn luyện** dưới giao
thức cũ. Mọi số ở `PROMPT.md` §0d sinh ra dưới điều kiện này.

Sau khi sửa: CIFAR-10 = official test 10.000 khoá, train 45.000 / val 5.000,
`split_id=7e29fb75a869`, không đổi theo seed.

### Đính chính `PROMPT.md` §1b — Imagenette

`PROMPT.md` ghi Imagenette official `train=9.469`, `validation=3.925`. **Sai.**
Đo thật từ TFDS:

```
tfds.builder('imagenette/320px').info.splits -> {'train': 12894, 'validation': 500}
```

Tổng 13.394 thì đúng (khớp con số pipeline cũ báo), nhưng phân bổ thì không.
Hệ quả: official validation chỉ **500 ảnh**, SE ≈ 2 pp — khoá nó làm test set thì
mọi hiệu dưới ~4 pp không bao giờ có CI loại trừ 0, tức kết quả âm vì số học chứ
không vì khoa học.

**Quyết định (người dùng chọn 2026-08-18):** cắt test khoá 20% từ official train
bằng `random_state` cố định, **trước** khi cắt train/val; giữ nguyên 500 ảnh
official làm holdout phụ độc lập. Ghi rõ đây **không phải** "official test" vì
Imagenette không có split test thật.

Kết quả: train 8.252 / val 2.063 / **test khoá 2.579** + 500 phụ,
`split_id=24187504dfce`. Test bất biến ở mức chỉ số:
`test_carved_test_set_is_disjoint_fixed_and_stratified`.

## Giai đoạn 2 — Layer `DFKMPooling` ✅ 2026-08-18 (0 GPU-h)

File riêng `pooling_layers/dfkm_pooling.py`, **không sửa `fzooling.py`**. Dùng lại
`normalised_lp_pool`/`window_validity` nguyên trạng.

`python -m cnn_poolings.pooling_layers.test_dfkm_pooling` → **23/23 pass**.
16 test của §8.1 + 7 test cho M1/M2 và control §4b.

Bốn test mang bằng chứng "fail trên mã cũ": #4 (DFKM thô **mất** bất biến tỉ lệ),
#5 (`scale_norm='mean'` khôi phục — và fail với `'none'`), #9 (FCM bão hoà tại
`m` nhỏ), #13 (không có aux loss thì centers đói gradient).

### Đính chính một dự đoán của kế hoạch (§8.1 test 9)

Kế hoạch dự đoán `m→1 ⇒ H(u)→0` **và** `‖grad centers‖→0`. Đo được (centers cố
định, K=3, batch 4×4×4×3):

| `m` | 1.05 | 2.0 | 5.0 |
|---|---:|---:|---:|
| `H(u)/logK` | 0.085 | 0.793 | 0.978 |
| ‖grad centers‖ | **2.83e-1** | 1.10e-1 | 3.45e-2 |

Phần entropy đúng. Phần gradient **ngược**: ‖grad centers‖ giảm đơn điệu theo `m`
**tăng** — bỏ đói gradient nằm ở `m` lớn, không phải `m` nhỏ. Softmax sắc có đạo
hàm cục bộ lớn ở biên cụm ngay cả khi đã bão hoà ở nơi khác.

Cái thật sự hỏng ở `m→1` là **điều kiện số học** (V2, `dq/dm = −2/(m−1)²`): bước
1% của `m` tại `m=1.05` làm `u` đổi `4.25e-2`; cùng bước 1% của `λ` chỉ đổi
`2.72e-3` — **16×**. Test đã đổi tên và khoá đúng phát biểu này.

## §8.3 — Đo cơ chế ✅ 2026-08-18 (~2 phút, không tốn ngân sách sweep)

Đây là phép đo có giá trị nhất cho tới lúc này. Tại khởi tạo, 1 batch thật,
`p_k = geomspace(1,4)` (cấu hình `TUNED_P` tốt nhất mà §9 của review chốt):

**Mini-AlexNet / Imagenette / batch 64**

| arm | stage | `out_delta` | `H(u)/logK` | CV `p_map` | ‖grad centers‖ | ‖grad λ_raw‖ |
|---|---|---:|---:|---:|---:|---:|
| `mavg` | 1/2/3 | 0.041/0.073/0.066 % | 0.998 | 0.30/0.58/0.13 % | 6.8e-6 / 7.7e-6 / 4.6e-5 | — |
| `dfkm` | 1/2/3 | 0.041/0.066/0.060 % | 0.998 | 0.28/0.53/0.15 % | 6.5e-6 / 7.4e-6 / 4.5e-5 | 2.6e-8 / 6.8e-7 / 2.0e-6 |
| `dfkm_aux` β=0.1 | 1/2/3 | như trên | như trên | như trên | **0.091/0.089/0.090** | **0.222/0.204/0.206** |

**LeNet-5 / CIFAR-10 / batch 128**

| arm | `out_delta` | `H(u)/logK` | CV `p_map` | ‖grad centers‖ |
|---|---:|---:|---:|---:|
| `mavg` | 0.182 % | 0.921 | 1.82 % | 2.6e-4 |
| `mavg[m=1.25]` | **0.770 %** | 0.431 | 9.92 % | 9.8e-4 |
| `dfkm` | 0.325 % | 0.949 | 0.85 % | 1.4e-4 |

**Ba kết luận, chưa tiêu GPU-hour nào của ngân sách sweep:**

1. `out_delta` **< 1% ở mọi arm, mọi tầng**, kể cả khi `p_k` đã giãn. Ngưỡng dừng
   của §8.3 là 1%. Trần §8.3 tái hiện trên chính backbone chuẩn — **và nó không
   phải đặc tính riêng của FCM**: DFKM rơi vào đúng dải đó, đúng như §0 của kế
   hoạch dự đoán.
2. ‖grad λ_raw‖ = `2.6e-8 … 2.0e-6` khi β=0 → **`λ` học được, tự nó, không phải
   một cơ chế**. §8.3 gọi đây là "hằng số trá hình".
3. Aux loss J2 làm đúng việc nó hứa: ‖grad centers‖ từ ~7e-6 lên ~9e-2
   (**~1.3e4 lần**). §3.3 xác nhận về cơ chế — nhưng đầu ra vẫn qua `p_map`.

→ Củng cố quyết định của kế hoạch: **accuracy chỉ có cửa qua M1/M2**, không qua
`p_map`. Cổng chặn G1 vẫn phải chạy để có bằng chứng ở mức accuracy, không chỉ ở
mức cơ chế tại khởi tạo.

## Giai đoạn 3 — Đăng ký cơ chế ✅ 2026-08-18

`MECHANISMS.md`: E1 (entropy thuần), E2 (aux J2), M1 (affine theo cụm),
M2 (trọng số không gian âm) — 4/6 khe. Dự đoán định lượng đã chốt, không sửa.

Đã cài đặt và test xong (params **đo thật**, khớp đăng ký):

| arm | params thêm (Mini-AlexNet) | công thức |
|---|---:|---|
| `dfkm` (E1) | +3 | 1 `λ`/tầng |
| `m1_affine` | +8.963 | `2KC` = 2·10·(64+128+256) = 8.960, +3 λ |
| `m2_spatial` | +123 | `K·\|Ω\|` = 40·3 = 120, +3 λ |
| `ctrl_se` (r=16) | +6.718 | SE thuần sau avg-pool |
| `ctrl_dwconv` | −2.270 | depthwise conv stride-2 (khớp ngân sách M2) |
| `ctrl_conv` | +340.002 | conv đầy đủ — **không** matched, chỉ để tham chiếu |

## G0.3 — Sàn nhiễu ✅ 2026-08-19

14 run (2 arm × 5 seed + 2 arm × 2 lần lặp seed 100), Mini-AlexNet/Imagenette,
50 epoch, LR cố định, split `24187504dfce`.

| Đại lượng | Đo được |
|---|---:|
| `σ_nondet` (cùng arm, cùng seed, 3 lần) | mavg 1.16 pp, mmax 2.56 pp (range tới 4.65 pp) |
| `σ_seed` (cùng arm, 5 seed) | mavg 2.50 pp, mmax 2.35 pp |
| `σ_paired` (mmax−mavg, matched seed) | **4.46 pp**, mean +0.95 pp |

`σ_paired` **gấp ~3 lần** ước lượng pilot LeNet-5/CIFAR-10 cũ (1.46 pp) — Mini-
AlexNet/Imagenette nhiễu hơn nhiều. `σ_nondet` (2.56 pp) vượt ngưỡng 0.3 pp của
`PROMPT.md` §2, nhưng `--deterministic` làm các arm dùng `argsort` chậm ~40× theo
kinh nghiệm cũ → **quyết định: không bật determinism, hấp thụ nhiễu bằng `n`.**

Bảng power (α=0.05, power=0.80, `n ≈ 7.85·(σ/Δ)²`):

| Δ (pp) | 5.0 | 3.0 | 2.0 | 1.5 | 1.0 | 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| n seed | 7 | 18 | 40 | 70 | 157 | 625 |

**`n` đã chốt (người dùng duyệt 2026-08-19): n = 18, Δ = 3 pp** cho vòng sàng G3.
Lý do: cân bằng độ nhạy/chi phí trong ngân sách `B = 60 GPU-h` — n=7 (Δ=5pp) có
nguy cơ bỏ lỡ mọi hiệu cỡ +0.5 pp từng đo được trong review cũ; n=40 (Δ=2pp) tốn
>31 GPU-h chỉ riêng vòng sàng.

**Sự cố quy trình:** watcher đầu tiên dùng `while pgrep -f run_noise_floor; do
sleep; done` — chuỗi tìm kiếm khớp với chính dòng lệnh của watcher, nên vòng lặp
không bao giờ thoát dù tiến trình Python đã xong từ lâu. Phát hiện khi kiểm tra
thủ công thấy 14/14 run đã hoàn tất nhưng watcher vẫn "đang chờ". Sửa: theo dõi
qua PID cụ thể (`kill -0 $PID`) thay vì pattern-match tên lệnh.

## G0.4 — Cắt epoch ✅ 2026-08-19

Đọc lại `*_epochs.csv` của chính G0.3, không tốn GPU riêng.
**Epoch đề xuất: 47/50** (p90 qua 14 run) → tiết kiệm không đáng kể ở quy mô này
(chỉ 3 epoch), khác với ước tính ban đầu 28% của `PROMPT.md` §0e — backbone/
dataset khác (Mini-AlexNet/Imagenette so với LeNet-5/CIFAR-10 + Imagenette cũ).
Dùng `--epochs 47` cho G1 trở đi.

## G1 — Cổng chặn

### G1.1 — Trần oracle ✅ 2026-08-19 09:46

`runs/orchestrate3.sh`, 15/15 run (3 arm × 5 seed, `--epochs 47`, seed sàng
`100..104`). Sự cố quy trình: WSL bị Windows khởi động lại giữa lần chạy đầu
(`orchestrate2.sh`, mất tiến trình `g1_oracle` giữa chừng, thư mục rỗng) — không
mất dữ liệu vì §0.3 đã ghi xong trước đó. Chạy lại bằng `orchestrate3.sh` với
`setsid`+`disown` để độc lập với phiên terminal.

Paired vs `mavg`, val_acc, 5 seed:

| arm | mean | CI 95% | p |
|---|---:|---|---:|
| `oracle_global` | +0.136 pp | `[-4.35, +4.63]` | 0.937 |
| `oracle_conv` | +0.417 pp | `[-5.64, +6.48]` | 0.858 |

**Cả hai đều < +1 pp**, CI rất rộng (do `σ_paired` cao đo ở §0.3) và chứa 0 hoàn
toàn. `oracle_conv` là chặn trên của *mọi* routing số mũ học được trên backbone
này (kể cả conv 1×1 dự đoán `p` tự do từ trung bình kênh của cửa sổ — mạnh hơn
router FCM, vốn phải nén qua K membership trước). Vế đầu của luật quyết định
§6/G1 được xác nhận: **trần oracle < +1 pp.**

### G1.2 — Quét `m` ✅ 2026-08-19 16:39

Bắt đầu 09:46:48 ngay sau G1.1, cùng tiến trình orchestrator (`setsid`+`disown`,
chạy độc lập với phiên terminal suốt ~7h). 30/30 run: 6 arm
(`m ∈ {1.1, 1.25, 1.5, 2.0(mavg), 3.0, 5.0}`) × 5 seed sàng `100..104`,
`--epochs 47` (chốt ở G0.4). Không có sự cố (WSL không bị restart lần này).

**Paired vs `mavg` (val_acc, 5 seed):**

| arm | mean | CI 95% | p |
|---|---:|---|---:|
| `mavg[m=1.1]` | +0.339 pp | `[-6.21, +6.89]` | 0.893 |
| `mavg[m=1.25]` | +0.766 pp | `[-3.08, +4.62]` | 0.610 |
| `mavg[m=1.5]` | +0.543 pp | `[-4.99, +6.07]` | 0.799 |
| `mavg[m=3.0]` | +0.514 pp | `[-5.91, +6.94]` | 0.835 |
| `mavg[m=5.0]` | +0.126 pp | `[-5.89, +6.15]` | 0.956 |

**Accuracy tuyệt đối (mean qua 5 seed):** `mavg`=61.70, `m=1.1`=62.04,
`m=1.25`=62.46, `m=1.5`=62.24, `m=3.0`=62.21, `m=5.0`=61.82 — **dao động tối đa
0.77 pp trên toàn dải `m ∈ [1.1, 5]`**, và chỉ **0.54 pp trong `[1.5, 5]`**. Mọi
CI paired đều chứa 0 rộng rãi. **Đúng như dự đoán đăng ký: accuracy phẳng.**

**Tỷ lệ phân kỳ:** **0/5 ở mọi arm, kể cả `m=1.1`** (CI Clopper-Pearson
`[0, 0.522]` do cỡ mẫu nhỏ — không loại trừ được tỷ lệ dương, nhưng không quan
sát được phân kỳ nào trong 30 run).

**Đối chiếu dự đoán `MECHANISMS.md`:**

| Dự đoán đăng ký | Kết quả | Xác nhận? |
|---|---|---|
| Accuracy dao động `< 1 pp` trên `m ∈ [1.5, 5]` | 0.54 pp | ✅ Đúng |
| Tỷ lệ phân kỳ **tăng rõ rệt** tại `m ≤ 1.25` | 0/5 mọi `m`, kể cả 1.1 | ❌ **Không xác nhận** |

**Phát biểu trung thực về vế phân kỳ:** dự đoán này **không được xác nhận** trên
Mini-AlexNet/Imagenette ở `n=5` seed. Có hai cách đọc, không thể phân biệt được
với dữ liệu hiện có: (a) hiện tượng phân kỳ tại `m` nhỏ là đặc thù của
LeNet-5/CIFAR-10 (nơi `PROMPT.md` §4.1 quan sát được), không tổng quát sang
backbone/dataset này; hoặc (b) `n=5` seed quá ít để bắt một sự kiện hiếm — CI
Clopper-Pearson `[0, 0.522]` **không loại trừ** tỷ lệ phân kỳ thật lên tới 52%.
Không đủ căn cứ để chọn giữa hai cách đọc; ghi nhận là quan sát âm tính, không
diễn giải gượng ép.

## Kết luận cổng chặn G1 ✅

Áp dụng bảng quyết định `DFKM_POOLING_PLAN.md` §6/Giai đoạn 1:

| Điều kiện | Đo được | Đạt? |
|---|---|---|
| Trần oracle `< +1 pp` | `oracle_global` +0.14pp, `oracle_conv` +0.42pp | ✅ |
| Accuracy phẳng theo `m` | dao động 0.54–0.77 pp, mọi CI paired chứa 0 | ✅ |

**Cả hai điều kiện của hàng quyết định đầu tiên đều đạt** → **xác nhận trần
§8.3 trên chính backbone chuẩn (Mini-AlexNet/Imagenette)**, không chỉ trên
LeNet-5/CIFAR-10 như review cũ. Theo đúng luật:

> **Không** theo hướng `p_map`. Đóng góp DFKM tái định khung thành ổn định +
> bỏ siêu tham số (§3). Đi thẳng M1/M2.

Tỷ lệ phân kỳ không tăng tại `m` nhỏ (khác dự đoán) không làm thay đổi kết luận
này — đó là quan sát phụ trong bảng, không phải điều kiện của hàng quyết định
đang áp dụng. Nó chỉ có nghĩa: đóng góp "ổn định số học" của DFKM (§3.2 của kế
hoạch) **chưa có bằng chứng thực nghiệm ủng hộ** trên backbone này — endpoint đó
cần thiết kế lại (ví dụ dùng LeNet-5/CIFAR-10 nơi hiện tượng đã từng đo được,
hoặc `n` lớn hơn) nếu muốn theo tiếp, nhưng **không cản** việc đi tiếp M1/M2 vì
kết luận chính không phụ thuộc vào nó.

## Pre-flight VRAM ✅ 2026-08-20 (bắt buộc trước M2, `PROMPT.md` §4a)

Một bước train thật, batch 32, Mini-AlexNet/32×32, đo bằng
`tf.config.experimental.get_memory_info` (peak của allocator TF, không phải
`nvidia-smi`):

| arm | peak VRAM | headroom | params | FLOPs |
|---|---:|---:|---:|---:|
| `mavg` | 659.4 MB | 1103.6 | 2.742.824 | 161.108.490 |
| `dfkm` | 555.0 MB | 1208.0 | 2.742.827 | 161.108.490 |
| `dfkm_aux` | 554.7 MB | 1208.3 | 2.742.827 | 161.148.810 |
| `m1_affine` | 555.1 MB | 1207.9 | 2.751.787 | 162.312.714 |
| **`m2_spatial`** | **492.7 MB** | **1270.3** | 2.742.947 | 160.848.650 |

Tất cả vừa hạn mức 1763 MB với biên rộng. M2 **nhẹ nhất** — trái với lo ngại
trong `PROMPT.md` §4a (bộ nhớ `O(K·window·C)`) — vì nó bỏ hẳn nhánh Lp
(`extract_patches` vẫn có sẵn, chỉ thay `logsumexp` bằng một tích vô hướng).
Params thêm khớp đăng ký: M1 `+8.963` (≈`2KC`), M2 `+123` (≈`K·|Ω|`).

## G3 — Sàng cơ chế 🔄 đang chạy (bắt đầu 2026-08-20 08:49)

6 arm × **18 seed** (`100..117`, n chốt ở §0.3 cho Δ=3pp) = **108 run**,
`--epochs 47`, chế độ sàng (**test bị xoá khỏi bộ nhớ, chỉ nhìn validation**).

Arms: `mavg`, `mmax` (baseline), `dfkm` (E1), `dfkm_aux` (E2, β=0.1),
`m1_affine` (M1), `m2_spatial` (M2).

Theo kết luận G1, **chỉ M1/M2 có cửa về accuracy**; E1/E2 chạy kèm để đo cơ chế
(entropy `u`, ‖grad centers‖, `λ` có dịch chuyển không) chứ không kỳ vọng
accuracy.

**Ngân sách — ước tính hiệu chỉnh sau 2 run đầu.** Ước tính ban đầu 9-11 GPU-h
là **sai**, do tính thiếu chi phí của `mmax`. Đo thật trên chính sweep này:

| arm | train_s/run |
|---|---:|
| `mavg` | 522 s |
| `mmax` | **1268 s** (2.4× `mavg`) |
| còn lại (ước) | ~530 s |

→ ~65 phút/seed × 18 seed ≈ **19-20 GPU-h** cho G3.

**Sự cố 2026-08-20 ~14:40 — máy bị tắt, mất tiến trình lần thứ hai.** WSL restart
(uptime về 0), process G3 chết. **Dữ liệu an toàn**: 11/108 run đã ghi CSV trước
đó (CSV ghi tăng dần sau *từng* run, không đợi cuối sweep — thiết kế này đã cứu
dữ liệu hai lần).

Trạng thái khi mất: seed 100 đủ 6 arm; seed 101 thiếu đúng `m2_spatial`; seed
102-117 chưa chạy. Khôi phục bằng `orchestrate_g3_resume.sh` — **chỉ chạy phần
còn thiếu**, không chạy lại 11 run đã có, `--out-prefix` khác để không ghi đè
(`g3_resume_s101`, `g3_resume_rest`); gộp CSV khi phân tích.

Đã tạo checkpoint git trước khi khởi động lại.

Tổng ngân sách dự kiến: G0.3+G1 (~10h) + G3 (~20h) + G4 (~15-25h) = **45-55h**,
vẫn dưới `B = 60 GPU-h` nhưng sát trần. `mmax` một mình chiếm ~6.3h của G3 dù chỉ
đóng vai baseline. **Quyết định (người dùng duyệt 2026-08-20): giữ nguyên 6 arm ×
18 seed**, chấp nhận ~20h — đổi lại có dữ liệu `mmax` trên validation để đối chiếu
và không phải khởi động lại sweep.

---

## G3 — Sàng cơ chế (dừng ở n=12/18)

**Ngày:** 2026-08-20 → 2026-08-21. **Chế độ:** `screening` (test khoá, chưa mở lần nào).
**Đo trên:** validation, Imagenette / mini_alexnet, 47 epoch, `split_id=24187504dfce`.
**Trạng thái:** 70/108 run. Seed 100–111 đủ 6 arm. Dừng theo yêu cầu người dùng
lúc 16:30 ngày 21/08, chưa đạt n=18 đã đăng ký.

### Kết quả ghép cặp (n=12 seed)

Vs `mavg`:

| arm | Δ (pp) | CI95 | p | thắng |
|---|---|---|---|---|
| `dfkm` | +0.881 | [−1.356, +3.117] | 0.4047 | 7/12 |
| `m1_affine` | −0.172 | [−2.910, +2.567] | 0.8916 | 7/11 |
| `mmax` | −1.357 | [−4.224, +1.510] | 0.3198 | 6/12 |
| `m2_spatial` | −2.600 | [−5.963, +0.763] | 0.1157 | 4/11 |
| `dfkm_aux` | **−8.947** | **[−11.650, −6.245]** | **0.0000** | **0/12** |

Vs `mmax`:

| arm | Δ (pp) | CI95 | p | thắng |
|---|---|---|---|---|
| `dfkm` | **+2.238** | **[+0.404, +4.072]** | **0.0212** | 8/12 |
| `m1_affine` | +1.234 | [−1.173, +3.641] | 0.2800 | 6/11 |
| `m2_spatial` | −1.194 | [−2.977, +0.589] | 0.1665 | 3/11 |
| `dfkm_aux` | **−7.590** | **[−9.601, −5.580]** | **0.0000** | **0/12** |

Phân kỳ: **0/70** trên mọi arm.

### Chi phí

| arm | params (+vs mavg) | FLOPs | train_s | ×mavg |
|---|---|---|---|---|
| `mavg` | 2,742,824 | 161,108,490 | 527.5 s | 1.00× |
| `mmax` | +0 | +0.00% | 1314.2 s | **2.49×** |
| `dfkm` | **+3** | **+0.00%** | 677.8 s | 1.28× |
| `dfkm_aux` | +3 | +0.03% | 697.1 s | 1.32× |
| `m1_affine` | +8,963 | +0.75% | 682.4 s | 1.29× |
| `m2_spatial` | +123 | −0.16% | 667.2 s | 1.26× |

`train_s` là thời gian tường, **bao gồm XLA compile** (3–5 phút mỗi lần đổi arm,
gần một nửa run). Không phải thước đo sạch của tốc độ mô hình; FLOPs/params mới là.
Chênh 28% của `dfkm` chủ yếu từ compile: `softmax(−d²/λ)` sinh thêm kernel Triton
với tràn thanh ghi (36 KB spill). Sau compile, mỗi epoch ~4 s như nhau ở mọi arm.
15/70 run khôi phục từ `_epochs.csv` không có `train_s`, đã loại khỏi thống kê thời gian.

### Đối chiếu dự đoán đăng ký trước

| cơ chế | dự đoán (MECHANISMS.md) | thực đo | phán quyết |
|---|---|---|---|
| E1 `dfkm` | Δ ∈ [−0.5, +0.5] | +0.88 | **đúng khoảng lớn** — nhỉnh trên biên, CI vẫn chứa 0 |
| E2 `dfkm_aux` | Δ ∈ [−1.0, +0.5] | **−8.95** | **SAI về độ lớn** — lệch ~9 pp ngoài khoảng |
| M1 `m1_affine` | Δ ∈ [−0.3, +1.0] | −0.17 | **đúng** |
| M2 `m2_spatial` | Δ ∈ [0, +3.0], kỳ vọng +1.0 | −2.60 | **SAI về dấu** — dự đoán dương, thực đo âm |

Hai trong bốn dự đoán sai. Ghi lại nguyên trạng, không sửa dự đoán cho khớp.

**E2 sai vì sao:** overfit gap `dfkm_aux` = 45.01 so với ~35 của mọi arm khác.
Loss phân cụm phụ (β=0.1) kéo biểu diễn phục vụ mục tiêu phân cụm thay vì phân
loại. Chẩn đoán §8.3 trước đó cho thấy aux loss nâng `‖grad centers‖` từ ~7e-6
lên ~9e-2 (~1.3e4×) — tôi đã đọc đó là "cơ chế được kích hoạt", nhưng nó thực ra
là cảnh báo rằng tín hiệu phụ áp đảo tín hiệu chính.

### Kết luận

**Không arm nào đủ điều kiện vào G4.** Tiêu chí đăng ký: CI95 loại trừ 0 vs **cả
hai** baseline. `dfkm` chỉ vượt `mmax`, không vượt `mavg`.

**Về vấn đề m cố định.** Bằng chứng tích luỹ chỉ về một hướng:
- G1: quét m ∈ [1.5, 5] → accuracy đổi 0.54 pp, nhỏ hơn σ_seed = 2.5 pp
- G1: phân kỳ 0/30 ở mọi m kể cả m=1.1 — dự đoán mất ổn định ở m nhỏ **sai**
- §8.3: `‖grad λ_raw‖` ~1e-7 khi β=0 — λ là **hằng số trá hình**, gradient không chạm tới
- G3: thay m cố định bằng λ học được → +0.88 pp, CI chứa 0

**m = 2.0 cố định không phải nút thắt hiệu năng của kiến trúc này.** Trần §8.3 mới
là ràng buộc thật: `p_map` là tổ hợp lồi nên kẹt trong `[min p_k, max p_k]`, và
không cơ chế membership nào thoát ra được. Sửa m là sửa đúng thứ bài báo gốc nêu,
nhưng thứ đó không phải chỗ đang giới hạn.

Theo §10, đây là **kết quả âm hợp lệ**. Không mở rộng phạm vi để tìm thứ khác thắng.

### Sự cố kỹ thuật (ghi để tái lập)

`orchestrate_g3_r3.sh` `cd` vào thư mục gốc thay vì `runs/`, nên runner ghi CSV
sai chỗ. Cơ chế dọn file tôi thêm vào watchdog làm **mất dữ liệu hai lần**:
`mv -n` khiến run mới kẹt ở gốc (runner tạo lại file sau mỗi lần dọn); `mv -f`
ghi đè bản đầy đủ bằng bản mới ít dòng hơn (bản ở gốc **không** tích luỹ).
Bộ đếm tụt 62 → 55.

Khôi phục toàn bộ qua `recover_109.py`: `_epochs.csv` không bị ảnh hưởng và giữ
đủ 47 epoch mỗi run, đủ để dựng lại các dòng `_runs.csv`. `val_acc` khớp chính
xác giá trị đọc được trước khi mất. Hai cột `val_f1`/`train_s` không suy ra được
nên để trống thay vì điền số bịa.

**Bài học:** watchdog chỉ nên quan sát, không được sửa dữ liệu nó đang giám sát.
Việc hợp nhất phải làm một lần sau khi runner kết thúc.
