# qdose-lab

Phòng thí nghiệm số học chính xác cho **ước lượng hàm liều–đáp ứng
quantile bằng trọng số bình phương tối thiểu ReLU cục bộ**: thay vì
ước lượng mật độ điều kiện của liều liên tục (generalized propensity
score, GPS) rồi lấy nghịch đảo — bước dễ nổ khi GPS gần 0 — bài báo
ước lượng trực tiếp hàm trọng số `pi_t(x) = 1/f_{T|X}(t|x)` bằng tiêu
chuẩn bình phương tối thiểu cục bộ trên mạng ReLU hai lớp — theo
Shuang Jiang, Runze Li, Shujie Ma và Zheng Zhang, *Causal Inference on
Quantile Dose-response Functions via ReLU Least Squares Weights*
([arXiv:2612.26083](https://arxiv.org/abs/2612.26083), nộp
16/12/2026).

Toàn bộ chỉ dùng thư viện chuẩn Python. Quần thể hữu hạn analogue:
hiệp biến nhị phân `X ∈ {0,1}^p`, liều `T ∈ {0,1,2}` (khoảng cách
đơn vị, nên analogue rời rạc của GPS là propensity
`e_t(x) = P(T=t|X=x)` và `pi_t(x) = 1/e_t(x)`), kết cục tiềm năng
`Y*(t)|X` có hỗ hữu hạn hữu tỉ, unconfoundedness đúng theo cấu trúc.
Mọi kết quả mức quần thể tính chính xác bằng `fractions.Fraction`:
quantile oracle, đồng nhất nhận dạng (2), tiêu chuẩn LS (6)–(7) và
chiếu của nó lên cơ sở hinge (ReLU), thiên lệch làm trơn kernel theo
liều, hệ số dose-VC (3)–(4) bằng liệt kê ứng viên chính xác, năng
lượng Walsh/Fourier của `pi_t`. Mô-men mẫu hữu hạn của trọng số LS và
IPW tính bằng liệt kê toàn bộ vector đếm của các loại `(X,T)` (xác
suất đa thức chính xác, đại số tuyến tính float); một bảng Monte
Carlo có seed ghi rõ.

## Phạm vi đọc bài báo

Đã đọc abstract và toàn văn HTML Mục 1–3.1 cùng đầu Mục 4.1 (thiết
lập mô phỏng): CQDRF/CQTE và mô hình dose-VC (1)–(5), nhận dạng
trọng số qua mô-men điều kiện (6)–(7), lớp mạng ReLU (8)–(9), tiêu
chuẩn thực nghiệm kernel (10)–(13), quả cầu Sobolev phân số hỗn hợp
(Định nghĩa 1–2, (14)–(19)), Định lý 1 (tốc độ xấp xỉ phá lời nguyền
chiều, `v_{f,m} ≤ const·M(ε)^p`), Định lý 2 (tốc độ trọng số LS),
Định lý 3 (chuẩn tiệm cận CQDRF/CQTE, biểu diễn Bahadur), Nhận xét
1–10 về positivity và chọn tham số. Chưa đọc kỹ bảng mô phỏng Mục 4,
dữ liệu thật Mục 5, phụ lục và tài liệu bổ sung; không số nào dưới
đây tái lập mô phỏng của bài báo. Quần thể liều rời rạc/hiệp biến
nhị phân là analogue tự dựng để tính chính xác, không phải DGP của
bài báo.

## Cài đặt và chạy

```bash
python3 -m unittest discover -s tests        # 29 test, ~2 giây
python3 benchmarks/bench_qdose.py            # 15 bảng, ~57 giây
```

Không cần cài đặt; `pyproject.toml` chỉ để đóng gói.

## Nội dung chính (`qdose_lab/core.py`)

- `Population`, `base_population`, `ridge_population` — quần thể hữu
  hạn: propensity hữu tỉ theo odds `strength` (1 = không nhiễu,
  lớn = overlap yếu), biến thể XOR (propensity tương tác thuần),
  kết cục lệch `ε ∈ {-1,0,2}` xác suất `(1/4,1/2,1/4)`.
- `quantile_of`, `check_loss`, `weighted_check_objective`,
  `plugin_quantile`, `weighted_cdf` — quantile oracle, hàm check
  `ρ_τ`, mục tiêu nhận dạng (2), quantile/CDF plug-in theo trọng số.
- `ls_criterion`, `ftX_norm_sq`, `hinge_basis`, `ls_projection` —
  tiêu chuẩn (6), chuẩn `‖·‖_{F_tX}`, cơ sở hinge (const/linear/
  additive/pair/saturated/sum-hinge/directions), chiếu LS chính xác
  qua phương trình chuẩn Fraction.
- `kernel_weights`, `kernel_target` — kernel tam giác chuẩn hoá trên
  lưới liều và đích quần thể `pi*_h(x) = 1/Σ_s e_s(x) w_h(s,t)` của
  tiêu chuẩn kernel (10).
- `dose_vc` — hệ số `a_τ(t)` của (4) bằng liệt kê đỉnh chính xác
  (tập tối ưu đầy đủ, không chỉ một điểm).
- `walsh_coefficients`, `mixed_norm_sq` — hệ số Walsh của `pi_t` trên
  `{0,1}^p`, Parseval, kích thước trơn hỗn hợp analogue Định nghĩa 2.
- `finite_sample_weights` — liệt kê toàn bộ mẫu `(X,T)` cỡ `n ≤ 8`:
  MSE/bias/trọng số âm của LS so IPW làm trơn `α`.
- `mc_quantile_mse` — analogue Monte Carlo `N=1000, p=10`, nhiễu liên
  tục lệch, seed cố định (không phải DGP bài báo).

## Phát hiện chính (benchmark 15 bảng)

- **ĐẲNG THỨC NHẬN DẠNG + CHIẾU.** Đồng nhất (2)
  `E[pi_t(X)ρ_τ(Y−q)|T=t] = Eρ_τ(Y*(t)−q)/P(T=t)` đúng tuyệt đối mọi
  `q, τ, t`; tập argmin plug-in trọng số thật trùng oracle. Tiêu
  chuẩn (6) đạt cực tiểu đúng tại `pi_t` và phân rã chiếu
  `L_t(pi_hat) − L_t(pi_t) = ‖pi_hat − pi_t‖²_{F_tX}` đúng tuyệt đối
  mọi cơ sở (const `15/56`, linear `1/200`, pair/saturated `0`).
- **CÂN BẰNG (BALANCING) MIỄN PHÍ.** Chiếu LS lên span{1,x1,x2} cho
  CDF plug-in **đúng tuyệt đối** (sup sai số 0) dù sai số trọng số
  `‖pi_hat−pi_t‖² = 0,005–0,008`, vì `P(Y≤q|X)` là affine theo `x2`
  nên nằm trong span cơ sở: phương trình chuẩn ép cân bằng mọi
  functional kết cục thuộc span. Thêm tương tác `x1·x2` vào kết cục
  thì sai số CDF xuất hiện ngay (0,0044 ở strength 9) — cân bằng chỉ
  bảo vệ đúng những gì cơ sở chứa.
- **XOR: CHIẾU CỘNG TÍNH SỤP VỀ HẰNG SỐ.** Propensity XOR strength 9:
  chiếu linear của `pi_t` là hằng số `11/5` (err² = 3,91), tức
  **không điều chỉnh nhiễu chút nào**; với kết cục tương tác sup sai
  số CDF = 0,100 đúng bằng naive. Một hinge cặp
  `relu(x1+x2−3/2) = x1x2` khôi phục chính xác tuyệt đối. Trên hiệp
  biến nhị phân cơ sở additive (hinge từng tọa độ) trùng hệt linear
  — ReLU một tọa độ không thêm gì; sức mạnh nằm ở hướng đa biến.
- **OVERLAP YẾU: ESS SỤP, CHIẾU KHÔNG.** Strength 1→99: `max pi`
  3→101, ESS 1→0,052, nhưng err² chiếu linear *giảm* 0,0089→0,0012
  (chuẩn `F_tX` tự giảm trọng lượng ô hiếm) và sup sai số CDF chiếu
  vẫn 0 trong khi naive tăng 0→0,081. Trọng số cực trị là vấn đề
  phương sai/ESS, không phải thiên lệch chiếu.
- **KERNEL THEO LIỀU: HẸP = KHÔNG GỘP, RỘNG = THIÊN LỆCH.** Trên lưới
  liều đơn vị, kernel tam giác `h ≤ 1` chỉ thấy đúng liều `t` (đích
  quần thể = `pi_t` chính xác); `h = 3/2` đã đẩy argmin median từ
  {2,3} thành {3}, `h→∞` gộp hoàn toàn `pi* ≡ 3`. Đích `pi*_h` co
  về hằng số đơn điệu theo `h` (err² 0→0,26 tại `h=20`).
- **MẪU HỮU HẠN: LS THẮNG KHI ỔN ĐỊNH, NỔ KHI KHÔNG.** Liệt kê toàn
  bộ `n=6`: LS (`h=3`, ridge 0,01) MSE 0,69 so IPW 1,76; `n=8`:
  0,54 so 2,21. Nhưng `h=1` không ridge: MSE LS ~8×10¹⁴ — hạng tử
  toàn phương chỉ thấy đơn vị đúng liều, phương trình chuẩn gần kỳ
  dị. Ổn định không tự đến từ việc tránh nghịch đảo GPS; nó chuyển
  sang chọn `h`, ridge/bound `B` và `r_N` (đúng vai trò Giả thiết 4
  và CV trong Nhận xét 10 của bài báo). Trọng số LS âm xuất hiện
  với xác suất 0,6–2,3% ở `n=4–8` (`h=3`).
- **IPW LÀM TRƠN α CỐ ĐỊNH KHÔNG CHẶN ĐƯỢC TRỌNG SỐ.** `pi_ipw` tối
  đa `2n+3` nên MSE IPW *tăng* theo `n` trong liệt kê (1,27 tại
  `n=4` → 2,21 tại `n=8`) vì ô `(x,t)` trống vẫn xảy ra (xác suất
  còn ô trống 0,96 tại `n=8`, 12 loại) và đỉnh trọng số lớn dần.
- **CHIỀU: RIDGE TRƠN RẺ, PARITY ĐẮT.** `pi` ridge trơn
  `2+(Σx/p)²`: err² linear giảm 0,0066→0,00048 khi `p=2→10`, 4 hinge
  theo tổng gần như chính xác mọi `p`. `pi` parity tương tác đầy đủ:
  err² linear hằng 0,100 mọi `p`, 4 hinge theo tổng vẫn ~0,098 tại
  `p=10` (cần O(p) ngưỡng), trong khi kích thước trơn hỗn hợp
  analogue tăng 7,25→22,25 (`p=2→6`, tỉ số so `E pi²` 1,12→3,42)
  còn ridge đứng ~1,01 — analogue rời rạc của Định lý 1: phá lời
  nguyền chiều phải trả bằng trơn hỗn hợp, và hằng số `M(ε)^p` là
  nơi chiều quay lại.
- **DOSE-VC KHÔNG DUY NHẤT VỚI NGUYÊN TỬ.** `z=(1,x1)` bão hoà: tại
  `τ=1/2` tập tối ưu `a_τ(t)` có 4–5 đỉnh (median điều kiện bằng
  nhau nhưng hệ số dao động, kể cả dấu slope lật) — bài báo giả
  thiết mật độ điều kiện liên tục để duy nhất; analogue nguyên tử
  cho thấy suy luận CQTE qua đạo hàm `b_τ(t)` mong manh thế nào khi
  quantile phẳng. Mô hình sai `z=(1,x1+x2)` lại cho tối ưu duy nhất
  `(2, 1/2)` tại `t=2, τ=1/2`.
- **MC QUY MÔ BÀI BÁO (analogue).** `N=1000, p=10`, 200 reps: MSE
  median liều 2 — oracle-weight 0,0035, LS 0,0032, IPW ô `(x1,x2)`
  0,0029, naive 0,0035 với bias −0,016 (ba estimator trọng số bias
  ≤0,005). Trọng số ước lượng thắng nhẹ trọng số thật ở mẫu hữu hạn;
  khác biệt LS/IPW nhỏ khi GPS chỉ phụ thuộc 2/10 hiệp biến.

## Giới hạn

Liều rời rạc 3 mức và hiệp biến nhị phân làm nhiều hiện tượng liên
tục (làm trơn kernel trong liều, xấp xỉ ReLU trên `[0,1]^p`, chuẩn
tiệm cận/bootstrap) chỉ còn là analogue định tính; quantile nguyên
tử phẳng làm argmin dạng tập, khác giả thiết duy nhất của bài báo.
Chưa cài: mạng ReLU huấn luyện thật (chiếu cơ sở hinge cố định thay
thế), chọn `r_N/h0` bằng CV, multiplier bootstrap, PCA tiền xử lý
như mô phỏng bài báo.

## English summary

Exact-rational finite-population laboratory for quantile
dose-response estimation via local ReLU least-squares weights
(Jiang, Li, Ma & Zhang, arXiv:2612.26083). Binary covariates,
three dose levels, rational propensities and potential outcomes;
oracle quantiles, the identification identity (2), the LS criterion
(6) and its hinge-basis projections, kernel-in-dose bias, dose-VC
coefficients and Walsh energy are computed exactly with
`fractions.Fraction`; finite-sample LS-vs-IPW weight moments by full
count-vector enumeration; one seeded Monte Carlo table. Findings:
the LS projection balances exactly every outcome functional in the
basis span (zero CDF error despite nonzero weight error); an XOR
propensity collapses the additive projection to a constant (no
confounding adjustment at all) while one pair hinge recovers it
exactly; weak overlap destroys ESS but not projection bias; narrow
dose kernels make the LS normal equations explode in finite samples
(MSE ~1e14 unregularized) so stability moves to bandwidth/ridge/
width choices rather than coming free from avoiding GPS inversion;
smooth ridge weights are cheap in dimension while parity weights
need O(p) hinges, mirroring the mixed-smoothness price in Theorem 1.
Pure standard library; 29 tests, 15 benchmark tables.
