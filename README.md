# selftrans-lab

Một hệ thay được linh kiện sống còn và vẫn chạy tiếp — nhưng có thể cạn
nguồn lực để thay lần nữa. Lab này đo cái giá đó ở quy mô đồ chơi kiểm
chứng được: dự trữ `x` trong `[0, C]`, mỗi thao tác hệ tiêu thụ `U` và
nạp/sửa đổi `R`, dự trữ đổi theo `D = R - U`. Câu hỏi trung tâm: tổn
thất log-xác suất mỗi thao tác để *ở lại trong vùng sẵn sàng* giảm thế
nào khi dung lượng `C` lớn, và nó phụ thuộc vào cách `U`, `R` dao động
cùng nhau ra sao khi phân phối biên của chúng hoàn toàn giống nhau?

Nguồn cảm hứng: Hossein Javidnia, *A Mathematical Theory of
Self-Transformation: Survival and Renewable Self-Revision in Physical
Systems*, arXiv:2612.40819 (nộp 23/12/2026). Lab chỉ đọc abstract; hình
thức hoá dưới đây là của lab, không tái lập các định lý của tác giả
(hai test quyết định tổn thất có triệt tiêu theo dung lượng hay không,
hệ số `1/C^2` tổng quát, test ràng buộc tốc độ, ngăn xúc tác và cặp hệ
trao đổi tài nguyên). Các khẳng định đó là của tác giả, lab không kiểm
chứng chúng.

## Hình thức hoá

`U, R` nhận giá trị `{0, 1, 2}`. Bốn thiết kế cùng biên đều `{0,1,2}`
nhưng ghép cặp khác nhau: comonotonic `R = U` (Cov = 2/3), mixture
`t = 3/5` của comonotonic với độc lập (Cov = 2/5), độc lập (Cov = 0),
countermonotonic `R = 2 - U` (Cov = -2/3); cả bốn đều có `E[D] = 0`.
"Sống sót sẵn sàng" là dự trữ không rời `[lo, C]`; xác suất sống sót
dài hạn suy giảm như `rho(C)^T` với `rho` là trị riêng Perron của ma
trận chuyển bị hấp thụ ở biên, tổn thất mỗi thao tác là `-log rho(C)`.
Thêm họ drift `E[D] = ±1/4` (biên `R` dịch), nghiêng mũ cân bằng drift,
dự trữ bị cắt `clip(x + D, 0, C)` cho phân phối dừng/nạp bị từ chối, và
hai dự trữ cùng lúc. Mọi đại lượng hữu hạn (phân phối dừng, xác suất
chạm biên, thời lượng phục vụ, xác suất sống sót `T` bước) tính exact
bằng `Fraction`; `rho` tính float bằng Lanczos (luật đối xứng) hoặc lặp
lũy thừa. Thư viện chuẩn Python thuần, không phụ thuộc ngoài.

## Phát hiện chính (benchmark 10 bảng, ~7 giây)

- **Cùng biên, tổn thất chênh năm lần**: `Var(D)` của bốn thiết kế là
  `0, 8/15, 4/3, 8/3` exact dù biên `U`, `R` giống hệt nhau.
  `C^2 * (-log rho(C))` tăng dần về `pi^2 Var(D)/2` (độc lập: 3,90 ở
  C=8 → 6,11 ở C=64, giới hạn 6,58), và tỉ lệ tổn thất
  countermonotonic/mixture tăng 3,91 (C=8) → 4,78 (C=64) tiến về đúng
  5 — tỉ lệ phương sai exact. Dốc log-log của tổn thất theo `C` là
  -1,85 trên C=16..64, tiến về -2: tổn thất dẫn đầu tỉ lệ nghịch bình
  phương dung lượng, hệ số do tương quan tiêu thụ/sửa đổi quyết định
  chứ không phải biên. Comonotonic là cực suy biến: `D = 0`, tổn thất
  đúng 0 ở mọi `C`.
- **Cân bằng là điều kiện sống còn của luật 1/C^2**: với drift
  `E[D] = ±1/4`, tổn thất không triệt tiêu mà bão hoà về hằng số
  (0,0776 ở C=8 → 0,0342 ở C=64), và hằng số đó là chi phí KL của
  nghiêng mũ cân bằng drift: `KL = 0,033124`, phần dư
  `C^2 (loss - KL)` tăng 2,85 → 4,36 tiến về `pi^2 Var(luật nghiêng)/2
  = 4,68`. Tức tổn thất = chi phí ép cân bằng + hệ số/dung lượng².
  Drift dương và âm cho tổn thất bằng nhau tới 1e-9 ở mọi `C` — khoảng
  đối xứng không phân biệt thừa hay thiếu, chỉ phân biệt lệch cân bằng.
- **Vùng sẵn sàng quyết định qua độ rộng, không qua vị trí**: ở C=32,
  nâng ngưỡng sẵn sàng `lo` 0 → 24 làm tổn thất tăng 0,00556 →
  0,06096, nhưng `rộng^2 * loss` gần như không đổi theo cùng đường
  cong hội tụ; `[16, 32]` và `[0, 16]` tổn thất bằng nhau exact.
  Đòi dự trữ luôn trên nửa dung lượng cũng đắt như cắt đôi dung lượng.
- **Vào phục vụ, thời lượng, tần suất là ba số khác nhau**: sẵn sàng
  `x >= C/2`, từ `x = 1` xác suất vào được giảm 0,286 (C=8) → 0,077
  (C=32) như `~2/C`; thời lượng phục vụ kỳ vọng từ đầy tăng
  26,1 → 240,7 (`/C^2`: 0,408 → 0,235, tiến về giới hạn khuếch tán);
  nhưng tần suất quan sát thấy hệ đang sẵn sàng ở trạng thái dừng gần
  như đứng yên 0,553 → 0,515. Dung lượng lớn làm hệ *khó vào* và *ở
  lâu* hơn, nhưng không làm nó *thường xuyên sẵn sàng* hơn bao nhiêu.
- **Lười biếng không đổi trạng thái dừng, chỉ đổi nhịp**: mixture
  `t = 3/5` có `D = 3/5 delta_0 + 2/5 D_độc lập` exact, nên phân phối
  dừng bị cắt của nó bằng hệt thiết kế độc lập từng trạng thái, trong
  khi nạp bị từ chối mỗi thao tác đúng bằng `2/5` của độc lập và tổn
  thất sống sót cũng co theo cùng hệ số ở giới hạn. Countermonotonic
  nhảy chẵn nên dự trữ kẹt lớp chẵn lẻ: ở C=8 phân phối dừng trên lớp
  chẵn đều `1/5` mỗi trạng thái, `pi_0 = 0,20` so 0,135 của độc lập;
  nạp bị từ chối `x C` tiến về ~1,25 so ~0,64 của độc lập và ~0,26 của
  mixture — cùng biên, lượng nạp bị trần từ chối chênh gần năm lần.
- **Hai dự trữ: độc lập nhân đôi tổn thất, suy biến thì không**: hai
  dự trữ độc lập có `rho_2 = rho_1^2` exact (tổn thất gấp đôi ở mọi
  C=6..16); hai dự trữ cùng tăng `(a, a)` hoặc trao đổi `(a, -a)` —
  hiệp phương sai suy biến, hiệu/tổng không đổi — có tổn thất bằng
  đúng một dự trữ. Thêm một dự trữ thứ hai chỉ tốn thêm nếu nó dao
  động độc lập thật.
- **Hữu hạn so tiệm cận**: xác suất sống sót exact `T` bước thỏa
  `P / rho^T` ổn định ở hằng số phụ thuộc điểm bắt đầu (1,25 từ giữa,
  0,47 từ đầy ở C=8) và `-log P / T` tiến về `-log rho` từ dưới/trên
  tuỳ điểm bắt đầu — bắt đầu đầy không phải bắt đầu tốt nhất cho sống
  sót dài hạn, vì trần hấp thụ phía trên cũng giết như sàn phía dưới.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test
python3 -m benchmarks.bench             # 10 bảng, ~7 giây
```

## English summary

A toy, exactly checkable model of reserve-bounded self-revision: a
reserve `x in [0, C]` moves by `D = R - U` each operation, where the
marginal laws of consumption `U` and revision `R` are held fixed while
their coupling varies. The per-operation log-probability loss for
staying in the readiness interval decays like `pi^2 Var(D) / (2 C^2)`;
identical marginals with different correlation give leading losses
differing fivefold. With drift, the loss saturates at the KL cost of
the balancing exponential tilt plus a `1/C^2` remainder. Entry
probability, service duration, and stationary observation frequency
scale differently with capacity. Two independent reserves double the
loss; singularly coupled (co-moving or exchanging) reserves cost
exactly one. Finite quantities are exact `Fraction`s; the Perron root
is computed by Lanczos/power iteration. Standard library only.
Inspired by arXiv:2612.40819 (abstract only; the formalisation and
findings are the lab's own).

## Giấy phép

MIT.
