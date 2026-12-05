# MASTERPLAN & EXECUTION PLAN — GIAI ĐOẠN 2: CRITIQUE (M3), EMPIRICS (LAB 2) & POSTER WORKSHOP

* **Môn học:** Nhập môn Học máy (*Introduction to Machine Learning*)
* **Bài báo mục tiêu:** *Few-Shot Class-Incremental Learning via Training-Free Prototype Calibration* (TEEN, NeurIPS 2023)
* **Nhóm thực hiện:** Nhóm 05
  * **Trần Gia Hiên (Hiên):** Nhóm trưởng — Lead Lý thuyết Phản biện (M3), nhánh *Adaptive Gate Baseline*, Thiết kế Poster A2, Quản trị Repo & Audit
  * **Nguyễn Hoàng Long (Long):** Kỹ thuật trưởng — Lead Mã nguồn & Thực nghiệm Lab 2 (OOD Stress Test, Trade-off & $K$-shot Sweep), Log W&B & Xuất biểu đồ
* **Kho lưu trữ & Theo dõi:**
  * **Weights & Biases (Public):** [https://wandb.ai/tghien/Intro2ML-Group05](https://wandb.ai/tghien/Intro2ML-Group05) *(dùng chung project với Lab 1, gắn tag riêng `lab2`)*
  * **Checkpoint kế thừa từ Lab 1:** `base_model.pth` từ run [`7p556r1c`](https://wandb.ai/tghien/Intro2ML-Group05/runs/7p556r1c) (`seed = 2026`, ResNet-20 trên 60 lớp Base CIFAR-100, centroid acc `70.67%`)
* **Mốc thời gian (10 ngày):**
  * **Khởi động Giai đoạn 2:** `25/11/2026`
  * **Đóng gói hoàn chỉnh (Audit Gate — trước hạn 24h):** `04/12/2026`
  * **Hạn nộp chính thức trên Moodle:** `05/12/2026`
  * **Buổi vấn đáp cuối kỳ (Poster Workshop):** Sau ngày `05/12/2026` vài ngày

---

## I. MỤC TIÊU & QUY CHUẨN BẮT BUỘC ("LUẬT THÉP" GÓI NỘP 2)

### 1. Trọng số đánh giá liên quan
* **Poster (M3 Critique + Lab 2 Empirics): `50%` tổng điểm môn học.**
* **Chất lượng kho mã nguồn, kỷ luật theo dõi W&B & định dạng sản phẩm: `5%` tổng điểm.**
* **Hình thức bảo vệ:** Thi vấn đáp trực tiếp tại **Poster Workshop** — đứng cạnh poster A2, thuyết trình và trả lời câu hỏi của giám khảo.

### 2. Quy chuẩn kỹ thuật của Poster & Thực nghiệm
1. **Định dạng Poster:**
   * **Đúng 1 file `.pptx` duy nhất chứa đúng 1 slide**, kích thước **khổ dọc A2 (Portrait A2: `42.0 cm × 59.4 cm` / `16.54 in × 23.39 in`)**.
   * **Ngôn ngữ trên Poster:** **Tiếng Anh** (đồng bộ với Slide Deck Gói 1 và thuật ngữ bài báo NeurIPS).
   * **Công cụ:** Dựng layout trực tiếp trên PowerPoint; sơ đồ minh họa lý thuyết tự vẽ (Figma/Draw.io/PowerPoint) và biểu đồ thực nghiệm xuất từ `matplotlib` độ phân giải cao (≥ 300 DPI) lưu trong `poster/assets/`. Tuyệt đối không cắt dán hình từ bài báo gốc.
2. **Cấu trúc ghép cặp bắt buộc:**
   * Mốc 3 (*Phản biện lý thuyết*) và Lab 2 (*Thực nghiệm kiểm chứng*) tách bạch về vai trò nhưng **đặt cạnh nhau theo từng cặp Vấn đề 1–1** trên poster: mỗi hạn chế lý thuyết đi liền với bằng chứng đo đạc thực tế của chính hạn chế đó.
   * Đáp ứng đủ tối thiểu: **3 Điểm mạnh** (có bằng chứng từ Reading / Lab 1), **2 Hạn chế lý thuyết** (có thực nghiệm kiểm chứng), và **2 Hướng phát triển tương lai**.
3. **Kỷ luật mã nguồn & W&B:**
   * Tự viết mới hoàn toàn các script Lab 2 trong `src/`, cố định `seed = 2026`, đầy đủ docstrings chuẩn PEP8.
   * Mọi lượt chạy Lab 2 phải log công khai lên `Intro2ML-Group05` với **`tags=["lab2", ...]`**.
   * Mọi con số và biểu đồ trên Poster phải ghi rõ **W&B Run ID / Link** để truy vết trực tiếp.
   * Commit Git đều đặn theo từng đầu việc ("commit early and often"), cập nhật đầy đủ bảng ánh xạ trong `README.md`.

---

## II. TRỤC NỘI DUNG PHẢN BIỆN & THỰC NGHIỆM (2 CẶP CỐT LÕI)

```text
┌───────────────────────────────────────────────────────────────────────────────┐
│                    M3 (THEORY CRITIQUE)  <── 1:1 PAIR ──>  LAB 2 (EMPIRICS)    │
├───────────────────────────────────────────────────────────────────────────────┤
│ 3 Strengths (Backed by Lab 1: 7p556r1c, mq51zgks, phq5eqnt)                   │
├───────────────────────────────────────────────────────────────────────────────┤
│ Limitation 1: Semantic Overlap Assumption    │ Exp 1A: SVHN OOD (32x32 RGB)   │
│ & Softmax Sum-to-One Forcing (No Rejection)  │ Exp 1B: CIFAR-100 Sim-Split    │
├──────────────────────────────────────────────┼────────────────────────────────┤
│ Limitation 2: Base-New Trade-off Paradox     │ Exp 2A: FNR/FPR/TBR/TNR &      │
│ (R->W vs W->R) & Shot-Count Blindness (K)    │         R->W vs W->R Anatomy   │
│                                              │ Exp 2B: K-Shot Sweep (1..50)   │
│                                              │ Exp 2C: Adaptive Gate Baseline │
├──────────────────────────────────────────────┴────────────────────────────────┤
│ 2 Future Directions: (1) Similarity-Gated Adaptive alpha_n                    │
│                      (2) Margin-Preserving / Inter-Session Calibration        │
└───────────────────────────────────────────────────────────────────────────────┘
```

### 1. Ba Điểm mạnh (Strengths — dẫn chứng từ Reading & Lab 1)
1. **Zero Catastrophic Forgetting via Frozen Manifold:** Đóng băng $\phi_\theta$ sau Session 0 giúp bảo toàn gần như nguyên vẹn tri thức cũ — run [`mq51zgks`](https://wandb.ai/tghien/Intro2ML-Group05/runs/mq51zgks) ghi nhận `BAcc` chỉ giảm `3.52` pp (`70.67% → 67.15%`) xuyên suốt 8 phiên mở rộng.
2. **Training-Free & Ultra-Low Incremental Latency:** Hiệu chuẩn đóng-form không lan truyền ngược ($\mathcal{O}(B \cdot d)$ phép toán vector mỗi lớp mới); toàn bộ 8 incremental sessions trên CIFAR-100 hoàn tất trong `~17s` (run `mq51zgks`).
3. **Effective Same-Domain Variance Reduction (James-Stein Shrinkage):** Khi lớp mới cùng miền ngữ nghĩa, tổ hợp lồi cải thiện rõ rệt phân lớp mới và cân bằng Base–New — run [`phq5eqnt`](https://wandb.ai/tghien/Intro2ML-Group05/runs/phq5eqnt) cho thấy tăng $\alpha$ từ `0.0 → 0.7` (tại $\tau = 16$) nâng `NAcc` từ `11.40% → 14.68%` (`+3.28` pp) và `HMean` từ `19.50% → 23.81%`.

### 2. Hai Cặp Hạn chế Lý thuyết (M3) ↔ Thực nghiệm Kiểm chứng (Lab 2)

#### Cặp 1: Giả định Semantic Overlap & Thiếu cơ chế từ chối OOD
* **Phản biện lý thuyết (M3):**
  * **Giả định ngầm:** Eq. (5)–(7) mặc định mọi lớp mới $\mathbf{c}_n$ đều biểu diễn được trong bao lồi của $B$ base prototypes ($\Delta \mathbf{c}_n = \sum_{b=0}^{B-1} w_{b,n}\mathbf{c}_b$).
  * **Thiếu sót toán học:** Softmax (Eq. 6) ép $\sum_{b=0}^{B-1} w_{b,n} = 1$ ngay cả khi mọi độ tương đồng cosine $\cos(\mathbf{c}_n, \mathbf{c}_b)$ đều rất nhỏ hoặc âm; phép chuẩn hóa L2 sau tổ hợp lồi tiếp tục khuếch đại độ lệch góc khi $\|\Delta \mathbf{c}_n\|_2$ nhỏ. *(Ghi chú: bài báo không có Theorem/Lemma hình thức nào; ở Eq. (7) trang 7 paper in sót $b=0$ nên nhóm chủ động dùng đúng tổng $\sum_{b=0}^{B-1} w_{b,n}\mathbf{c}_b$ khớp Eq. 6).*
* **Thực nghiệm kiểm chứng (Lab 2 — `src/stress_test_ood.py`, tái sử dụng `base_model.pth`):**
  * **Exp 1A — Cross-Domain OOD Sessions (SVHN):** Dùng checkpoint CIFAR-100 Base (`60` lớp vật thể/tự nhiên), cho các phiên incremental học **10 lớp chữ số đường phố SVHN** (native `32×32` RGB, chia 2 sessions 5-way 5-shot hoặc 5 sessions 2-way 5-shot, lặp nhiều seed support để ổn định). So sánh $\alpha = 0.0$ (Uncalibrated NCM) vs $\alpha \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$.
  * **Exp 1B — Controlled Semantic-Distance Split ngay trong CIFAR-100:** Tính điểm tương đồng cực đại $s_n^{\max} = \max_b \cos(\mathbf{c}_n, \mathbf{c}_b)$ cho 40 lớp mới của CIFAR-100, sắp xếp/nhóm thành các phân đoạn từ *High Semantic Overlap* → *Low Semantic Overlap*, đo độ chênh $\Delta\text{NAcc}(\alpha) = \text{NAcc}(\alpha) - \text{NAcc}(0)$ theo từng mức độ tương đồng.
  * **Giả thuyết kiểm chứng:** Khi độ tương đồng ngữ nghĩa giảm thấp hoặc chuyển sang OOD (SVHN), đường cong hiệu năng của TEEN ($\alpha > 0$) rơi xuống **dưới mức đối chứng $\alpha = 0.0$** (*negative calibration / semantic distortion*).

#### Cặp 2: Nghịch lý Đánh đổi Base–New (`R→W` vs `W→R`) & Mù với cỡ mẫu $K$-shot
* **Phản biện lý thuyết (M3):**
  * **Nghịch lý hình học (Section 4.1 vs Section 5.2):** Section 4.1 chẩn đoán lớp mới hay bị nhận nhầm *vào chính lớp base giống nhất* (TBR cao), nhưng Eq. (7) lại **kéo** prototype lớp mới tiến *gần hơn* tới cụm base giống nhất đó mà không có chứng minh nào cho thấy biên Cosine mới giữ nguyên được tính phân tách cho lớp Base. Thực tế, Table 1 & Fig. 3b của bài báo cho thấy `FNR` tăng mạnh (`13.78% → 18.75%` ở S8) và lỗi `R→W` xảy ra chủ yếu ở Base Class — tức là **đánh đổi trực tiếp Base Accuracy lấy Novel Accuracy**, không phải cải thiện miễn phí.
  * **Mù với cỡ mẫu $K$ ($\alpha$ cố định toàn cục):** Theo thống kê mẫu, phương sai ước lượng thô giảm theo $\text{Cov}(\mathbf{c}_n) = \frac{1}{K}\Sigma_n$. Khi $K$ tăng từ $5 \to 20, 50$, $\mathbf{c}_n$ đã tiến gần tâm thật, nhưng $\alpha$ cố định vẫn ép kéo về base prior $\Delta\mathbf{c}_n$, đưa thêm **chệch hệ thống (bias)** vào ước lượng.
* **Thực nghiệm kiểm chứng (Lab 2 — `src/analyze_tradeoff_shots.py` & `src/adaptive_calibration.py`):**
  * **Exp 2A — Giải phẫu `FNR/FPR`, `TBR/TNR` và `R→W` vs `W→R`:** Bổ sung hàm đo đúng Eq. (2), Eq. (3) và tỷ lệ dịch chuyển dự đoán (`UC`, `W→R` trên New, `R→W` trên Base) trên CIFAR-100 khi quét $\alpha \in \{0.0, 0.1, \dots, 0.9\}$. Vẽ đường cong đánh đổi `Base R→W Loss` vs `Novel W→R Gain`.
  * **Exp 2B — Khảo sát độ nhạy cỡ mẫu $K$-shot ($K \in \{1, 3, 5, 10, 20, 50\}$):** So sánh $\alpha = 0.0$ vs $\alpha \in \{0.1, 0.5, 0.7\}$ khi số ảnh support mỗi lớp mới tăng dần. Chỉ ra điểm giao cắt (crossover point) nơi hiệu chuẩn cố định bắt đầu gây hại cho cả `NAcc` và `AvgAcc`.
  * **Exp 2C — Replacement Baseline (*Similarity-Gated Adaptive $\alpha_n$*):** Cài đặt một biến thể đơn giản không cần train thêm:
    $$\alpha_n = \alpha_0 \cdot \text{clip}\!\left(\frac{s_n^{\max} - \gamma}{1 - \gamma},\, 0,\, 1\right) \cdot \sqrt{\frac{5}{K}}$$
    (với $s_n^{\max} = \max_b \cos(\mathbf{c}_n, \mathbf{c}_b)$ và ngưỡng $\gamma$, hoặc cổng theo entropy của $w_{b,n}$). Chạy đối chiếu trên cả CIFAR-100 và SVHN OOD để chứng minh khả năng triệt tiêu negative transfer của Hướng phát triển 1.

### 3. Hai Hướng phát triển Tương lai (Future Directions)
1. **Similarity-Gated & Sample-Aware Adaptive Calibration ($\alpha_n$):** Tự động điều tiết cường độ kéo theo độ tin cậy ngữ nghĩa ($s_n^{\max}$, entropy của $w_{b,n}$) và cỡ mẫu $K$, cho phép phương pháp tự tắt hiệu chuẩn khi gặp lớp OOD hoặc dữ liệu nhiều shot (được minh họa trực tiếp qua Exp 2C).
2. **Margin-Preserving & Inter-Session Calibration:** Tách thành phần trực giao với vector nối tâm Base gần nhất để giảm `R→W` trên các lớp Base, đồng thời mở rộng tập mỏ neo hiệu chuẩn sang cả các prototype lớp mới đã tích lũy ổn định ở các phiên trước.

---

## III. MA TRẬN PHÂN CÔNG CHÉO CÁNH (HIÊN & LONG)

| Hạng mục | Long (Lead Code & Stress Testing) | Hiên (Nhóm trưởng — M3, Adaptive Baseline & Poster) | Kiểm duyệt chéo |
| :--- | :--- | :--- | :--- |
| **Lý thuyết Phản biện (M3)** | Rà soát công thức toán, kiểm tra lại lỗi Eq. (7) & tính chính xác lập luận hình học. | Viết hoàn chỉnh khung 3 Điểm mạnh, 2 Hạn chế lý thuyết, 2 Hướng phát triển. | Thống nhất thuật ngữ Tiếng Anh dùng trên Poster. |
| **Mã nguồn & W&B (Lab 2)** | Viết `src/stress_test_ood.py` (Exp 1A, 1B) & `src/analyze_tradeoff_shots.py` (Exp 2A, 2B); chạy Colab, log W&B tag `lab2`. | Viết & chạy `src/adaptive_calibration.py` (Exp 2C: Adaptive Gate baseline trên CIFAR-100 + SVHN OOD), log W&B tag `lab2`. | Cả hai kiểm tra `seed=2026`, docstrings PEP8, link W&B public. |
| **Trực quan & Poster A2** | Xuất biểu đồ `matplotlib` 300 DPI cho Exp 1A, 1B, 2A, 2B (gắn Run ID lên chú thích). | Xuất biểu đồ Exp 2C; tự vẽ sơ đồ hình học 2D minh họa OOD & `R→W`; dựng **Poster A2 dọc `.pptx`** (Tiếng Anh). | Kiểm tra bố cục 1-1: M3 bên cạnh Lab 2, không sai số liệu. |
| **Repo & Tài liệu** | Kiểm tra lại lệnh CLI tái lập cho script của mình. | Cập nhật `README.md` (mục Lab 2 + Mapping Table + CLI); chạy Audit Gate ngày `04/12`. | Kiểm tra public link trên trình duyệt ẩn danh trước khi nộp. |

---

## IV. KẾ HOẠCH HÀNH ĐỘNG 10 NGÀY (25/11 – 05/12/2026)

```text
25/11 ── Chặng 1: Chốt M3 & Code Lab 2 (4 ngày) ────────────── 28/11
29/11 ── Chặng 2: Chạy W&B, Vẽ Sơ đồ & Dựng Poster A2 (4 ngày) 02/12
03/12 ── Chặng 3: Rà soát, README & Audit Nộp Bài (2 ngày) ─── 04/12 ── [05/12 DEADLINE]
```

### Quy ước Lưu trữ Số liệu & Tài nguyên (Lab 2 → Poster)
* Thư mục `poster/` nằm ở **ngoài cùng của repo** (tách biệt hoàn toàn với `src/` và `slides/assets/` của Gói 1):
  * `W&B Public (Intro2ML-Group05, tag: lab2)`: Lưu log chạy thực tế & đồ thị mặc định của W&B làm **bằng chứng truy vết bắt buộc** cho Lab 2.
  * `poster/results/*.json` & `poster/results/summary.md`: Lưu số liệu sạch đã chốt (2 chữ số thập phân + W&B Run ID/URL) để Hiên và Long dùng chung khi vẽ biểu đồ, điền `poster/notes.md` và cập nhật `README.md`.
  * `poster/assets/*.png`: Lưu 100% biểu đồ mới của Lab 2 (300 DPI) và sơ đồ lý thuyết tự vẽ cho Poster A2.

### Chặng 1: Chốt Khung Phản biện M3 & Viết Mã nguồn Lab 2 (`25/11 – 28/11`)

* **Ngày 25/11 (Thứ Tư) — Khởi động & Chốt thiết kế:**
  * [x] *Chung:* Thống nhất 2 cặp M3–Lab 2, xác nhận lại vị trí lưu `base_model.pth` (`7p556r1c`) trên Google Drive/Colab.
    * *Input:* `project-statement/4-critique.md`, `5-empirics.md`, `slides/notes.md`.
    * *Output & Lưu trữ:* Tài liệu kế hoạch `masterplan/3rd-milestone.md`.
  * [x] *Hiên:* Tạo cấu trúc `poster/assets/` ở thư mục gốc; bắt đầu phác thảo nội dung Tiếng Anh cho 3 Strengths, 2 Limitations, 2 Future Directions.
    * *Input:* Paper PDF, `README.md`, `slides/notes.md`.
    * *Output & Lưu trữ:* Thư mục `poster/assets/` và bản nháp `poster/notes.md`.
  * [x] *Long:* Kiểm tra lại `src/utils.py`, `src/calibration.py` và `src/eval_incremental.py` để thống nhất hàm dùng chung cho Lab 2.
    * *Input:* `src/utils.py`, `src/calibration.py`, `src/eval_incremental.py`.
    * *Output & Lưu trữ:* Ghi chú danh sách hàm tái sử dụng (`compute_fscil_metrics`, `calibrate_new_prototypes`, `seed_everything`) và chuẩn JSON output sẽ xuất vào `poster/results/`.

* **Ngày 26/11 (Thứ Năm) — Viết Script Thực nghiệm 1 (OOD & Semantic Split):**
  * [x] *Long:* Viết `src/stress_test_ood.py` hỗ trợ nạp `base_model.pth`, chạy incremental với **SVHN** (`torchvision.datasets.SVHN`, 32×32) và **CIFAR-100 Semantic-Distance Split**, log W&B `tags=["lab2", "ood"]`.
    * *Input:* `src/models.py`, `src/dataset.py`, `src/calibration.py`, `base_model.pth` (`7p556r1c`).
    * *Output & Lưu trữ:* `src/stress_test_ood.py` (commit Git) + cấu hình xuất số liệu ra `poster/results/exp1_ood_svhn.json` và `poster/results/exp1_semantic_split.json`.
    * *Bàn giao:* Script chạy được từ CLI với `--seed 2026`.
  * [x] *Hiên:* Hoàn thành rà soát bản nháp văn bản M3 (đối chiếu kỹ từng phương trình Eq. 2–7 trong paper và số liệu Lab 1).
    * *Input:* Paper PDF, `slides/notes.md`, `README.md`.
    * *Output & Lưu trữ:* `poster/notes.md` (hoàn chỉnh phần M3 + IEEE footnotes, gắn nhãn rõ các `[TEMPLATE: ...]`).

* **Ngày 27/11 (Thứ Sáu) — Viết Script Thực nghiệm 2 (Trade-off & $K$-shot):**
  * [x] *Long:* Viết `src/analyze_tradeoff_shots.py` tính đầy đủ `FNR`, `FPR`, `TBR`, `TNR`, `UC`, `W→R`, `R→W` theo $\alpha$, và quét $K \in \{1, 3, 5, 10, 20, 50\}$, log W&B `tags=["lab2", "tradeoff-kshot"]`.
    * *Input:* `src/models.py`, `src/dataset.py`, `src/calibration.py`, `base_model.pth`.
    * *Output & Lưu trữ:* `src/analyze_tradeoff_shots.py` (commit Git) + cấu hình xuất số liệu ra `poster/results/exp2_tradeoff_anatomy.json` và `poster/results/exp2_kshot_sweep.json`.
    * *Bàn giao:* Script chạy được từ CLI với `--seed 2026`.
  * [x] *Hiên:* Thiết kế khung lưới (wireframe) Poster A2 dọc trên PowerPoint, chia sẵn các ô ghép cặp 1-1 cho Cặp 1 và Cặp 2.
    * *Input:* Bố cục mục 4 trong `poster/notes.md`.
    * *Output & Lưu trữ:* File khung `poster/poster_Group05_TEEN.pptx` (1 slide, kích thước A2 Portrait `42.0 cm × 59.4 cm`).

* **Ngày 28/11 (Thứ Bảy) — Viết Adaptive Gate Baseline & Checkpoint Chặng 1:**
  * [x] *Hiên:* Viết `src/adaptive_calibration.py` cài đặt *Similarity-Gated Adaptive $\alpha_n$* (Exp 2C), kiểm thử trên cả CIFAR-100 và SVHN OOD, log W&B `tags=["lab2", "adaptive-gate"]`.
    * *Input:* `src/calibration.py`, `src/stress_test_ood.py`, `base_model.pth`.
    * *Output & Lưu trữ:* `src/adaptive_calibration.py` (commit Git) + cấu hình xuất số liệu ra `poster/results/exp2_adaptive_gate.json`.
  * [ ] *Chung (Họp Checkpoint 1 — 30 phút):* Chạy smoke-test cả 3 script trên Colab GPU để đảm bảo không lỗi đường dẫn/dataset/JSON trước khi chạy chính thức.
    * *Input:* `src/stress_test_ood.py`, `src/analyze_tradeoff_shots.py`, `src/adaptive_calibration.py`.
    * *Output & Lưu trữ:* Xác nhận 3 script chạy thông suốt và sinh đúng cấu trúc file trong `poster/results/`.

---

### Chặng 2: Chạy Thực nghiệm Chính thức, Xuất Biểu đồ & Dựng Poster (`29/11 – 02/12`)

* **Ngày 29/11 (Chủ Nhật) — Chạy W&B Thực nghiệm 1 & 2:**
  * [x] *Long:* Chạy chính thức `src/stress_test_ood.py` (Exp 1A, 1B) và `src/analyze_tradeoff_shots.py` (Exp 2A, 2B) với `seed=2026` (thêm 3 seeds cho SVHN 5-shot nếu cần error bar).
    * *Input:* `base_model.pth` (`7p556r1c`), các script đã smoke-test.
    * *Output & Lưu trữ:* Run W&B công khai (`tags=["lab2", ...]`) + 4 file JSON (`exp1_ood_svhn.json`, `exp1_semantic_split.json`, `exp2_tradeoff_anatomy.json`, `exp2_kshot_sweep.json`) trong `poster/results/` (kèm Run ID & URL).
    * *Bàn giao:* Push 4 file `.json` lên Git để Hiên lấy số liệu trực tiếp.
  * [x] *Hiên:* Chạy chính thức `src/adaptive_calibration.py` (Exp 2C) với `seed=2026` trên cả CIFAR-100 và SVHN OOD.
    * *Input:* `base_model.pth`, `src/adaptive_calibration.py`.
    * *Output & Lưu trữ:* Run W&B công khai (`tags=["lab2", "adaptive-gate"]`) + `poster/results/exp2_adaptive_gate.json`.

* **Ngày 30/11 (Thứ Hai) — Xuất Bộ Biểu đồ & Tự vẽ Sơ đồ Lý thuyết:**
  * [x] *Long:* Viết script vẽ 4 biểu đồ chuẩn xuất bản (300 DPI, font chữ lớn dễ đọc trên A2, nền trắng, chú thích rõ W&B Run ID) từ JSON.
    * *Input:* 4 file `.json` trong `poster/results/`.
    * *Output & Lưu trữ:* `poster/assets/exp1a_svhn_ood.png`, `exp1b_semantic_quartiles.png`, `exp2a_tradeoff_rw_wr.png`, `exp2b_kshot_crossover.png` + tổng hợp số liệu sạch vào `poster/results/summary.md`.
    * *Bàn giao:* Push `poster/assets/*.png` và `poster/results/summary.md` lên Git.
  * [x] *Hiên:* Tự vẽ 2 sơ đồ minh họa hình học (OOD Vector Distortion & Base–New Boundary Encroachment `R→W` vs `W→R`) + xuất biểu đồ/bảng Exp 2C.
    * *Input:* `poster/notes.md`, `poster/results/exp2_adaptive_gate.json`.
    * *Output & Lưu trữ:* `poster/assets/diagram_ood_distortion.png`, `poster/assets/diagram_boundary_encroachment.png`, `poster/assets/exp2c_adaptive_gate.png`.

* **Ngày 01/12 (Thứ Ba) — Dựng Poster A2 Dọc Bản Nháp Hoàn chỉnh (v1):**
  * [x] *Hiên:* Thay toàn bộ `[TEMPLATE: ...]` trong `poster/notes.md` bằng số liệu thật từ `poster/results/summary.md`, sau đó lắp ráp toàn bộ chữ, sơ đồ tự vẽ, biểu đồ và QR Code (GitHub + W&B) vào file `.pptx`.
    * *Input:* `poster/notes.md`, `poster/results/summary.md`, toàn bộ ảnh trong `poster/assets/`.
    * *Output & Lưu trữ:* `poster/notes.md` (đã điền đủ số thật + Run ID) và `poster/poster_Group05_TEEN.pptx` bản nháp v1.
  * [x] *Long:* Đối chiếu chéo 100% số liệu, Run ID W&B và công thức trên bản nháp v1 với `poster/results/summary.md`.
    * *Input:* `poster/poster_Group05_TEEN.pptx` (v1), `poster/results/summary.md`.
    * *Output & Lưu trữ:* Danh sách chỉnh sửa lỗi số liệu/nhãn trục (nếu có) gửi lại Hiên.

* **Ngày 02/12 (Thứ Tư) — Checkpoint Chặng 2 (Review Thẩm mỹ & Độ đọc A2):**
  * [ ] *Chung (Họp Checkpoint 2 — 45 phút):* Xuất thử Poster sang PDF, zoom đúng tỷ lệ A2 (đọc ở khoảng cách ~1m) để kiểm tra cỡ chữ (tiêu đề ≥ 36–48pt, nội dung ≥ 18–24pt, chú thích ≥ 14pt) và độ thoáng bố cục.
    * *Input:* `poster/poster_Group05_TEEN.pptx` (v1).
    * *Output & Lưu trữ:* Bản PDF review tạm (không commit nếu nặng) + checklist các điểm cần chỉnh sửa cho ngày `03/12`.

---

### Chặng 3: Tinh chỉnh, Cập nhật README, Audit Gate & Nộp Bài (`03/12 – 05/12`)

* **Ngày 03/12 (Thứ Năm) — Tinh chỉnh Poster & Cập nhật `README.md`:**
  * [x] *Hiên:* Chỉnh sửa bố cục, khoảng thở, căn gióng trên Poster theo feedback ngày `02/12`; cập nhật `README.md` (mục Lab 2, bảng W&B Mapping Table cho `exp1a`, `exp1b`, `exp2a`, `exp2b`, `exp2c` và lệnh CLI).
    * *Input:* Feedback Checkpoint 2, `poster/results/summary.md`, `poster/poster_Group05_TEEN.pptx`.
    * *Output & Lưu trữ:* `poster/poster_Group05_TEEN.pptx` (bản hoàn thiện) và `README.md` (commit Git).
  * [x] *Long:* Kiểm tra lại toàn bộ docstrings PEP8 cho 3 script mới, cập nhật `requirements.txt` (nếu có), và dọn sạch file tạm khỏi repo.
    * *Input:* Toàn bộ thư mục `src/`, `requirements.txt`.
    * *Output & Lưu trữ:* Repo sạch sẽ sẵn sàng cho Audit Gate.

* **Ngày 04/12 (Thứ Sáu) — AUDIT GATE & NỘP TRƯỚC HẠN 24 GIỜ:**
  * [ ] *Chung:* Rà soát toàn bộ Bảng kiểm tra chất lượng (Mục V bên dưới), kiểm tra link GitHub & W&B trên trình duyệt ẩn danh.
    * *Input:* `poster/poster_Group05_TEEN.pptx`, `README.md`, W&B Project `Intro2ML-Group05`.
    * *Output & Lưu trữ:* Đánh dấu hoàn thành 100% checklist Mục V.
  * [ ] *Hiên:* Nộp file `poster/poster_Group05_TEEN.pptx` và link GitHub repo công khai lên Moodle trong ngày `04/12`.
    * *Input:* `poster/poster_Group05_TEEN.pptx`, URL GitHub repo.
    * *Output & Lưu trữ:* Ảnh chụp màn hình xác nhận nộp bài thành công trên Moodle.

* **Ngày 05/12 (Thứ Bảy) — Hạn chót Moodle (Ngày dự phòng & Chuẩn bị Vấn đáp):**
  * [ ] *Chung:* Dự phòng xử lý sự cố kỹ thuật (nếu có); bắt đầu soạn kịch bản thuyết trình 3–5 phút đứng cạnh Poster và danh sách câu hỏi phản biện giả định cho buổi **Poster Workshop** sau `05/12`.
    * *Input:* `poster/poster_Group05_TEEN.pptx`, `poster/notes.md`, `poster/results/summary.md`.
    * *Output & Lưu trữ:* Tài liệu ôn tập vấn đáp `poster/workshop_qa.md`.

---

## V. BẢNG KIỂM TRA CHẤT LƯỢNG TRƯỚC KHI NỘP (AUDIT GATE — `04/12/2026`)

* [x] **Định dạng file Poster:** Đúng **1 file `.pptx`** duy nhất, chứa **đúng 1 slide**.
* [x] **Kích thước chuẩn A2 dọc:** Kiểm tra *Slide Size → Custom* đúng Portrait `42.0 cm × 59.4 cm` (`16.54 in × 23.39 in`).
* [x] **Đủ tiêu chuẩn M3:** Có ít nhất **3 Điểm mạnh** (dẫn chứng cụ thể), **2 Hạn chế lý thuyết** (lập luận chặt chẽ), và **2 Hướng phát triển tương lai**.
* [x] **Liên kết 1-1 M3 ↔ Lab 2:** Mỗi hạn chế lý thuyết nằm ngay cạnh biểu đồ/bảng thực nghiệm chứng minh cho chính điểm yếu đó.
* [x] **Truy vết W&B 100%:** Mọi số liệu Lab 1 & Lab 2 trên poster đều có Run ID / Link dẫn trực tiếp về project công khai `Intro2ML-Group05`; các run Lab 2 có tag riêng (`lab2`).
* [x] **Tính liêm chính & Thẩm mỹ:** 100% sơ đồ và biểu đồ do nhóm tự vẽ/tự chạy (không cắt dán hình paper), chữ to rõ đọc được ở khoảng cách trình bày poster.
* [ ] **GitHub Repository Public:** Kiểm tra ở trình duyệt ẩn danh thấy repo public, `README.md` có đầy đủ Mapping Table Lab 1 + Lab 2 và lệnh CLI chạy lại được với `seed=2026`. *(Đã cập nhật xong `README.md` — cần bạn tự mở trình duyệt ẩn danh kiểm tra sau khi `git push`.)*

---

## VI. CHUẨN BỊ CHO POSTER WORKSHOP (SAU `05/12/2026`)

Sau khi nộp bài trên Moodle, hai bạn dành 1–2 buổi luyện tập trả lời 5 câu hỏi "tủ" mà giám khảo thường xoáy sâu:
1. *Tại sao trong Lab 1 bản clean-room chỉ đạt `45.07%` so với `52.64%` của paper, và điều đó có làm thay đổi kết luận ở Lab 2 không?* (Dẫn chứng 2 tầng sai lệch `7p556r1c` vs `wangkiw/TEEN` và chỉ ra `PD = 25.60%` vs `25.52%` hoàn toàn tương đồng).
2. *Tại sao Section 4.1 nói lớp mới bị hút nhầm vào lớp base giống nhất, nhưng Section 5.1 lại kéo prototype lớp mới tiến về chính lớp base đó?* (Giải thích trực giác James-Stein vs đánh đổi `R→W` trên Base như đã đo trong Exp 2A).
3. *Nếu dùng `SVHN` làm OOD cho backbone train trên CIFAR-100, tại sao TEEN tệ hơn cả `alpha = 0.0`?* (Chỉ vào cơ chế Softmax $\sum w_{b,n}=1$ + L2 normalization kéo vector chữ số về cụm vật thể CIFAR-100).
4. *Vì sao khi $K$ tăng lên ($K=20, 50$), hiệu chuẩn cố định của TEEN lại trở nên bất lợi?* (Liên hệ $\text{Cov}(\mathbf{c}_n) = \frac{1}{K}\Sigma_n$ vs Bias-Variance Tradeoff).
5. *Baseline Adaptive Gate (Exp 2C) của nhóm giải quyết vấn đề gì và giới hạn mới của chính nó là gì?* (Chặn được OOD/high-$K$ nhờ cổng tương đồng, nhưng vẫn phụ thuộc vào ngưỡng chọn hoặc chất lượng không gian cosine của backbone Session 0).
