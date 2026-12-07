# 02. Hướng Dẫn Sử Dụng / User Guide — Tensor Roofline Studio v3.0

Tài liệu này hướng dẫn từng bước cách tương tác với toàn bộ Đài Quan Sát Roofline 3D, chuỗi biên đạo nhân GPU trực tiếp (Living World) và 5 mô-đun phân tích kỹ thuật trong **Tensor Roofline Studio**.

---

## 1. Thanh Điều Hướng Trên Cùng / Top Masthead Bar

Ngay trên cùng giao diện là thanh điều hướng cố định (`topbar`) giúp điều khiển toàn cục mà không che khuất sân khấu 3D:

1. **Chuyển Ngôn Ngữ (`EN / VI`):** Bấm nút `EN` hoặc `VI` (hoặc phím tắt `L`) để đổi tức thì 100% nhãn giao diện, bảng giải thích 3D và đơn vị kỹ thuật giữa tiếng Anh và tiếng Việt.
2. **Trạng Thái Dung Lượng HBM (`FIT` / `OOM`):** Tự động chuyển màu xanh ngọc (`FIT`) khi tổng `weightsGb + kvPoolGb` nằm trong giới hạn VRAM cụm GPU, hoặc cảnh báo đỏ (`OOM`) ngay khi cấu hình vượt trần bộ nhớ.
3. **Nút Chuyển Nhanh Bàn Phân Tích (`Coupled Workbench` / `Bàn Phân Tích`):** Cuộn thẳng xuống khu vực phân tích chuyên sâu 5 tab bên dưới và đưa sân khấu về chế độ chuẩn để đối chiếu số liệu.
4. **Trình Đọc Tài Liệu Tích Hợp (`Docs & Tech` / `Tài Liệu`):** Mở ngăn kéo tài liệu kỹ thuật 4 chương ngay trong ứng dụng. Khi mở, sự kiện `tvt:pause-bg-webgl` tự động tạm dừng vòng lặp WebGL nền (0% GPU) để việc đọc mượt tuyệt đối; khi đóng sẽ khôi phục ngay tức thì.
5. **Bảng Phím Tắt (`?`):** Bật/tắt bảng tra cứu nhanh các phím điều khiển bàn phím.

---

## 2. Điều Khiển Sân Khấu Roofline 3D / 3D Observatory Stage Controls

Sân khấu chính (`RooflineObservatoryStage`) chiếm trọn vùng hiển thị phía trên bên trái và hỗ trợ đầy đủ cả thao tác HUD lẫn tương tác tia chiếu 3D (Raycasting):

### 2.1. 5 Góc Máy Camera Cài Sẵn (Camera Presets)
Bấm vào cụm nút trên góc trên bên trái sân khấu để camera bay mượt (smooth cubic ease-out trên GPU hoặc chuyển tức thì không giật trên SwiftShader):

| Nút Camera (EN / VI) | ID Preset | Góc quan sát chuyên dụng |
| :--- | :--- | :--- |
| `Ridge 3D` / `Đỉnh 3D` | `hero` | Toàn cảnh đài Roofline 3D, tháp HBM3e, ma trận KV, SM, cánh tay Warp-Scheduler và xe trượt bus quang |
| `HBM Blocks` / `Khối HBM` | `hbm-macro` | Cận cảnh 128 khối trang vật lý KV-cache 16-token trong hố HBM |
| `Prefill/Decode` | `prefill-decode` | Trực diện vòm Roofline so sánh đèn hiệu Prefill (đồng) và Decode (ngọc) |
| `Top-Down` / `Mặt bằng` | `top-down` | Chiếu bằng từ trên xuống toàn bộ bố cục silicon và các tuyến bus dữ liệu |
| `Cutaway` / `Mặt cắt` | `cutaway` | Tự động mở lớp vỏ SM die để quan sát trực tiếp mảng tâm thu `16x16` MMA |

### 2.2. Ánh Sáng Phòng Lab & Chuyển Đổi Nhân Attention / KV
- **`Blackwell` (`Lab Tối`) vs `Light Mode` (`Phòng sạch`):** Đổi đồng bộ môi trường phản xạ IBL (`ObsidianLabPMREM` sang `CleanroomFloodPMREM`), độ tương phản HUD và bảng màu ánh sáng.
- **Nút `Flash-3 SRAM` / `Naive HBM N^2`:** Bật/tắt cơ chế chia khối trên SRAM `228 KiB/SM`, hiển thị trực tiếp hệ số tiết kiệm IO HBM (ví dụ `8.0x`) và thay đổi mật độ luồng dữ liệu trên sân khấu 3D.
- **Nút `Paged KV: 0% Waste` / `Contiguous: xx% Waste`:** So sánh trực quan cấp phát trang không liên tục vLLM với cấp phát liên tục (các khối màu đỏ rực biểu diễn phân mảnh HBM bị bỏ phí).

### 2.3. Điều Khiển Quỹ Đạo, Zoom & Raycasting Trực Tiếp Trên 3D
- **Xoay camera:** Nhấn giữ chuột trái và kéo trên canvas 3D.
- **Phóng to / Thu nhỏ an toàn:** Cuộn chuột bình thường luôn dành cho việc cuộn trang mượt (không bị kẹt bẫy cuộn trang vì `controls.enableZoom = false`). Để zoom 3D, giữ **`Ctrl` / `Cmd` / `Alt` + Cuộn chuột**, hoặc bấm trực tiếp nút **`+` / `-`** ở góc dưới bên phải sân khấu.
- **Tạm dừng / Đặt lại:** Bấm `Pause` / `Orbit` (hoặc phím `Space`) để dừng/chạy xoay tự động và biên đạo; bấm `Reset` (hoặc phím `R`) để đưa camera về góc `Ridge 3D`.
- **Tương tác Click / Hover trực tiếp lên vật thể 3D:**
  - **Nhấp vào từng khối KV trong ma trận 128 khối:** Khóa thẻ thông số chi tiết `PAGE #xxx [R:C]`, hiển thị trạng thái ô (`FREE SLOT`, `SHARED CoW PREFIX`, `ACTIVE KV PAGE`, `CONTIGUOUS WASTE`), dung lượng `KV GB/GPU` và tỷ lệ lãng phí.
  - **Nhấp vào cụm SM Tensor Core:** Mở/đóng ngay chế độ mặt cắt `Cutaway` để soi mảng tâm thu MMA `16x16`.
  - **Nhấp vào tháp HBM3e:** Chuyển đổi nhanh giữa `FlashAttention-3` và `Naive N^2`.
  - **Nhấp vào đèn hiệu Prefill / Decode:** Bay camera vào góc `Prefill/Decode`.
  - **Nhấp vào Cánh tay Warp-Scheduler 3D hoặc Trụ hồ sơ CUDA:** Chuyển sang pha hồ sơ nhân GPU kế tiếp trong chuỗi Living World.

---

## 3. Chuỗi Biên Đạo Nhân GPU Trực Tiếp / Living World 4-Phase Choreography

Ở góc dưới bên trái sân khấu là thanh **`GPU KERNEL LIVING PROFILING`** (`living-profiling-bar`) điều khiển 4 pha tối ưu hóa nhân GPU theo chu kỳ `7.5 giây/pha` (có thể bật/tắt `Auto-Cycle` hoặc bấm chọn thủ công từng pha):

| Pha | Mã | Tên Pha (EN / VI) | Trạng thái Attention | SM Occ / SRAM Hit / HBM Load | Hiệu ứng 3D & Động Học Silicon |
| :---: | :---: | :--- | :---: | :---: | :--- |
| **01** | `naive-gemm` | Naive GEMM / Nhân Ma Trận Cơ Bản | `naive` | `28%` / `18%` / `97%` | Vòng cảnh báo tường bộ nhớ màu hổ phách nhấp nháy mạnh, xe trượt chạy chậm, cánh tay Warp-Scheduler quét stall trên thanh HBM (`stall-scan`) |
| **02** | `sram-tiling` | SRAM Tiling / Chia Khối SRAM L1 | `flash3` | `84%` / `94%` / `36%` | Vòng chia khối SRAM ngọc lục bảo phát sáng, giảm `8.0x` IO HBM, cánh tay gắp khối FP8 truyền tia quang lên đỉnh Compute (`tile-transfer`) |
| **03** | `fp8-tensor` | FP8 Tensor / Tăng Tốc Tensor Core FP8 | `flash3` | `95%` / `96%` / `54%` | 24 xe trượt lam-vàng bứt phá lên sống Roofline (`8.6x` IO cut), cánh tản nhiệt SRAM mở rộng cực đại, cánh tay bơm warp tốc độ cao (`fp8-surge`) |
| **04** | `ridge-lock` | Ridge Lock / Đạt Đỉnh Hiệu Năng GPU | `flash3` | `98%` / `98%` / `62%` | Vương miện xác thực màu ngọc sáng rực tại đỉnh Roofline (`9.2x` IO cut, `98% MFU`), cánh tay giữ khóa đỉnh ổn định (`ridge-lock`) |

---

## 4. Cột Cấu Hình Silicon & Nhân Bên Phải / Right Silicon & Kernel Control Rail

Mọi thay đổi trên cột điều khiển bên phải cập nhật đồng bộ cả sân khấu 3D lẫn 5 mô-đun phân tích phía dưới:

1. **4 Cấu Hình Mẫu Nhanh (Workload Presets):**
   - `H100 · Qwen-32B` (1x H100, Qwen-3 32B)
   - `2x B200 · Llama-70B` (mặc định khi tải trang: 2x B200, Llama-3.3 70B, NVFP4, 12 RPS)
   - `8x B200 · R1-671B` (8x B200, DeepSeek-R1 671B Sparse MoE)
   - `2x H200 · 8k RAG` (2x H200 141GB HBM3e, bối cảnh dài 8,192 token)
2. **Lựa chọn phần cứng & mô hình:** Chọn 1 trong 6 GPU (`RTX 4090` .. `B200 192G`), 1 trong 5 mô hình LLM, và mức song song Tensor (`TP = 1, 2, 4, 8`).
3. **Độ chính xác trọng số (`Weight Precision`):** Chuyển đổi `FP16` (`2.0 B/p`), `FP8` (`1.0 B/p`), `INT4` (`0.56 B/p`), `NVFP4` (`0.52 B/p`, nhân đôi TFLOPS gốc trên B200).
4. **Bộ cấp phát KV & Nhân Attention:** Bật/tắt `Paged KV` vs `Contiguous`, `Flash-3` vs `Naive N^2`, và định dạng KV-cache `KV FP8 (FP8_E4M3)` vs `KV FP16`.
5. **Phân mảnh huấn luyện ZeRO (`Z-0` đến `Z-3`):** Xem trực tiếp cột bộ nhớ 8x GPU 70B co gọn trên sân khấu 3D khi phân mảnh Optimizer (`Z-1`), Gradients (`Z-2`) và Parameters (`Z-3`).
6. **Thanh trượt tải thực tế:** Chỉnh **`Batch Size`** (`1` đến `256`, kèm giới hạn `maxBatchFit` an toàn không OOM) và **`Prompt Context`** (`256` đến `32,768` token), theo dõi ngay 4 chỉ số tóm tắt: `Ridge AI`, `Throughput`, `TTFT / TPOT`, và `Flash IO`.

---

## 5. Quy Trình Phân Tích Trên 5 Mô-đun Chuyên Sâu / 5-Module Deep Workbench Workflows

Cuộn xuống dưới sân khấu 3D (hoặc nhấn phím `1` đến `5`) để thực hiện các quy trình quy hoạch cụm GPU chuyên sâu:

1. **Tab 1 — Roofline & Memory Analysis (Phím `1`):**
   - Quan sát biểu đồ 2D Log-Log Canvas xác định khoảng cách từ điểm Decode tới đường Ridge.
   - Chỉnh số tầng Pipeline Parallel (`PP`) để kiểm chứng dung lượng trọng số mỗi GPU (`TP x PP`) và so sánh mức tiêu thụ HBM của Sparse MoE (`DeepSeek-R1 671B` giữ toàn bộ trọng số trên HBM nhưng chỉ tính FLOPs trên `37B` tham số kích hoạt).
2. **Tab 2 — Speculative Decoding Lab (Phím `2`):**
   - Điều chỉnh số token nháp `K` (`0..8`) và tỷ lệ chấp nhận `alpha` (`0.0..0.96`) để đánh giá hệ số tăng tốc giải mã và đối chiếu dung lượng KV `FP16` vs `FP8_E4M3`.
3. **Tab 3 — Disaggregated DistServe / Splitwise (Phím `3`):**
   - Chọn tổng số GPU cụm (`totalGpus`), kéo số lượng GPU Prefill (`prefillGpus`) và chọn chuẩn kết nối (`NVLINK_5`, `NVLINK_4`, `INFINIBAND_NDR`, `ROCE_400G`).
   - Đọc bảng quét tỷ lệ `P:D` để tìm điểm chia tối ưu (`optimalPrefillGpus`), so sánh mức giảm `P99 TPOT` (`-45%` tới `-65%`) và mức tăng `Goodput RPS` so với kiến trúc chạy chung (colocated).
4. **Tab 4 — M/G/1 Queueing SLA & NVFP4 Rescue (Phím `4`):**
   - Tăng dần tần suất yêu cầu `arrivalRps`, đặt ngưỡng `TTFT SLA` (mặc định `500 ms`), `TPOT SLA` (mặc định `35 ms`) và hệ số biến thiên dịch vụ `serviceCv` (`0.85`).
   - Quan sát đường cong hockey-stick 14 điểm để nhận diện điểm bão hòa `rho -> 1`, sau đó bấm trực tiếp vào dòng **`NVFP4`** trong ma trận 4 chuẩn lượng tử hóa để chuyển đổi cấu hình giải cứu SLA chỉ bằng 1 cú nhấp.
5. **Tab 5 — FinOps & Production Deploy (Phím `5`):**
   - Sao chép lệnh khởi chạy **`vllm serve`** đã nạp sẵn `--tensor-parallel-size`, `--quantization`, `--kv-cache-dtype`, `--enable-prefix-caching`.
   - Sao chép file **Kubernetes `apps/v1` Deployment YAML**, bấm xuất **JSON Architecture Dossier** (`tensor-roofline-dossier-<gpu>.json`) hoặc bấm in báo cáo chuẩn A4.

---

## 6. Bảng Phím Tắt Toàn Cục / Global Keyboard Shortcuts

Mọi phím tắt đều tự động vô hiệu hóa khi con trỏ đang nằm trong ô nhập liệu (`INPUT`, `TEXTAREA`, `SELECT`, `contentEditable`):

| Phím tắt | Chức năng (Tiếng Việt) | Function (English) |
| :---: | :--- | :--- |
| `1` - `5` | Chuyển nhanh giữa 5 tab của Bàn Phân Tích | Switch between the 5 Deep Workbench modules |
| `Space` | Tạm dừng / tiếp tục xoay sân khấu & biên đạo 3D | Pause / resume 3D stage orbit and animation |
| `R` | Đặt lại góc camera `Ridge 3D` và đóng `Cutaway` | Reset camera to `Ridge 3D` hero view & exit cutaway |
| `L` | Đổi ngôn ngữ giao diện `EN / VI` | Toggle `EN / VI` interface locale |
| `?` | Mở / đóng bảng tra cứu phím tắt | Toggle keyboard shortcut legend popover |
| `Escape` | Đóng bảng phím tắt hoặc ngăn kéo tài liệu | Close shortcut popover or Docs & Tech drawer |
