# 01. Tổng Quan Dự Án / Project Overview — Tensor Roofline Studio v3.0

**Tên dự án / Project:** Tensor Roofline Studio v3.0
**Tác giả / Author:** Trương Văn Tình (`tvt987`) — Solution Architect
**Kho mã nguồn / Repository:** `tensor-roofline-studio` (Monorepo: Python 3.12 FastAPI + React 19 + Three.js WebGL2)
**Demo trực tuyến / Live Studio:** `https://tvt987.github.io/tensor-roofline-studio/`

---

## 1. Bài Toán Thực Tế / Real-World Domain Problem

### Tiếng Việt
Các đội ngũ kỹ thuật triển khai mô hình ngôn ngữ lớn (LLM) mã nguồn mở từ `24B` đến `671B` tham số trong môi trường production thường xuyên gặp 4 thất bại nghiêm trọng về hạ tầng GPU khi chỉ dự toán bằng bảng tính đơn giản (`trọng số / VRAM`):

1. **Cấp phát thừa 2x đến 4x cụm GPU (Over-provisioning) hoặc sập OOM:** Không phân tách hai chế độ vật lý hoàn toàn khác nhau của LLM inference: pha **Prefill** bị giới hạn bởi năng lực tính toán Tensor Core (compute-bound, quyết định `TTFT`), trong khi pha **Decode** tự hồi quy bị nghẽn băng thông bộ nhớ HBM (memory-bandwidth-bound, quyết định `TPOT`).
2. **Phân mảnh KV-Cache 62% trên HBM:** Cấp phát bộ nhớ KV liên tục (Contiguous Pre-allocation) theo độ dài ngữ cảnh cực đại gây lãng phí tới `62%` dung lượng HBM quý giá; vLLM **PagedAttention** chia nhỏ KV-cache thành các trang vật lý `16-token` không liên tục và chia sẻ tiền tố hệ thống bằng cơ chế **Copy-on-Write (`CoW`)**, kéo lãng phí xuống dưới `4%`.
3. **Nhiễu chéo Prefill-Decode (Interference Tail-Latency):** Chạy chung Prefill và Decode trên cùng GPU (colocated) khiến các prompt dài (`4096-16384` token) chiếm dụng toàn bộ Tensor Core và chặn đứng batch Decode đang stream, đẩy `P99 TPOT` tăng vọt `2.5x-4x`.
4. **Hiệu ứng gậy khúc côn cầu trong hàng đợi M/G/1 (Queueing Collapse):** Thông lượng tĩnh (`tok/s`) che giấu điểm vỡ SLA thực tế. Dưới lưu lượng ngẫu nhiên có phân phối đuôi dài (`Cv = 0.85`), khi cường độ lưu lượng `rho = lambda / mu` tiến gần `1.0`, độ trễ chờ Pollaczek-Khinchine bùng nổ phi tuyến.

### English
Enterprise ML platform teams deploying `24B-671B` open-weight LLMs routinely over-provision GPU fleets by `2x-4x` or suffer production OOM cascades because static sizing spreadsheets ignore four physical laws of GPU inference:

1. **Dual Roofline Regimes:** Prompt **Prefill** operates at high arithmetic intensity (`FLOP/Byte`) on the Tensor Core compute plateau (`TTFT`), whereas autoregressive **Decode** streams model weights and KV-cache across HBM on the memory-bandwidth ramp (`TPOT`).
2. **KV-Cache Fragmentation Collapse:** Contiguous max-context KV pre-allocation wastes `~62%` of HBM capacity, whereas vLLM **PagedAttention** (`16-token` physical pages + Copy-on-Write shared prefixes) collapses internal waste to `~3.6%` (`0%` external fragmentation).
3. **Colocated Prefill-Decode Interference:** Co-scheduling long-context prefills alongside streaming decode batches causes severe `P99 TPOT` jitter (`2.5x-4x` latency spikes), solved by **DistServe / Splitwise** disaggregated pools across NVLink 5 / NVLink 4 / InfiniBand NDR / RoCEv2.
4. **Stochastic M/G/1 Saturation Cliffs:** Heavy-tailed prompt/output workloads (`Cv ~ 0.85`) trigger Pollaczek-Khinchine queueing blow-ups before `100%` utilization; native **Blackwell NVFP4** (`0.52 B/param`, `9,000 TFLOPS/GPU`) shifts both HBM fit and sustainable RPS cliffs.

---

## 2. Danh Mục Phần Cứng & Mô Hình Thực Tế / Verified Hardware & Model Catalog

Mọi thông số dưới đây được đồng bộ 1:1 giữa `services/roofline-engine-python/app/physics.py` và `web/roofline-studio/src/engines/rooflineEngine.ts`:

### 6 Bộ Tăng Tốc NVIDIA / 6 NVIDIA Accelerators (`GPU_CATALOG`)

| GPU SKU | Kiến trúc / Memory | VRAM (GB) | Băng thông HBM (TB/s) | FP16 (TFLOPS) | FP8 (TFLOPS) | NVFP4 (TFLOPS) | Native NVFP4 | Chi phí ($/h) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `RTX_4090` | Ada Lovelace / GDDR6X | 24 | 1.008 | 330 | 660 | 660 | No | $0.45 |
| `L40S` | Ada Lovelace / GDDR6 | 48 | 0.864 | 362 | 733 | 733 | No | $1.15 |
| `A100_80` | Ampere / HBM2e | 80 | 2.039 | 312 | 312 | 312 | No | $1.85 |
| `H100_80` | Hopper / HBM3 | 80 | 3.350 | 989 | 1,979 | 1,979 | No | $2.95 |
| `H200_141` | Hopper / HBM3e | 141 | 4.800 | 989 | 1,979 | 1,979 | No | $3.85 |
| `B200_192` | Blackwell / HBM3e | 192 | 8.000 | 2,250 | 4,500 | 9,000 | Yes | $6.20 |

### 5 Mô Hình LLM Biên Giới / 5 Frontier LLM Models (`MODEL_CATALOG`)

| Model ID | Tên hiển thị / Display Name | Tổng tham số | Tham số kích hoạt | Số lớp (Layers) | KV Heads / Head Dim | Đặc tính kiến trúc |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| `QWEN3_32B` | Qwen-3 32B Instruct | 32.5B | 32.5B | 64 | 8 / 128 | Dense GQA 64L / 8 KV heads |
| `LLAMA33_70B` | Llama-3.3 70B Instruct | 70.6B | 70.6B | 80 | 8 / 128 | Dense GQA 80L / 8 KV heads |
| `MISTRAL_24B` | Mistral-Small-3 24B | 24.0B | 24.0B | 40 | 8 / 128 | Dense Low-Latency GQA 40L |
| `GEMMA3_27B` | Gemma-3 27B IT | 27.4B | 27.4B | 62 | 16 / 128 | Dense Multimodal GQA 62L / 16 KV |
| `DEEPSEEK_R1_671B` | DeepSeek-R1 671B MoE | 671.0B | 37.0B | 61 | 8 / 128 | Sparse MoE 256 Experts (37B Active) |

---

## 3. Năng Lực Cốt Lõi / Flagship Capabilities

1. **Đài Quan Sát Roofline 3D Thời Gian Thực (`RooflineObservatoryStage`):**
   - Mặt cong Log-Log Roofline 3D (trục cường độ số học `AI`, trục `Batch Size`, trục `TFLOP/s`) với hệ số thực tế `68%` MFU và `82%` hiệu suất băng thông HBM.
   - Mô phỏng đồng thời 128 khối trang vật lý KV-cache (4 trạng thái: `FREE`, `SHARED_PREFIX_COW`, `ACTIVE_KV`, `WASTED_FRAGMENTATION`), mảng tâm thu Tensor Core `16x16` (256 PE với chế độ mặt cắt `Cutaway`), luồng dữ liệu **FlashAttention-3 SRAM Tiling (`228 KiB/SM`)** và tháp bộ nhớ **ZeRO Stage 0-3** trên cụm 8 GPU (`70B`).
2. **Động Cơ Vật Lý Song Sinh Python-TypeScript (1:1 Mathematical Parity):**
   - Mọi công thức từ `physics.py` và `tensor_core_physics.py` (Python FastAPI) được ánh xạ chuẩn xác sang `rooflineEngine.ts` và `tensorCorePhysics.ts` (Browser TypeScript), kiểm chứng bằng `tests/golden_vectors.json` với sai số tương đối dưới `1e-9`.
3. **Bàn Phân Tích Chuyên Sâu 5 Mô-đun (`DeepWorkbench`):**
   - **Tab 1 — Roofline & Distributed Memory:** Biểu đồ Log-Log Canvas, bảng đối chiếu FlashAttention-3 vs Naive N^2 IO (1k-32k seq), ZeRO-0..3, Sparse MoE và phân mảnh `TP x PP`.
   - **Tab 2 — Speculative Decoding & KV Quantization Lab:** Công thức đóng `E[accepted] = (1 - alpha^(K+1)) / (1 - alpha)` cùng phân tích mật độ KV-cache `FP16` vs `FP8_E4M3`.
   - **Tab 3 — Disaggregated Prefill-Decode (`DistServe / Splitwise`):** Tối ưu tỷ lệ `P:D` trên cùng ngân sách GPU và so sánh 4 kết nối liên mạng (`NVLink 5 1.8 TB/s`, `NVLink 4 900 GB/s`, `InfiniBand NDR 400G`, `RoCEv2 400GbE`).
   - **Tab 4 — M/G/1 Queueing SLA & Blackwell NVFP4 Matrix:** Đường cong tiệm cận 14 điểm, cảnh báo bão hòa 6 trạng thái (`HEALTHY` -> `OOM_COLLAPSE`) và ma trận cứu hộ 4 chuẩn lượng tử hóa (`FP16`, `FP8`, `INT4_AWQ`, `NVFP4`).
   - **Tab 5 — FinOps & Production Deploy:** Xuất tự động lệnh `vllm serve` (gồm `--quantization modelopt_fp4` cho NVFP4), manifest Kubernetes `apps/v1`, in ấn A4 và xuất hồ sơ JSON chuẩn RFC-8259.

---

## 4. Thế Giới Sống 3D & Các Tác Nhân / Living World 3D Actors

Hệ thống `src/scene/livingRooflineActors.ts` kết hợp bộ điều phối trạng thái `src/engines/rooflineActivityDirector.ts` biến đài quan sát phần cứng thành phòng thí nghiệm GPU sống động ở 60 FPS với **0 PointLights**:

- **Cánh Tay Ma Trận Warp-Scheduler Khớp Kép (Articulated Warp-Scheduler Matrix-Tile Assembler Arm):** Cánh tay robot silicon đen obsidian phối vàng đồng Blackwell gắn cạnh trụ đo CUDA, sở hữu khớp xoay phương vị, cần nâng đôi có ống dẫn quang trung tâm, khớp khuỷu servo kép và ngàm gắp điện từ lấy trực tiếp khối ma trận FP8 ngọc lục bảo từ thanh bus HBM3e cấp thẳng lên đỉnh Compute qua 4 chế độ (`stall-scan`, `tile-transfer`, `fp8-surge`, `ridge-lock`).
- **Trụ Hồ Sơ CUDA // Warp Scheduler Trực Tiếp (`CanvasTexture` 512x288):** Vẽ thời gian thực đồ thị Roofline thu nhỏ, điểm vận hành đang di chuyển, 3 thanh đo `SM TENSOR OCC`, `L1 SRAM HIT`, `HBM3e BUS LOAD` cùng hệ số tiết kiệm IO HBM.
- **24 Xe Trượt Bus Quang HBM3e Tự Hành & 24 Cánh Tản Nhiệt SRAM Chủ Động (`InstancedMesh`):** 12 xe trượt chạy dọc hai thanh bus vàng HBM3e-L2-SM, 6 xe trượt bus quang chạy dọc dốc băng thông HBM qua trạm gắp vào vòng chia khối SRAM ngọc lục bảo, 6 xe bứt phá lên đỉnh Roofline; song hành cùng 16 cánh tản nhiệt vi kênh quanh cụm SM và 8 cánh tản nhiệt dọc tháp HBM3e tự động mở góc theo mức tải Tensor Core.
- **Hệ Thống Vòng Tín Hiệu Vật Lý:** Vòng cảnh báo nghẽn tường bộ nhớ màu hổ phách (Memory-Wall Halo) ở pha Naive GEMM, vòng chia khối L1 SRAM màu ngọc lục bảo (FlashAttention Tiling Halo) và vương miện xác thực hiệu suất cực đại (`Ridge Lock Crown`) đạt `98% MFU`.

---

## 5. Giá Trị Kinh Doanh & Hiệu Quả Kỹ Thuật / Business & Engineering ROI

Dựa trên các vector chuẩn đã kiểm chứng trong `parityAndSecurityGuards.test.ts`:

- **Chứng minh giá trị Blackwell NVFP4 (`2x B200`, `Llama-3.3 70B`, `batch=32`, `KV FP8`):**
  - Trọng số giảm còn `38.18 GB`, băng thông hiệu dụng `13.12 TB/s`, năng lực tính toán hiệu dụng `12,240 TFLOPS`, `Ridge Point = 932.9 FLOP/B`.
  - Thông lượng đạt `18,817.9 tok/s`, `TPOT = 1.7 ms`, chi phí hạ xuống chỉ còn **`$0.183 / 1M tokens`**.
  - Trên cùng tải `12 RPS`, nâng cấp từ `FP16` (`mu = 7.05 RPS`, vỡ hàng đợi) lên `NVFP4` (`mu = 25.06 RPS`, `rho = 0.479`) đưa SLA tổng thể lên **`99.6% HEALTHY`** mà không cần mua thêm GPU.
- **Chứng minh giá trị Disaggregated DistServe (`8x H100`, `3P:5D`, `Llama-3.3 70B FP8`, `NVLink 5`):**
  - Cắt giảm **`61.4%` độ trễ đuôi `P99 TPOT`** (từ `39.71 ms` colocated xuống còn `15.32 ms`), đồng thời tăng **`+248.0%` goodput** (từ `1.34 RPS` lên `4.66 RPS`) trên đúng cùng ngân sách 8 GPU.
  - Định lượng chính xác ưu thế truyền tải `416.0 MB` KV-cache của `NVLink 5` (`0.492 ms`) nhanh gấp **`21.4x`** so với `InfiniBand NDR 400G` (`10.545 ms`).
