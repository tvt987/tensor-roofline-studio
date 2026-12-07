# 04. Kỹ Năng Kỹ Thuật Đã Dùng / Engineering Skills Matrix — Tensor Roofline Studio v3.0

Tài liệu này tổng hợp bản đồ năng lực ở cấp độ **Solution Architect & Senior/Master Systems Engineer** được chứng minh trực tiếp qua từng mô-đun, thuật toán, shader và hàng rào kiểm thử trong mã nguồn thực tế của **Tensor Roofline Studio v3.0**.

---

## 1. Kiến Trúc Hệ Thống AI & Vật Lý Suy Luận GPU / AI Systems & GPU Inference Architecture

| Năng lực / Skill | Bằng chứng cụ thể trong mã nguồn | Tác động kỹ thuật thực tế |
| :--- | :--- | :--- |
| **Mô hình hóa Log-Log GPU Roofline** | `app/physics.py`, `src/engines/rooflineEngine.ts`, `src/engines/observatoryModel.ts` | Phân tách chính xác chế độ compute-bound (`TTFT`) và HBM-bandwidth-bound (`TPOT`) theo điểm gãy `Ridge Point` với `68% MFU` và `82%` hiệu suất băng thông |
| **Quản lý bộ nhớ HBM & vLLM PagedAttention** | `allocate_paged_blocks()`, `paged_attention_waste()` (`tensor_core_physics.py`, `tensorCorePhysics.ts`) | Mô phỏng bộ cấp phát trang vật lý `16-token`, chia sẻ tiền tố `Copy-on-Write (CoW)` cắt giảm phân mảnh nội bộ từ `~62%` xuống `< 4%` |
| **FlashAttention-3 SRAM Tiling & ZeRO-0..3** | `flashAttentionIo()`, `zeroMemoryPerGpuBytes()`, `tpPpWeightBytesPerGpu()` | Định lượng tiết kiệm IO HBM trên `228 KiB/SM` SRAM (lên tới `8x-9.2x`) và phân bổ bộ nhớ Parameters/Gradients/Optimizer trên cụm 8 GPU `70B` |
| **Kiến trúc Sparse MoE & Blackwell NVFP4** | `MODEL_CATALOG.DEEPSEEK_R1_671B`, `GPU_CATALOG.B200_192`, `WEIGHT_BYTES.NVFP4` | Tách biệt tổng trọng số trên HBM (`671B`) với tham số kích hoạt (`37B`); mô hình hóa native `NVFP4` (`0.52 B/param`, `9,000 TFLOPS`) và phát sinh `--quantization modelopt_fp4` |
| **Phục vụ phân tách DistServe / Splitwise** | `compute_disaggregated_cluster()`, `INTERCONNECT_CATALOG`, `ADR-002` | Chứng minh cắt giảm `45%-65%` độ trễ đuôi `P99 TPOT`, mô hình hóa truyền KV-cache có chồng lấp pipelining trên `NVLink 5`, `NVLink 4`, `IB NDR`, `RoCEv2` |

---

## 2. Lý Thuyết Hàng Đợi Ngẫu Nhiên & FinOps / Stochastic Queueing & Capacity FinOps

| Năng lực / Skill | Bằng chứng cụ thể trong mã nguồn | Tác động kỹ thuật thực tế |
| :--- | :--- | :--- |
| **Lý thuyết hàng đợi M/G/1 Pollaczek-Khinchine** | `compute_queue_sla_analysis()`, `QueueSlaNvfp4Tab.tsx`, `ADR-003` | Tính `mu`, `rho = lambda / mu`, thời gian chờ `W_q`, phân vị `P50/P95/P99` TTFT & TPOT dưới phân phối đuôi dài `Cv = 0.85` kèm chốt an toàn bão hòa (`rho < 0.995`) |
| **Giải mã suy đoán (Speculative Decoding)** | `speculative_expected_tokens()`, `SpeculativeLabTab.tsx` | Ứng dụng công thức đóng `E[accepted] = (1 - alpha^(K+1)) / (1 - alpha)` cân bằng chi phí mô hình nháp và bước xác minh song song |
| **Kỹ thuật FinOps & Tự động hóa triển khai** | `buildArchitectureDossier()`, `FinOpsDeployTab.tsx` | Tính đơn giá `$/1M tokens` chính xác theo giá thuê GPU, sinh tự động CLI `vllm serve`, Kubernetes `apps/v1` YAML và hồ sơ kiến trúc JSON RFC-8259 |

---

## 3. Kỹ Thuật Phần Mềm Đa Ngôn Ngữ & Hợp Đồng API / Cross-Language & API Engineering

- **Dual-Runtime Mathematical Parity (`Python 3.12` + `TypeScript 5.8`):** Duy trì trật tự phép toán đồng nhất giữa `services/roofline-engine-python/` và `web/roofline-studio/src/engines/`, tự động sinh và đối chiếu `tests/golden_vectors.json` (179 kiểm định trong Vitest + pytest với dung sai tương đối `1e-9`).
- **Thiết Kế API Chuẩn Công Nghiệp:** OpenAPI `3.1.0` (`openapi/openapi.yaml`), FastAPI `0.115.12` + Pydantic `2.11.3` với kiểm tra biên nghiêm ngặt (`ge`, `le`, `gt`) và xử lý lỗi HTTP chuẩn hóa (`400`/`422`).
- **Ghi Chép Quyết Định Kiến Trúc (ADR Discipline):** Ba bản ADR hoàn chỉnh (`ADR-001`, `ADR-002`, `ADR-003`) giải trình rõ bối cảnh (Context), quyết định thiết kế (Decision) và hệ quả vận hành (Consequences).
- **Song Ngữ Nghiêm Ngặt (i18n EN / VI Parity):** Bộ từ điển `src/i18n/translations.ts` với hơn 100 khóa được kiểm thử tự động đảm bảo 100% đồng nhất tập khóa giữa tiếng Anh và tiếng Việt.

---

## 4. Đồ Họa 3D Thời Gian Thực, Toán Hình Học & Shader GLSL / 3D Graphics & Living World

- **Lập Trình Shader GLSL Không Tải Ảnh Ngoài:** Tự viết 5 shader chuyên biệt (`RooflineCanopyVolumetricFieldGLSL`, `HbmPagedBlockGLSL`, `SramTileFlowGLSL`, `SystolicMmaGLSL`, `SectionCutawayGLSL`) đạt hiệu ứng Fresnel, lưới đồng mức log-log, sóng tâm thu và đường viền mặt cắt với chi phí ALU thấp.
- **Tổng Hợp Vật Liệu PBR & Môi Trường IBL Thủ Tục:** Viết bộ sinh `DataTexture` tuần hoàn có hạt giống xác định (`proceduralPbrFoundry.ts`) cùng 2 hộp ánh sáng studio PMREM (`ObsidianLabPMREM`, `CleanroomFloodPMREM`) giúp ứng dụng không phụ thuộc tài nguyên mạng bên ngoài.
- **Tối Ưu Vẽ Tập Thể & Toán Học Đường Cong:** Tận dụng `THREE.InstancedMesh` cho 128 trang KV-cache, 256 phần tử xử lý mảng tâm thu, 24 xe trượt bus quang tự hành trượt dọc đường cong `CatmullRomCurve3` và 24 cánh tản nhiệt SRAM/HBM chủ động.
- **Kiến Trúc Living World Xác Định (Deterministic Activity Director):** Tách biệt hoàn toàn máy trạng thái biên đạo thuần túy (`src/engines/rooflineActivityDirector.ts`, kiểm thử đơn vị độc lập) khỏi tầng hoạt hình khớp hóa robot silicon 3D (`src/scene/livingRooflineActors.ts` với `expLerp`, động học cánh tay Warp-Scheduler khớp kép, tia truyền quang FP8 và `CanvasTexture` telemetry 512x288).
- **Kỹ Thuật Camera & Tương Tác Tia Chiếu (Raycasting):** Cài đặt 5 góc máy preset nội suy cubic ease-out, chọn trực tiếp từng đối tượng 3D (`block`, `tensor-core`, `hbm`, `prefill`, `decode`, `warp-arm`, `console`) và kiểm tra đường nhìn không bị che khuất bằng 5 tia `computeHeroLineOfSight`.

---

## 5. Kỹ Thuật Tối Ưu Hiệu Năng 60 FPS / Performance Engineering

- **Quản Trị Vòng Đời WebGL2 Chủ Động (`StudioStageRuntime`):**
  - Tự động nhận diện `high-gpu` vs `balanced-swiftshader` để đặt trần DPR, độ phân giải bóng đổ (`2048px` vs `512px`) và `shadowMap.autoUpdate`.
  - Dùng WebGL2 `fenceSync` + nhường luồng `145 ms` trên SwiftShader và hạ bậc chất lượng động khi GPU thực gặp chuỗi khung hình chậm.
  - Tạm dừng 0% GPU qua `visibilitychange`, `IntersectionObserver`, phát hiện cuộn nhanh `wheel/scroll` và sự kiện tùy biến `tvt:pause-bg-webgl`.
- **Kiểm Soát Bộ Nhớ & Không Cấp Phát Thừa:** Sử dụng `StageScratchPool` tái dùng đối tượng toán học trong vòng lặp khung hình, loại bỏ hoàn toàn `React setState` trong `rAF`, và triển khai `DisposableRegistry` + `scene.traverse()` chống rò rỉ VRAM/WebGL context.
- **Kiến Trúc Đóng Gói & Compositor:** Chia gói `manualChunks` chuẩn hóa đa nền tảng (Windows/Linux), `React.lazy` + `Suspense` cho các mô-đun dưới nếp gấp và trình đọc tài liệu, kết hợp kỷ luật CSS `0 backdrop-filter`, `overflow-x: clip`, `content-visibility: auto`.

---

## 6. Bảo Mật Ứng Dụng, Kiểm Thử Tự Động & CI/CD / Security, Testing & DevOps Rigor

| Trụ cột / Pillar | Triển khai thực tế trong dự án |
| :--- | :--- |
| **Bảo mật OWASP & Zero-XSS** | Header CSP chặt trong `index.html` (`script-src 'self'`, `object-src 'none'`, `base-uri 'self'`, không `unsafe-eval`); trình đọc Markdown thuần React JSX không chèn HTML thô; 2 bài kiểm thử SAST tự quét toàn bộ thư mục `src/` |
| **Kỷ luật Kiểm thử Tự động (320+ tests)** | Python: 70 pytest (`test_api.py`, `test_physics.py`, `test_disaggregated.py`, `test_queue_sla.py`, `test_tensor_core_api.py`, `test_golden_vectors_parity.py`); Web: 252+ Vitest gồm 179 golden vectors, smoothness guards, CSP/SAST/i18n/zero-emoji guards và kiểm thử toàn vẹn tài liệu |
| **Container Hóa An Toàn** | `Dockerfile` dựa trên `python:3.12-slim`, chạy user không đặc quyền `appuser`, cài sẵn `HEALTHCHECK` gọi `/health`, điều phối bằng `docker-compose.yml` |
| **CI/CD Tự Động Hóa (GitHub Actions)** | `.github/workflows/ci-and-deploy.yml`: Chạy song song 2 cổng kiểm định (`python-roofline-engine` Python 3.12 pytest + `web-roofline-studio` Node 22 `npm ci`, `npm test`, `npm run build`, tạo SPA `404.html`), chỉ kích hoạt `deploy-pages` khi cả 2 cổng đạt 100% xanh |
