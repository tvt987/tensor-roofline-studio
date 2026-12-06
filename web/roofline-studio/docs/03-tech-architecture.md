# 03. Công Nghệ Bên Trong / Tech Stack & Architecture — Tensor Roofline Studio v3.0

Tài liệu này mô tả chi tiết cấu trúc công nghệ, các phiên bản thư viện chính xác từ mã nguồn thực tế, kiến trúc động cơ song sinh Python-TypeScript, hệ thống đồ họa WebGL2 60 FPS chống giật SwiftShader và tiêu chuẩn bảo mật OWASP của **Tensor Roofline Studio v3.0**.

---

## 1. Ngăn Xếp Công Nghệ Thực Tế / Verified Tech Stack & Versions

### Frontend Studio (`web/roofline-studio/package.json`)

| Thành phần / Layer | Công nghệ / Package | Phiên bản thực tế | Vai trò kiến trúc |
| :--- | :--- | :--- | :--- |
| UI Runtime | `react`, `react-dom` | `^19.1.0` | Giao diện phản ứng, `React.lazy`, `Suspense`, `createPortal` |
| 3D WebGL2 Engine | `three`, `@types/three` | `^0.176.0` | Đài quan sát Roofline 3D, `InstancedMesh`, custom GLSL, PMREM |
| Ngôn ngữ & Kiểm kiểu | `typescript` | `^5.8.3` | `strict: true`, `target: ES2022`, `moduleResolution: bundler` |
| Build & Code Splitting | `vite`, `@vitejs/plugin-react` | `^6.3.5` / `^4.4.1` | Build ESM `target: esnext`, `base: './'`, `manualChunks` |
| Biểu tượng & Styling | `lucide-react`, `tailwindcss` | `^0.511.0` / `^4.1.4` | CSS biến chuẩn Blackwell, `@media (prefers-reduced-motion)` |
| Kiểm thử tự động | `vitest`, `jsdom` | `^3.1.3` / `^26.1.0` | 252+ bài test vật lý, golden parity, bảo mật & độ mượt |

### Backend Physics Microservice (`services/roofline-engine-python/`)

| Thành phần / Layer | Công nghệ / Package | Phiên bản thực tế | Vai trò kiến trúc |
| :--- | :--- | :--- | :--- |
| Python Runtime | `python:3.12-slim` (Docker non-root) | `3.12` | Thực thi container an toàn dưới user `appuser` + `HEALTHCHECK` |
| API Framework | `fastapi` | `0.115.12` | OpenAPI 3.1.0 (`openapi/openapi.yaml`), REST v3.0 |
| Schema Validation | `pydantic` | `2.11.3` | Ràng buộc nghiêm ngặt miền vật lý (`Field(ge=..., le=...)`) |
| ASGI Server | `uvicorn` | `0.34.2` | Phục vụ cổng `8000`, tích hợp `docker-compose.yml` |
| Testing & HTTP | `pytest`, `httpx` | `8.3.5` / `0.28.1` | 70 bài test API, vật lý, disaggregated, queue SLA & golden parity |

---

## 2. Kiến Trúc Song Sinh Vật Lý 1:1 / Dual-Runtime 1:1 Physics Parity

Hệ thống tuân thủ mẫu kiến trúc **Deterministic Dual-Runtime Twin** (ghi chép đầy đủ tại `docs/ADR-001`, `ADR-002`, `ADR-003`):

```text
+--------------------------------------+       +-----------------------------------------+
| Backend Reference (Python 3.12)      |       | Browser Interactive Twin (TypeScript)   |
| - app/physics.py                     | <===> | - src/engines/rooflineEngine.ts         |
| - app/tensor_core_physics.py         | 1e-9  | - src/engines/tensorCorePhysics.ts      |
| - app/main.py + tensor_core_router   | Parity| - src/engines/observatoryModel.ts       |
+--------------------------------------+       +-----------------------------------------+
                   |                                                |
                   +-----> tests/generate_golden_vectors.py <-------+
                           tests/golden_vectors.json (179 assertions)
```

### Danh Mục Endpoint FastAPI (`app/main.py` & `app/tensor_core_router.py`)
- `GET /health`: Trả về danh mục GPU, model, interconnect, weight precision và phiên bản dịch vụ `3.0.0`.
- `POST /api/v1/roofline`: Tính Roofline, Ridge Point, `TTFT`, `TPOT`, Speculative Speedup, `vllm serve` CLI và Kubernetes YAML.
- `GET /api/v1/paged-blocks`: Phân bổ 128 trang HBM vật lý (PagedAttention CoW vs Contiguous).
- `POST /api/v1/cluster/disaggregated`: Mô phỏng DistServe/Splitwise, so sánh 4 kết nối liên mạng và quét tìm tỷ lệ `P:D` tối ưu.
- `POST /api/v1/cluster/queue-sla`: Động cơ hàng đợi M/G/1 Pollaczek-Khinchine, đường cong hockey-stick 14 điểm và ma trận 4 chuẩn lượng tử hóa NVFP4.
- `/api/v1/tensor-core/*`: Nhóm primitive endpoints (`gpu-specs`, `roofline`, `kv-cache`, `flash-attention-io`, ZeRO, TPxPP, MoE, paged waste, speculative cost).

---

## 3. Động Cơ Đồ Họa 3D, PBR Thủ Tục & 5 Shader GLSL / 3D Graphics & Custom Shaders

Toàn bộ sân khấu 3D (`src/scene/buildRooflineObservatory.ts` + `src/scene/livingRooflineActors.ts`) không tải bất kỳ file ảnh tĩnh hay model ngoài nào; 100% vật liệu, môi trường ánh sáng và shader được tổng hợp thủ tục ngay trong bộ nhớ:

1. **Hệ Thống Ánh Sáng 0 PointLights (Zero PointLight Budget):**
   - Chỉ sử dụng đúng `1 HemisphereLight` + `2 DirectionalLight` (key shadow caster + rim light) kết hợp bề mặt phát sáng (emissive) và bản đồ môi trường PMREM thủ tục (`ObsidianLabPMREM` cho Lab Tối và `CleanroomFloodPMREM` cho Phòng Sạch).
   - Tránh hoàn toàn tình trạng bùng nổ lệnh phân mảnh khi thêm PointLight trên phần cứng đồ họa tích hợp hoặc SwiftShader.
2. **Xưởng PBR Thủ Tục (`src/graphics/proceduralPbrFoundry.ts`):**
   - Sinh hơn 20 `THREE.DataTexture` (albedo, normal, roughness, metalness) cho 5 nhóm bề mặt vật lý: `blackwell-graphite`, `nvfp4-copper`, `brushed-titanium`, `optical-breadboard`, và `silicon-die`, kèm `applyWorldBoxUVs` và bộ quản lý thu hồi bộ nhớ tập trung `DisposableRegistry`.
3. **5 Shader GLSL Tùy Biến (`src/graphics/tensorShaders.ts`):**
   - `RooflineCanopyVolumetricFieldGLSL`: Vẽ mặt cong Log-Log Roofline 3D chuyển sắc ngọc lục bảo sang đồng hổ phách qua đường sống Ridge, kèm lưới đồng mức và hiệu ứng quét thời gian thực.
   - `HbmPagedBlockGLSL`: Vẽ tập thể (`InstancedMesh`) 128 tinh thể trang KV-cache theo thuộc tính per-instance (`aState`, `aSeed`, `aIndex`).
   - `SramTileFlowGLSL`: Mô phỏng dòng chảy khối SRAM của FlashAttention-3 so với luồng đọc HBM N^2.
   - `SystolicMmaGLSL`: Lan truyền sóng chéo trên mảng tâm thu `16x16` PE bên trong cụm SM.
   - `SectionCutawayGLSL`: Lớp vỏ cắt dọc cụm SM die có viền sáng sắc nét.
   - Mọi shader đều được gắn nhãn `material.userData.tvtCustomShader`, tuyệt đối không dùng vòng lặp nhiễu `fbm3` hay đọc texture thừa trong đường nóng.

---

## 4. Chiến Lược Chống Giật 60 FPS & SwiftShader / 60 FPS Anti-Lag Runtime

Lớp lõi `StudioStageRuntime` (`src/graphics/studioStageRuntime.ts`) thực thi đồng thời cơ chế bảo vệ mượt trên GPU thực lẫn trình duyệt không đầu SwiftShader:

1. **Nhận Diện Tầng Phần Cứng Tự Động (`detectRenderTier`):**
   - Phân tích `WEBGL_debug_renderer_info` để phân nhánh `high-gpu` (tối đa `2048px PCFSoftShadowMap`, giới hạn DPR thông minh `1.25` trên iGPU Intel/AMD và `1.5` trên dGPU) so với `balanced-swiftshader` (`maxDpr = 1.0`, `512px PCFShadowMap`, `shadowMap.autoUpdate = false` chỉ vẽ lại bóng khi người dùng đổi trạng thái).
2. **Cơ Chế Kiểm Soát Áp Lực WebGL2 (`fenceSync`) & Yield Compositor:**
   - Luôn cấu hình `preserveDrawingBuffer: false` để tránh treo compositor.
   - Trên SwiftShader, chèn `gl.fenceSync(SYNC_GPU_COMMANDS_COMPLETE, 0)` kiểm tra trạng thái hoàn tất lệnh GPU và nhường luồng `145 ms` bằng `setTimeout` giữa các khung hình nhằm giữ phản hồi UI tức thì.
3. **Thích Ứng Tải Thực & Tạm Dừng 0% GPU (Zero-Waste Lifecycle):**
   - Tự hạ bậc chất lượng (`stepDownHardwareQuality`) nếu phát hiện chuỗi 6 khung hình liên tiếp vượt `24 ms` trên phần cứng thực.
   - Tự tạm dừng render WebGL khi: trang bị ẩn (`visibilitychange`), sân khấu ra khỏi khung nhìn (`IntersectionObserver` với `threshold: 0.05`), người dùng đang cuộn trang nhanh (`scrollingUntilMs` 220 ms), hoặc khi mở cửa sổ tài liệu (`window` event `tvt:pause-bg-webgl` với `{ paused: true }`).
4. **Không `setState` Trong `requestAnimationFrame` & Dọn Rác Tuyệt Đối:**
   - Số đo `FPS` và `cpuMs` (bỏ qua 3 khung biên dịch shader đầu tiên) được ghi trực tiếp vào `fpsReadoutRef.current.textContent`, hoàn toàn không gây React re-render theo khung hình.
   - Dùng bộ đệm tái sử dụng `StageScratchPool` (Vector3, Matrix4, Raycaster) tránh rác GC và thực thi `scene.traverse()` giải phóng triệt để mọi geometry, material, texture, observer và listener khi unmount.
   - Kiểm chứng tầm nhìn nhân vật chính bằng **5-Ray Hero Frustum Line-of-Sight Stencil** (`computeHeroLineOfSight`, yêu cầu `>= 4/5` tia không bị che khuất).

---

## 5. Phân Mảnh Gói Build, CSS Mượt & Bảo Mật OWASP / Code Splitting & OWASP Hardening

1. **Chiến Lược Chia Chunk Vite (`vite.config.ts`):**
   - Chuẩn hóa dấu ngăn cách đường dẫn Windows (`id.split('\\').join('/')`) trước khi phân cụm `manualChunks`: `react-vendor`, `three-vendor`, `observatory-3d`, `workbench-deep`.
   - `DeepWorkbench` và `ProjectDocsDrawer` đều được tải trễ bằng `React.lazy` + `Suspense`, giúp gói tải đầu nhẹ và sân khấu 3D khởi chạy ngay lập tức.
2. **Kỷ Luật CSS & Compositor (`src/index.css`):**
   - **0 `backdrop-filter`** trên toàn bộ CSS để loại bỏ chi phí làm mờ đa lớp làm tụt FPS trên laptop và SwiftShader.
   - Dùng `overflow-x: clip` trên `html` và `body` (không dùng bẫy `overflow-x: hidden` khóa cuộn), `content-visibility: auto` cho các phần dưới nếp gấp, `minmax(0, 1fr)` và `min-width: 0` đảm bảo `0px` tràn ngang cả ở Desktop `1440x900` lẫn Mobile `390x844`.
   - Tôn trọng `@media (prefers-reduced-motion: reduce)` và cung cấp bảng kiểu `@media print` tối ưu in A4.
3. **Bảo Mật OWASP CSP & Zero-XSS Rendering (`index.html` & `parityAndSecurityGuards.test.ts`):**
   - Chính sách Content-Security-Policy chặt chẽ:
     `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self' data:; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; worker-src 'self' blob:`
   - Cấm tuyệt đối thực thi mã động, cấm chèn chuỗi HTML thô vào DOM trên toàn bộ mã nguồn; trình đọc Markdown trong `ProjectDocsDrawer.tsx` phân tích cú pháp và kết xuất 100% bằng phần tử React JSX thuần túy.
