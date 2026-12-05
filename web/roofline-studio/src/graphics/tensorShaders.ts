import * as THREE from 'three';

/**
 * Tensor Roofline Studio custom GLSL library (5 bespoke shaders, all tagged via
 * material.userData.tvtCustomShader for live __TVT_STAGE_METRICS__ verification):
 *  1. RooflineCanopyVolumetricFieldGLSL - log-log roofline ridge canopy (copper-gold / emerald)
 *  2. HbmPagedBlockGLSL                 - 128-block PagedAttention KV-cache crystal matrix
 *  3. SramTileFlowGLSL                  - FlashAttention-3 SRAM tile streams vs naive HBM traffic
 *  4. SystolicMmaGLSL                   - Tensor-Core systolic MMA diagonal wavefront
 *  5. SectionCutawayGLSL                - SM die section cutaway shell with glowing rim
 * Zero fbm3 loops, zero texture fetches in hot paths (Rule 10 SwiftShader budget).
 */

const COMMON_LIGHT = /* glsl */ `
  vec3 tvtShade(vec3 base, vec3 n, vec3 viewDir, float flood) {
    vec3 keyDir = normalize(vec3(0.55, 0.78, 0.42));
    vec3 fillDir = normalize(vec3(-0.6, 0.35, -0.3));
    float key = max(dot(n, keyDir), 0.0);
    float fill = max(dot(n, fillDir), 0.0);
    float amb = mix(0.34, 0.56, flood);
    vec3 col = base * (amb + key * mix(0.78, 0.46, flood) + fill * 0.20);
    vec3 h = normalize(keyDir + viewDir);
    col += vec3(1.0, 0.86, 0.66) * pow(max(dot(n, h), 0.0), 42.0) * mix(0.42, 0.12, flood);
    return col;
  }
`;

// 1. Roofline Canopy (VolumetricField family)
export function createRooflineCanopyMaterial(): THREE.ShaderMaterial {
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uFlood: { value: 0 },
      uDecades: { value: 3.4 },
      uDecodeX: { value: -2 },
      uPrefillX: { value: 3 },
      uRidgeX: { value: 1 },
      uFragmentation: { value: 0 },
      uCopper: { value: new THREE.Color('#f0a24a') },
      uEmerald: { value: new THREE.Color('#19e3a1') },
    },
    transparent: true,
    depthWrite: true,
    side: THREE.DoubleSide,
    vertexShader: /* glsl */ `
      attribute float aRegime;
      attribute float aHeight01;
      varying float vRegime;
      varying float vHeight01;
      varying vec3 vWorldPos;
      varying vec3 vNormal;
      varying vec2 vUv;
      void main() {
        vRegime = aRegime;
        vHeight01 = aHeight01;
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uFlood;
      uniform float uDecades;
      uniform float uDecodeX;
      uniform float uPrefillX;
      uniform float uRidgeX;
      uniform float uFragmentation;
      uniform vec3 uCopper;
      uniform vec3 uEmerald;
      varying float vRegime;
      varying float vHeight01;
      varying vec3 vWorldPos;
      varying vec3 vNormal;
      varying vec2 vUv;
      ${COMMON_LIGHT}
      float gridLine(float coord, float width) {
        float f = abs(fract(coord) - 0.5);
        return 1.0 - smoothstep(0.5 - width, 0.5, f);
      }
      void main() {
        vec3 viewDir = normalize(cameraPosition - vWorldPos);
        vec3 n = normalize(vNormal);
        if (!gl_FrontFacing) n = -n;
        vec3 base = mix(uEmerald * 0.72, uCopper, smoothstep(0.15, 0.85, vRegime));
        base = mix(base, vec3(0.92, 0.18, 0.22), uFragmentation * (1.0 - vRegime) * 0.55);
        vec3 col = tvtShade(base * 0.62, n, viewDir, uFlood);
        float iso = gridLine(vHeight01 * uDecades * 2.0, 0.035);
        float mer = gridLine(vUv.x * 5.0, 0.03);
        float bat = gridLine(vUv.y * 8.0, 0.025);
        col += mix(uEmerald, uCopper, vRegime) * (iso * 0.55 + mer * 0.35 + bat * 0.18);
        float ridge = exp(-pow((vWorldPos.x - uRidgeX) * 1.6, 2.0));
        col += vec3(1.0, 0.82, 0.48) * ridge * 0.55;
        float dec = exp(-pow((vWorldPos.x - uDecodeX) * 2.2, 2.0));
        float pre = exp(-pow((vWorldPos.x - uPrefillX) * 2.2, 2.0));
        col += uEmerald * dec * 0.4 + uCopper * pre * 0.4;
        float scan = exp(-pow(fract(vUv.x - uTime * 0.07) * 18.0 - 9.0, 2.0) * 0.5);
        col += mix(uEmerald, uCopper, vRegime) * scan * 0.22;
        float fres = pow(1.0 - max(dot(n, viewDir), 0.0), 2.4);
        col += mix(uEmerald, uCopper, vRegime) * fres * mix(0.75, 0.35, uFlood);
        col *= mix(1.0, 0.86, uFlood);
        float alpha = clamp(0.84 + fres * 0.16 + iso * 0.1, 0.0, 1.0);
        gl_FragColor = vec4(col, alpha);
        #include <colorspace_fragment>
      }
    `,
  });
  mat.userData.tvtCustomShader = 'RooflineCanopyVolumetricFieldGLSL';
  return mat;
}

// 2. HBM Paged KV Block Matrix
export function createHbmPagedBlockMaterial(halfSize: THREE.Vector3): THREE.ShaderMaterial {
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uFlood: { value: 0 },
      uHalf: { value: halfSize.clone() },
      uSelected: { value: -1 },
    },
    vertexShader: /* glsl */ `
      attribute float aState;
      attribute float aSeed;
      attribute float aIndex;
      uniform float uSelected;
      varying float vState;
      varying float vSeed;
      varying float vSel;
      varying vec3 vLocal;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      void main() {
        vState = aState;
        vSeed = aSeed;
        vSel = abs(aIndex - uSelected) < 0.5 ? 1.0 : 0.0;
        vLocal = position;
        vec4 wp = modelMatrix * instanceMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormal = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uFlood;
      uniform vec3 uHalf;
      varying float vState;
      varying float vSeed;
      varying float vSel;
      varying vec3 vLocal;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      ${COMMON_LIGHT}
      void main() {
        vec3 viewDir = normalize(cameraPosition - vWorldPos);
        vec3 n = normalize(vNormal);
        vec3 freeCol = mix(vec3(0.07, 0.08, 0.10), vec3(0.42, 0.45, 0.5), uFlood);
        vec3 sharedCol = vec3(0.16, 0.42, 0.98);
        vec3 activeCol = vec3(0.06, 0.88, 0.58);
        vec3 wasteA = vec3(0.95, 0.16, 0.24);
        vec3 wasteB = vec3(0.98, 0.62, 0.12);
        float pulse = 0.5 + 0.5 * sin(uTime * 3.2 + vSeed * 6.2831);
        vec3 base = freeCol;
        float glow = 0.0;
        if (vState > 2.5) { base = mix(wasteA, wasteB, pulse * 0.6); glow = 0.55 + pulse * 0.35; }
        else if (vState > 1.5) { base = activeCol; glow = 0.42; }
        else if (vState > 0.5) { base = sharedCol; glow = 0.38; }
        vec3 col = tvtShade(base * 0.55, n, viewDir, uFlood);
        vec3 q = abs(vLocal) / uHalf;
        float edgeXZ = smoothstep(0.88, 1.0, max(q.x, q.z));
        float edgeTop = smoothstep(0.82, 1.0, q.y);
        float edge = max(edgeXZ * edgeTop, smoothstep(0.93, 1.0, min(q.x, q.z)));
        float slot = step(0.9, abs(fract(vLocal.x / uHalf.x * 2.0) - 0.5) * 2.0) * step(0.95, q.y);
        col += base * glow;
        col += mix(base, vec3(1.0), 0.35) * edge * (0.35 + glow * 0.6);
        col += base * slot * 0.25;
        float fres = pow(1.0 - max(dot(n, viewDir), 0.0), 3.0);
        col += base * fres * 0.4;
        col = mix(col, vec3(1.0, 0.86, 0.5), vSel * 0.38);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `,
  });
  mat.userData.tvtCustomShader = 'HbmPagedBlockGLSL';
  return mat;
}

// 3. SRAM Tile Flow (FlashAttention-3 vs naive HBM round-trips)
export function createSramTileFlowMaterial(colorHex: string, tiles = 10): THREE.ShaderMaterial {
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(colorHex) },
      uTiles: { value: tiles },
      uSpeed: { value: 0.35 },
      uIntensity: { value: 1.0 },
    },
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColor;
      uniform float uTiles;
      uniform float uSpeed;
      uniform float uIntensity;
      varying vec2 vUv;
      void main() {
        float s = fract(vUv.x * uTiles - uTime * uSpeed * uTiles * 0.12);
        float tile = smoothstep(0.0, 0.08, s) * (1.0 - smoothstep(0.42, 0.5, s));
        float ring = abs(fract(vUv.y) - 0.5) * 2.0;
        float core = pow(clamp(1.0 - ring, 0.0, 1.0), 0.8);
        float a = (0.2 + tile * 0.8) * (0.35 + core * 0.65) * uIntensity;
        gl_FragColor = vec4(uColor * (0.6 + tile * 1.1), a);
        #include <colorspace_fragment>
      }
    `,
  });
  mat.userData.tvtCustomShader = 'SramTileFlowGLSL';
  return mat;
}

// 4. Systolic MMA Wavefront (Tensor-Core PE array)
export function createSystolicMmaMaterial(gridSize: number): THREE.ShaderMaterial {
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uGrid: { value: gridSize },
      uFlood: { value: 0 },
      uRate: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      attribute vec2 aGrid;
      varying vec2 vGrid;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      varying float vTop;
      void main() {
        vGrid = aGrid;
        vTop = position.y;
        vec4 wp = modelMatrix * instanceMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormal = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uGrid;
      uniform float uFlood;
      uniform float uRate;
      varying vec2 vGrid;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      varying float vTop;
      ${COMMON_LIGHT}
      void main() {
        vec3 viewDir = normalize(cameraPosition - vWorldPos);
        vec3 n = normalize(vNormal);
        float diag = (vGrid.x + vGrid.y) / (2.0 * uGrid);
        float phase = fract(uTime * 0.32 * uRate);
        float front = exp(-pow((diag - phase) * 9.0, 2.0));
        float trail = smoothstep(phase - 0.35, phase, diag) * step(diag, phase);
        vec3 baseCol = vec3(0.16, 0.13, 0.11);
        vec3 macCol = vec3(1.0, 0.62, 0.24);
        vec3 accCol = vec3(0.1, 0.92, 0.62);
        vec3 col = tvtShade(baseCol, n, viewDir, uFlood);
        col += macCol * front * 1.25 + accCol * trail * 0.35;
        col += macCol * step(0.0, vTop) * front * 0.4;
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `,
  });
  mat.userData.tvtCustomShader = 'SystolicMmaGLSL';
  return mat;
}

// 5. Section Cutaway Shell (SM die housing)
export function createSectionCutawayMaterial(baseHex: string, rimHex: string): THREE.ShaderMaterial {
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uCut: { value: 0 },
      uPlaneY: { value: 10 },
      uFlood: { value: 0 },
      uBase: { value: new THREE.Color(baseHex) },
      uRim: { value: new THREE.Color(rimHex) },
      uTime: { value: 0 },
    },
    side: THREE.DoubleSide,
    vertexShader: /* glsl */ `
      varying vec3 vWorldPos;
      varying vec3 vNormal;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uCut;
      uniform float uPlaneY;
      uniform float uFlood;
      uniform vec3 uBase;
      uniform vec3 uRim;
      uniform float uTime;
      varying vec3 vWorldPos;
      varying vec3 vNormal;
      ${COMMON_LIGHT}
      void main() {
        float d = vWorldPos.y - uPlaneY;
        if (uCut > 0.5 && d > 0.0) discard;
        vec3 viewDir = normalize(cameraPosition - vWorldPos);
        vec3 n = normalize(vNormal);
        if (!gl_FrontFacing) n = -n;
        vec3 col = tvtShade(uBase, n, viewDir, uFlood);
        float brushed = 0.5 + 0.5 * sin(vWorldPos.x * 90.0 + vWorldPos.z * 7.0);
        col *= 0.92 + brushed * 0.08;
        float rim = uCut > 0.5 ? exp(-abs(d) * 14.0) : 0.0;
        col += uRim * rim * (1.2 + 0.3 * sin(uTime * 4.0));
        if (!gl_FrontFacing) col = mix(col, uRim * 0.35, 0.55 * uCut);
        float fres = pow(1.0 - max(dot(n, viewDir), 0.0), 3.0);
        col += uRim * fres * 0.18;
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `,
  });
  mat.userData.tvtCustomShader = 'SectionCutawayGLSL';
  return mat;
}

// 6. Engraved Log-Log Roofline Facade Curtain (eliminates dark silhouette under canopy)
export function createRooflineFacadeMaterial(): THREE.ShaderMaterial {
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uFlood: { value: 0 },
      uRidgeX: { value: 1.0 },
      uDecodeX: { value: -2.0 },
      uPrefillX: { value: 3.0 },
      uCopper: { value: new THREE.Color('#f0a24a') },
      uEmerald: { value: new THREE.Color('#19e3a1') },
    },
    side: THREE.DoubleSide,
    vertexShader: /* glsl */ `
      varying vec3 vWorldPos;
      varying vec3 vNormal;
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uFlood;
      uniform float uRidgeX;
      uniform float uDecodeX;
      uniform float uPrefillX;
      uniform vec3 uCopper;
      uniform vec3 uEmerald;
      varying vec3 vWorldPos;
      varying vec3 vNormal;
      varying vec2 vUv;
      ${COMMON_LIGHT}
      float lineMask(float coord, float w) {
        float f = abs(fract(coord) - 0.5);
        return 1.0 - smoothstep(0.5 - w, 0.5, f);
      }
      void main() {
        vec3 viewDir = normalize(cameraPosition - vWorldPos);
        vec3 n = normalize(vNormal);
        if (!gl_FrontFacing) n = -n;

        float regime = smoothstep(uRidgeX - 1.2, uRidgeX + 1.2, vWorldPos.x);
        vec3 darkSlate = mix(vec3(0.11, 0.16, 0.22), vec3(0.18, 0.15, 0.13), regime);
        vec3 lightSlate = mix(vec3(0.56, 0.63, 0.71), vec3(0.68, 0.62, 0.55), regime);
        vec3 base = mix(darkSlate, lightSlate, uFlood);

        vec3 col = tvtShade(base, n, viewDir, uFlood);

        // Log10(AI) vertical decade rulings + Log10(TFLOPS) horizontal strata rulings
        float xNorm = (vWorldPos.x + 6.0) / 12.0;
        float decV = lineMask(xNorm * 5.0, 0.022);
        float subV = lineMask(xNorm * 20.0, 0.018);
        float horz = lineMask((vWorldPos.y - 0.5) * 0.85, 0.028);

        vec3 tint = mix(uEmerald, uCopper, regime);
        float gridGain = mix(1.0, 0.48, uFlood);
        col += tint * (decV * 0.34 + subV * 0.10 + horz * 0.24) * gridGain;

        // Glowing vertical drop lines for Ridge Point, Decode AI, and Prefill AI
        float ridgeDrop = exp(-pow((vWorldPos.x - uRidgeX) * 3.4, 2.0));
        float decDrop = exp(-pow((vWorldPos.x - uDecodeX) * 4.2, 2.0));
        float preDrop = exp(-pow((vWorldPos.x - uPrefillX) * 4.2, 2.0));
        col += vec3(1.0, 0.80, 0.42) * ridgeDrop * 0.42 * gridGain;
        col += uEmerald * decDrop * 0.32 * gridGain;
        col += uCopper * preDrop * 0.32 * gridGain;

        // Subtle vertical gradient brighter near canopy crest
        col += tint * clamp((vWorldPos.y - 0.5) * 0.045, 0.0, 0.22) * gridGain;

        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `,
  });
  mat.userData.tvtCustomShader = 'RooflineCanopyVolumetricFieldGLSL';
  return mat;
}
