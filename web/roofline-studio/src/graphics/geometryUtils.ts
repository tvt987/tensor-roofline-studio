import * as THREE from 'three';

/**
 * Rule 2: World-Space Box-UV Texel Consistency Normalizer.
 * Projects matching planar texel density across horizontal top slabs AND vertical side
 * aprons of beveled/extruded geometry so timber, travertine, and metal grain NEVER stretch.
 */
export function applyWorldBoxUVs(geometry: THREE.BufferGeometry, texelScale = 0.45): void {
  const pos = geometry.getAttribute('position');
  const norm = geometry.getAttribute('normal');
  if (!pos || !norm) return;

  const uvArray = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const nx = Math.abs(norm.getX(i));
    const ny = Math.abs(norm.getY(i));
    const nz = Math.abs(norm.getZ(i));

    let u = 0;
    let v = 0;
    if (ny >= nx && ny >= nz) {
      u = x * texelScale;
      v = z * texelScale;
    } else if (nx >= ny && nx >= nz) {
      u = z * texelScale;
      v = y * texelScale;
    } else {
      u = x * texelScale;
      v = y * texelScale;
    }
    uvArray[i * 2] = u;
    uvArray[i * 2 + 1] = v;
  }
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvArray, 2));
}

/**
 * Sculpted faceted hexagonal bipyramid / crystalline archival prism for HNSW chunk nodes
 * (replaces primitive ping-pong balls with crisp architectural facets that catch PMREM IBL).
 */
export function createFacetedCrystalGeometry(radius = 0.24, height = 0.52): THREE.BufferGeometry {
  const profile: THREE.Vector2[] = [
    new THREE.Vector2(0.001, -height * 0.5),
    new THREE.Vector2(radius * 0.56, -height * 0.34),
    new THREE.Vector2(radius, -height * 0.08),
    new THREE.Vector2(radius * 0.98, height * 0.10),
    new THREE.Vector2(radius * 0.58, height * 0.36),
    new THREE.Vector2(0.001, height * 0.5),
  ];
  const geo = new THREE.LatheGeometry(profile, 8);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Sculpted continuous lofted LatheGeometry Query Beacon Astrolabe Finial (Rule 1).
 */
export function createQueryBeaconFinialGeometry(): THREE.BufferGeometry {
  const pts: THREE.Vector2[] = [
    new THREE.Vector2(0.001, -0.58),
    new THREE.Vector2(0.16, -0.44),
    new THREE.Vector2(0.32, -0.18),
    new THREE.Vector2(0.42, 0.0),
    new THREE.Vector2(0.30, 0.16),
    new THREE.Vector2(0.18, 0.34),
    new THREE.Vector2(0.07, 0.50),
    new THREE.Vector2(0.001, 0.62),
  ];
  const geo = new THREE.LatheGeometry(pts, 24);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Rule 4: Soft radial contact-shadow disc texture grounding the plinth & pilasters onto the floor.
 */
export function createContactShadowTexture(size = 128): THREE.DataTexture {
  const data = new Uint8Array(new ArrayBuffer(size * size * 4));
  const half = size * 0.5;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = (x - half + 0.5) / half;
      const dy = (y - half + 0.5) / half;
      const r = Math.hypot(dx, dy);
      const alpha = r >= 1 ? 0 : Math.pow(1 - r, 2.2) * 0.38;
      const idx = (y * size + x) * 4;
      data[idx] = 18;
      data[idx + 1] = 24;
      data[idx + 2] = 38;
      data[idx + 3] = Math.round(alpha * 255);
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}
