/**
 * High-resolution procedural biological PBR materials for Realistic (@crzytooth-inspired) 3D mode:
 * - Procedural studio softbox PMREM environment map (creates crisp wet curved saliva reflections)
 * - 512px seamless heightfield -> Sobel tangent-space normal maps, albedo maps, roughness maps
 *   for wet lingual mucosa (papillae + capillaries), striated muscle fascicles (+ fascia + tendon ends),
 *   cortical/cancellous bone, and lobulated palatal/glandular mucosa
 * - View-dependent hemoglobin Subsurface Scattering (SSS) injected into MeshPhysicalMaterial
 */
import * as THREE from "three";

// ------------------------------------------------------------------ deterministic seamless noise

function hash2(ix: number, iy: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

/** Seamless tileable 2D value noise over period (px, py). */
export function tileNoise(x: number, y: number, px: number, py: number, seed: number): number {
  const gx = ((x % px) + px) % px;
  const gy = ((y % py) + py) % py;
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const x1 = (x0 + 1) % px;
  const y1 = (y0 + 1) % py;
  const fx = gx - x0;
  const fy = gy - y0;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2(x0, y0, seed);
  const b = hash2(x1, y0, seed);
  const c = hash2(x0, y1, seed);
  const d = hash2(x1, y1, seed);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

/** Seamless tileable fBm over normalized [0..1) u, v. */
export function tileFbm(u: number, v: number, baseFreqX: number, baseFreqY: number, octaves: number, seed: number): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let fx = baseFreqX;
  let fy = baseFreqY;
  for (let o = 0; o < octaves; o++) {
    sum += tileNoise(u * fx, v * fy, fx, fy, seed + o * 97) * amp;
    norm += amp;
    amp *= 0.5;
    fx *= 2;
    fy *= 2;
  }
  return sum / norm;
}

/** Convert a 2D heightfield [0..1] into a crisp tangent-space RGB Normal Map via wrapped Sobel filter. */
function heightToNormalTexture(height: Float32Array, size: number, strength: number): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  const at = (x: number, y: number) => height[((y + size) % size) * size + ((x + size) % size)];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const tl = at(x - 1, y - 1), t = at(x, y - 1), tr = at(x + 1, y - 1);
      const l = at(x - 1, y), r = at(x + 1, y);
      const bl = at(x - 1, y + 1), b = at(x, y + 1), br = at(x + 1, y + 1);
      const dx = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
      const dy = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
      let nx = -dx;
      let ny = -dy;
      let nz = 1.0;
      const len = Math.hypot(nx, ny, nz);
      nx /= len;
      ny /= len;
      nz /= len;
      const idx = (y * size + x) * 4;
      data[idx] = Math.round((nx * 0.5 + 0.5) * 255);
      data[idx + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      data[idx + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

// ------------------------------------------------------------------ Studio Softbox PMREM Environment Map

/**
 * Procedural dark-studio biological lighting environment map:
 * large overhead warm softboxes + crisp vertical cool rim strip + warm crimson under-bounce.
 * Essential for MeshPhysicalMaterial clearcoat to catch realistic wet curved saliva specular ribbons.
 */
export function createBioEnvMap(renderer: THREE.WebGLRenderer): THREE.Texture {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x030204);

  const panel = (w: number, h: number, color: number, intensity: number, pos: [number, number, number], look: [number, number, number] = [0, 0, 0]) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const mat = new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(intensity), side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(...pos);
    mesh.lookAt(...look);
    envScene.add(mesh);
  };

  // Large curved-feel warm studio key softbox (top front-right -> crisp wet highlight strip on tongue dorsum)
  panel(18, 12, 0xfff5ec, 3.6, [10, 14, 14]);
  panel(10, 6, 0xffffff, 5.2, [8, 15, 11]);
  // Secondary soft fill softbox (front-left)
  panel(12, 9, 0xffdde2, 1.4, [-14, 7, 13]);
  // Tall crisp cool rim strip (rear-left -> carves wet silhouettes against pitch black)
  panel(7, 22, 0xc2ddff, 2.8, [-14, 8, -12]);
  // Right rear subtle rim
  panel(6, 18, 0xffcad4, 1.8, [14, 6, -12]);
  // Warm crimson hemoglobin under-bounce (below -> translucent deep red warmth in undersides)
  panel(24, 24, 0xb82838, 1.15, [0, -14, 2]);

  const rt = pmrem.fromScene(envScene, 0.035);
  envScene.traverse((o) => {
    if (o instanceof THREE.Mesh) {
      o.geometry.dispose();
      (o.material as THREE.Material).dispose();
    }
  });
  pmrem.dispose();
  return rt.texture;
}

// ------------------------------------------------------------------ Subsurface Scattering Shader Hook

/**
 * Inject view-dependent hemoglobin subsurface scattering into Three.js MeshPhysicalMaterial.
 * Uses only guaranteed Three.js 0.186 lights_fragment_end variables (geometryNormal, geometryViewDir,
 * reflectedLight.indirectDiffuse, diffuseColor).
 */
export function applyBioSSS(mat: THREE.MeshPhysicalMaterial, colorHex: number, strength: number): void {
  const sssColor = new THREE.Color(colorHex);
  mat.customProgramCacheKey = () => `bio-sss-${colorHex.toString(16)}-${strength.toFixed(2)}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uSssColor = { value: sssColor };
    shader.uniforms.uSssStrength = { value: strength };
    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
uniform vec3 uSssColor;
uniform float uSssStrength;`,
      )
      .replace(
        "#include <lights_fragment_end>",
        `#include <lights_fragment_end>
{
  float bioNdotV = clamp(dot(geometryNormal, geometryViewDir), 0.0, 1.0);
  float bioRim = pow(1.0 - bioNdotV, 2.2);
  float bioWrap = smoothstep(-0.45, 0.9, geometryNormal.y * 0.45 + geometryNormal.z * 0.55);
  vec3 bioSss = uSssColor * uSssStrength * (0.24 + 0.76 * bioRim) * (0.4 + 0.6 * bioWrap);
  reflectedLight.indirectDiffuse += bioSss * diffuseColor.rgb;
}`,
      );
  };
}

/**
 * Fresnel anatomical glass shader for the translucent throat, mouth, palate & lips shell:
 * nearly invisible straight-on (so internal wet CT tongue & muscles remain razor sharp),
 * while curved grazing silhouette walls catch luminous rosy-pearl rim transparency.
 */
export function applyFresnelGlass(
  mat: THREE.MeshPhysicalMaterial,
  rimColorHex: number,
  baseAlpha = 0.07,
  rimAlpha = 0.56,
  power = 2.1,
): void {
  const rimCol = new THREE.Color(rimColorHex);
  mat.transparent = true;
  mat.depthWrite = false;
  mat.customProgramCacheKey = () => `bio-glass-${rimColorHex.toString(16)}-${baseAlpha}-${rimAlpha}-${power}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uRimColor = { value: rimCol };
    shader.uniforms.uBaseAlpha = { value: baseAlpha };
    shader.uniforms.uRimAlpha = { value: rimAlpha };
    shader.uniforms.uRimPower = { value: power };
    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
uniform vec3 uRimColor;
uniform float uBaseAlpha;
uniform float uRimAlpha;
uniform float uRimPower;`,
      )
      .replace(
        "#include <opaque_fragment>",
        `{
  float fNdotV = abs(dot(normalize(geometryNormal), normalize(geometryViewDir)));
  float fresnel = pow(clamp(1.0 - fNdotV, 0.0, 1.0), uRimPower);
  outgoingLight += uRimColor * fresnel * 0.72;
  diffuseColor.a = clamp(uBaseAlpha + fresnel * uRimAlpha, 0.0, 0.88);
}
#include <opaque_fragment>`,
      );
  };
}

// ------------------------------------------------------------------ High-Res Procedural Biological Maps

export interface BioMapSet {
  map: THREE.Texture;
  normalMap: THREE.Texture;
  roughnessMap: THREE.Texture;
}

/** 512×512 wet lingual mucosa: filiform & fungiform papillae, fissured micro-creases, capillaries, wet saliva sheen. */
export function makeTongueMaps(): BioMapSet {
  const S = 512;
  const h = new Float32Array(S * S);
  const albedo = new Uint8Array(S * S * 4);
  const rough = new Uint8Array(S * S * 4);

  for (let y = 0; y < S; y++) {
    const v = y / S; // v ≈ 0.25 is dorsal midline, v ≈ 0.75 is ventral underside
    // Distance from dorsal midline (v = 0.25)
    let dv = Math.abs(v - 0.25);
    if (dv > 0.5) dv = 1 - dv;
    const isDorsal = Math.max(0, 1 - dv / 0.28);

    for (let x = 0; x < S; x++) {
      const u = x / S; // u=0 root -> u=1 tip
      const macro = tileFbm(u, v, 6, 6, 4, 101);
      const mid = tileFbm(u, v, 18, 18, 3, 211);
      // Dense velvety filiform papillae
      const pap = tileFbm(u, v, 64, 64, 2, 307);
      // Fine transverse/oblique dorsal micro-fissures radiating gently from sulcus
      const fissureWave = Math.sin((u * 14 + Math.abs(v - 0.25) * 6 + macro * 2.2) * Math.PI * 2);
      const fissure = Math.pow(Math.max(0, -fissureWave), 5) * isDorsal * (0.35 + 0.65 * Math.sin(u * Math.PI));
      // Scattered raised fungiform papillae near tip and margins
      const fungRaw = tileNoise(u * 42, v * 42, 42, 42, 503);
      const fung = fungRaw > 0.86 ? ((fungRaw - 0.86) / 0.14) * (0.4 + 0.6 * u) * isDorsal : 0;
      // Subtle branching sub-mucosal capillary venules (ridge noise)
      const capN = Math.abs(tileFbm(u, v, 12, 12, 3, 709) - 0.5);
      const cap = Math.max(0, 1 - capN / 0.035) * 0.45;

      const idx = y * S + x;
      const heightVal = 0.5 + (macro - 0.5) * 0.34 + (mid - 0.5) * 0.22 + (pap - 0.5) * (0.18 + 0.22 * isDorsal) + fung * 0.28 - fissure * 0.32;
      h[idx] = Math.max(0, Math.min(1, heightVal));

      // Color ramp: deep vascular rose-crimson at root & ventral -> lush pale salmon-pink on dorsum & tip
      const rootMix = Math.min(1, u * 1.25);
      let r = 166 + rootMix * 64 + isDorsal * 20;
      let g = 74 + rootMix * 58 + isDorsal * 24;
      let b = 78 + rootMix * 54 + isDorsal * 22;

      // Subtle whitish-pink keratinized filiform coating in central dorsum (very authentic in @crzytooth!)
      const coat = isDorsal * Math.sin(u * Math.PI) * Math.max(0, pap - 0.38) * 0.55;
      r += coat * 38;
      g += coat * 46;
      b += coat * 48;

      // Deeper crimson inside dorsal median sulcus & micro-fissures & capillaries
      const sulcusShade = Math.exp(-Math.pow(dv / 0.042, 2)) * Math.sin(u * Math.PI) * 0.34;
      const dark = Math.min(0.65, sulcusShade + fissure * 0.38 + cap * 0.22);
      r = r * (1 - dark * 0.42);
      g = g * (1 - dark * 0.72);
      b = b * (1 - dark * 0.68);

      // Slightly pinker rosy fungiform dots
      r += fung * 22;
      g -= fung * 14;
      b -= fung * 8;

      // Organic mottled tonal variation
      const mod = 0.89 + macro * 0.22;
      const p4 = idx * 4;
      albedo[p4] = Math.max(0, Math.min(255, Math.round(r * mod)));
      albedo[p4 + 1] = Math.max(0, Math.min(255, Math.round(g * mod)));
      albedo[p4 + 2] = Math.max(0, Math.min(255, Math.round(b * mod)));
      albedo[p4 + 3] = 255;

      // Wet saliva gloss variation: glossy wet films (roughness 0.14) alternating with velvety papillae (0.40)
      const wetPatch = tileFbm(u, v, 8, 8, 3, 919);
      const rg = 0.16 + (1 - wetPatch) * 0.22 + (1 - pap) * 0.07;
      const rByte = Math.max(24, Math.min(180, Math.round(rg * 255)));
      rough[p4] = rough[p4 + 1] = rough[p4 + 2] = rByte;
      rough[p4 + 3] = 255;
    }
  }

  const map = new THREE.DataTexture(albedo, S, S, THREE.RGBAFormat);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.generateMipmaps = true;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.needsUpdate = true;

  const roughnessMap = new THREE.DataTexture(rough, S, S, THREE.RGBAFormat);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.generateMipmaps = true;
  roughnessMap.minFilter = THREE.LinearMipmapLinearFilter;
  roughnessMap.needsUpdate = true;

  const normalMap = heightToNormalTexture(h, S, 3.6);
  return { map, normalMap, roughnessMap };
}

/** 512×512 deeply striated skeletal muscle fibers with glossy silvery fascia membranes & tendinous ends. */
export function makeMuscleMaps(): BioMapSet {
  const S = 512;
  const h = new Float32Array(S * S);
  const albedo = new Uint8Array(S * S * 4);
  const rough = new Uint8Array(S * S * 4);

  for (let y = 0; y < S; y++) {
    const v = y / S; // wraps around circumference
    for (let x = 0; x < S; x++) {
      const u = x / S; // runs along muscle length 0..1
      // Subtle waviness so fibers aren't robotically straight
      const warp = (tileFbm(u, v, 4, 8, 2, 1301) - 0.5) * 0.045;
      const vw = v + warp;

      // Primary muscle fascicle bundles + fine parallel fibers
      const fascicle1 = 0.5 + 0.5 * Math.sin(vw * 10 * Math.PI * 2);
      const fascicle2 = 0.5 + 0.5 * Math.sin(vw * 28 * Math.PI * 2 + 1.1);
      const fineFiber = tileFbm(u, vw, 4, 64, 3, 1423);
      // Subtle cross-striation sarcomere banding
      const cross = 0.5 + 0.5 * Math.sin(u * 48 * Math.PI * 2 + fineFiber * 2.0);
      // Pale epimysium fascia streaks tucked in the grooves between fascicles
      const groove = Math.pow(1 - fascicle1, 3.2);
      const fasciaMembrane = Math.max(0, tileFbm(u, vw, 6, 22, 3, 1559) - 0.62) / 0.38;
      // Tendinous aponeurosis blend at both ends (u < 0.14 or u > 0.86)
      const endDist = Math.min(u, 1 - u);
      const tendon = Math.max(0, 1 - endDist / 0.15);
      const tendonBlend = tendon * tendon * (3 - 2 * tendon);

      const idx = y * S + x;
      const hVal = 0.32 + fascicle1 * 0.36 + fascicle2 * 0.16 + fineFiber * 0.14 + cross * 0.03;
      h[idx] = Math.max(0, Math.min(1, hVal));

      // Rich fleshy striated muscle crimson-salmon palette (matching @crzytooth's muscle bellies)
      let r = 168 + fascicle1 * 38 + fineFiber * 24 - groove * 48;
      let g = 62 + fascicle1 * 28 + fineFiber * 20 - groove * 34;
      let b = 64 + fascicle1 * 28 + fineFiber * 20 - groove * 30;

      // Silvery-pink connective fascia threads inside grooves & across surface
      const fAmt = Math.min(0.65, groove * 0.42 + fasciaMembrane * 0.55);
      r = r * (1 - fAmt) + 236 * fAmt;
      g = g * (1 - fAmt) + 196 * fAmt;
      b = b * (1 - fAmt) + 192 * fAmt;

      // Pale ivory-tendon insertion blend at bone attachments
      r = r * (1 - tendonBlend * 0.78) + 228 * (tendonBlend * 0.78);
      g = g * (1 - tendonBlend * 0.78) + 206 * (tendonBlend * 0.78);
      b = b * (1 - tendonBlend * 0.78) + 188 * (tendonBlend * 0.78);

      const p4 = idx * 4;
      albedo[p4] = Math.max(0, Math.min(255, Math.round(r)));
      albedo[p4 + 1] = Math.max(0, Math.min(255, Math.round(g)));
      albedo[p4 + 2] = Math.max(0, Math.min(255, Math.round(b)));
      albedo[p4 + 3] = 255;

      // Wet muscle sheen (roughness 0.20–0.44; grooves slightly wetter/darker)
      const rg = 0.22 + (1 - fascicle1) * 0.18 + tendonBlend * 0.14;
      const rByte = Math.max(30, Math.min(190, Math.round(rg * 255)));
      rough[p4] = rough[p4 + 1] = rough[p4 + 2] = rByte;
      rough[p4 + 3] = 255;
    }
  }

  const map = new THREE.DataTexture(albedo, S, S, THREE.RGBAFormat);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.generateMipmaps = true;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.needsUpdate = true;

  const roughnessMap = new THREE.DataTexture(rough, S, S, THREE.RGBAFormat);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.generateMipmaps = true;
  roughnessMap.minFilter = THREE.LinearMipmapLinearFilter;
  roughnessMap.needsUpdate = true;

  const normalMap = heightToNormalTexture(h, S, 4.8);
  return { map, normalMap, roughnessMap };
}

/** 512×512 anatomical cortical bone: organic ivory-beige, periosteal grain, vascular grooves, warm crevices. */
export function makeBoneMaps(): BioMapSet {
  const S = 512;
  const h = new Float32Array(S * S);
  const albedo = new Uint8Array(S * S * 4);
  const rough = new Uint8Array(S * S * 4);

  for (let y = 0; y < S; y++) {
    const v = y / S;
    for (let x = 0; x < S; x++) {
      const u = x / S;
      const macro = tileFbm(u, v, 5, 5, 4, 2111);
      const grain = tileFbm(u, v, 24, 8, 3, 2221);
      const pores = tileFbm(u, v, 48, 48, 2, 2333);
      const idx = y * S + x;
      h[idx] = Math.max(0, Math.min(1, 0.5 + (macro - 0.5) * 0.38 + (grain - 0.5) * 0.24 + (pores - 0.5) * 0.14));

      // Warm organic anatomical bone ivory (slight rosy-ochre marrow warmth in deeper patches)
      const stain = Math.max(0, 0.55 - macro) * 0.65;
      let r = 224 + (grain - 0.5) * 24 - stain * 48;
      let g = 207 + (grain - 0.5) * 24 - stain * 64;
      let b = 180 + (grain - 0.5) * 26 - stain * 76;

      const p4 = idx * 4;
      albedo[p4] = Math.max(0, Math.min(255, Math.round(r)));
      albedo[p4 + 1] = Math.max(0, Math.min(255, Math.round(g)));
      albedo[p4 + 2] = Math.max(0, Math.min(255, Math.round(b)));
      albedo[p4 + 3] = 255;

      const rg = 0.34 + (1 - macro) * 0.24 + (1 - pores) * 0.1;
      const rByte = Math.max(55, Math.min(220, Math.round(rg * 255)));
      rough[p4] = rough[p4 + 1] = rough[p4 + 2] = rByte;
      rough[p4 + 3] = 255;
    }
  }

  const map = new THREE.DataTexture(albedo, S, S, THREE.RGBAFormat);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.generateMipmaps = true;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.needsUpdate = true;

  const roughnessMap = new THREE.DataTexture(rough, S, S, THREE.RGBAFormat);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.generateMipmaps = true;
  roughnessMap.minFilter = THREE.LinearMipmapLinearFilter;
  roughnessMap.needsUpdate = true;

  const normalMap = heightToNormalTexture(h, S, 2.8);
  return { map, normalMap, roughnessMap };
}

/** 512×512 lobulated wet mucosa for soft palate, uvula & submandibular/palatine glands. */
export function makeGlandMaps(): BioMapSet {
  const S = 512;
  const h = new Float32Array(S * S);
  const albedo = new Uint8Array(S * S * 4);
  const rough = new Uint8Array(S * S * 4);

  for (let y = 0; y < S; y++) {
    const v = y / S;
    for (let x = 0; x < S; x++) {
      const u = x / S;
      const lob = tileFbm(u, v, 10, 10, 4, 3109);
      const micro = tileFbm(u, v, 32, 32, 2, 3203);
      // Rounded lobule crests with dark vascular septa
      const septum = Math.pow(Math.max(0, 0.52 - lob) / 0.52, 1.8);
      const idx = y * S + x;
      h[idx] = Math.max(0, Math.min(1, 0.4 + lob * 0.45 + micro * 0.15 - septum * 0.25));

      const r = 216 + (lob - 0.5) * 34 - septum * 62;
      const g = 132 + (lob - 0.5) * 32 - septum * 64;
      const b = 128 + (lob - 0.5) * 28 - septum * 58;
      const p4 = idx * 4;
      albedo[p4] = Math.max(0, Math.min(255, Math.round(r)));
      albedo[p4 + 1] = Math.max(0, Math.min(255, Math.round(g)));
      albedo[p4 + 2] = Math.max(0, Math.min(255, Math.round(b)));
      albedo[p4 + 3] = 255;

      const rg = 0.15 + septum * 0.24 + (1 - micro) * 0.08;
      const rByte = Math.max(24, Math.min(165, Math.round(rg * 255)));
      rough[p4] = rough[p4 + 1] = rough[p4 + 2] = rByte;
      rough[p4 + 3] = 255;
    }
  }

  const map = new THREE.DataTexture(albedo, S, S, THREE.RGBAFormat);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.generateMipmaps = true;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.needsUpdate = true;

  const roughnessMap = new THREE.DataTexture(rough, S, S, THREE.RGBAFormat);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.generateMipmaps = true;
  roughnessMap.minFilter = THREE.LinearMipmapLinearFilter;
  roughnessMap.needsUpdate = true;

  const normalMap = heightToNormalTexture(h, S, 3.2);
  return { map, normalMap, roughnessMap };
}
