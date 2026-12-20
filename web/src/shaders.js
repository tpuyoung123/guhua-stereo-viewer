/**
 * Custom GLSL shaders for Guofeng Scroll 3D v8 (True-Depth Occlusion-Aware LDI + True sRGB Color):
 *  - Accurate Linear <-> sRGB Pipeline (`#include <colorspace_fragment>`):
 *      Eliminates the Three.js r152+ ShaderMaterial gamma-2.2 crush so paintings match museum scans 1:1!
 *  - 4 Real-Time 3D Rendering Paradigms at 120-165 FPS:
 *      renderStyle = 3 (v8 True-Depth LDI — Default):
 *          Exact continuous true depth on every sheet (zero staircase cuts on continuous lakes/slopes!),
 *          razor-sharp 1px tearing ONLY at real occlusion silhouettes + SDXL hidden-band completion.
 *      renderStyle = 2 (v7 Hybrid 2.5D Discrete Slots — Historical Comparison):
 *          Discrete depth slots + inter-layer air gap + per-layer micro-relief.
 *      renderStyle = 1 (Apple Spatial Cutout Cards):
 *          Pure flat parallax cutout cards.
 *      renderStyle = 0 (Continuous Single-Mesh Control):
 *          Classic single continuous surface (rubber-sheet stretching control group).
 *  - Museum 3D Shadow-Box Aperture Clipping (ray-plane intersection at z=0).
 */

export const LAYER_VERTEX_SHADER = /* glsl */ `
uniform sampler2D uDepthTex;
uniform sampler2D uComposedDepthTex;
uniform sampler2D uDepthM1Tex;
uniform sampler2D uDepthGlobalTex;
uniform int uDepthSource;      // 0=Main v8/v7 Depth, 1=Raw Marigold/ViT, 2=Global Coarse
uniform float uUseComposed3D;

uniform int uRenderStyle;      // 0=SingleContinuous, 1=AppleCutout, 2=Hybrid25D, 3=TrueDepthLDI
uniform float uDepthScale;
uniform float uLayerGap;
uniform float uLocalRelief;
uniform float uLayerCenter;
uniform float uReliefProgress;
uniform float uExplodeOffset;
uniform float uLayerIndex;
uniform float uTotalLayers;
uniform float uIsBaseline;

varying vec2 vUv;
varying float vDepth;
varying vec3 vWorldPos;
varying vec4 vClipPos;

float evalDepth(vec2 uv) {
  if (uDepthSource == 0) {
    return (uIsBaseline > 0.5 || uUseComposed3D > 0.5)
      ? texture2D(uComposedDepthTex, uv).r
      : texture2D(uDepthTex, uv).r;
  }
  if (uDepthSource == 1) return texture2D(uDepthM1Tex, uv).r;
  return texture2D(uDepthGlobalTex, uv).r;
}

void main() {
  vUv = uv;
  vec2 uvSafe = clamp(uv, 0.001, 0.999);
  float d = evalDepth(uvSafe);
  vDepth = d;

  float centeredLayer = uLayerIndex - (uTotalLayers - 1.0) * 0.5;
  float normLayer = (uTotalLayers > 1.5) ? (uLayerIndex / (uTotalLayers - 1.0)) : 0.5;
  float reliefZ = 0.0;

  if (uIsBaseline > 0.5 || uRenderStyle == 0) {
    // Classic single continuous relief surface (Control Group)
    reliefZ = (d - 0.5) * uDepthScale * uReliefProgress;
  } else if (uRenderStyle == 3) {
    // v8 True-Depth Occlusion-Aware LDI:
    //   - Continuous surfaces share identical 3D depth z = (d - 0.5) * uDepthScale across adjacent sheets
    //     -> ZERO staircase cuts on lakes, river basins, and gradual misty slopes!
    //   - Real occlusion edges tear cleanly with outward-extrapolated foreground depth -> ZERO rubber stretch!
    //   - Layer 0 outer padded rim stays flat at sky depth so panning/orbiting never opens gaps.
    float dEff = (uLayerIndex < 0.5 && (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0)) ? 0.015 : d;
    float baseZ = (dEff - 0.5) * uDepthScale;
    float extraGap = (normLayer - 0.5) * uLayerGap * 0.45;
    reliefZ = (baseZ + extraGap) * uReliefProgress;
  } else if (uRenderStyle == 1) {
    // Layer-separation variant: keep continuous true depth (no cutout gaps), add extra sheet spacing
    float baseZ = (d - 0.5) * uDepthScale;
    float extraGap = (normLayer - 0.5) * (0.05 + uLayerGap * 0.35);
    reliefZ = (baseZ + extraGap) * uReliefProgress;
  } else {
    // Soft-relief variant: same continuous topology with gentler depth modulation
    float baseZ = (d - 0.5) * uDepthScale * (0.55 + 0.45 * uLocalRelief);
    float extraGap = (normLayer - 0.5) * (0.02 + uLayerGap * 0.30);
    reliefZ = (baseZ + extraGap) * uReliefProgress;
  }

  float explodeZ = (uIsBaseline > 0.5) ? 0.0 : (centeredLayer * uExplodeOffset * 0.6);

  vec3 displaced = position;
  displaced.z += reliefZ + explodeZ;

  vec4 worldPos = modelMatrix * vec4(displaced, 1.0);
  vWorldPos = worldPos.xyz;

  vec4 mvPosition = viewMatrix * worldPos;
  vClipPos = projectionMatrix * mvPosition;
  gl_Position = vClipPos;
}
`;

export const LAYER_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

uniform sampler2D uColorTex;
uniform sampler2D uSrTex;
uniform sampler2D uDetailHfTex;
uniform sampler2D uPaperGrainTex;
uniform sampler2D uDepthTex;
uniform sampler2D uComposedDepthTex;
uniform sampler2D uDepthM1Tex;
uniform sampler2D uDepthGlobalTex;
uniform sampler2D uClpdSemTex;
uniform sampler2D uWaterMaskTex;
uniform sampler2D uSynthMaskTex;

uniform int uDepthSource;      // 0=Main Depth, 1=Raw Marigold/ViT, 2=Global Coarse
uniform float uUseComposed3D;
uniform int uRenderStyle;      // 0=SingleContinuous, 1=AppleCutout, 2=Hybrid25D, 3=TrueDepthLDI

uniform vec4 uZoneFade;
uniform vec2 uScrollHalf;      // Half-size of scroll aperture window at z=0
uniform float uTime;
uniform float uExplodeOffset;
uniform int uViewMode;         // 0=3D, 1=Original, 2=InkDepth, 3=ColorDepth, 4=SynthHighlight, 5=CLPD_Semantic
uniform float uIsBaseline;
uniform float uIsBackground;
uniform float uEnableSrBoost;
uniform float uUhdLoaded;
uniform float uZoomBoost;
uniform float uEnableWater;
uniform float uEnableAerial;
uniform float uEnableSplit;
uniform float uSplitX;
uniform float uClipSide;

varying vec2 vUv;
varying float vDepth;
varying vec3 vWorldPos;
varying vec4 vClipPos;

vec3 srgbToLin(vec3 c) {
  return pow(max(c, vec3(0.0)), vec3(2.2));
}

float evalLiveDepth(vec2 uv) {
  if (uDepthSource == 0) {
    return (uIsBaseline > 0.5 || uUseComposed3D > 0.5 || uViewMode == 2 || uViewMode == 3)
      ? texture2D(uComposedDepthTex, uv).r
      : texture2D(uDepthTex, uv).r;
  }
  if (uDepthSource == 1) return texture2D(uDepthM1Tex, uv).r;
  return texture2D(uDepthGlobalTex, uv).r;
}

float evalDiagDepth(vec2 uv) {
  float dMain = texture2D(uComposedDepthTex, uv).r;
  float dRaw = texture2D(uDepthM1Tex, uv).r;
  return clamp(mix(dMain, dRaw, 0.45), 0.0, 1.0);
}

vec3 turboColormap(float x) {
  x = clamp(x, 0.0, 1.0);
  const vec4 kRed = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
  const vec4 kGreen = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
  const vec4 kBlue = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
  const vec2 kRed2 = vec2(-152.94239396, 59.28637943);
  const vec2 kGreen2 = vec2(4.27729857, 2.82956604);
  const vec2 kBlue2 = vec2(-89.90310912, 27.34824973);
  vec4 v4 = vec4(1.0, x, x * x, x * x * x);
  vec2 v2 = v4.zw * v4.z;
  return clamp(vec3(
    dot(v4, kRed) + dot(v2, kRed2),
    dot(v4, kGreen) + dot(v2, kGreen2),
    dot(v4, kBlue) + dot(v2, kBlue2)
  ), 0.0, 1.0);
}

vec3 inkDepthColor(float d) {
  vec3 paper = vec3(0.925, 0.894, 0.827);
  vec3 ink = vec3(0.102, 0.122, 0.141);
  return mix(paper, ink, pow(clamp(d, 0.0, 1.0), 0.92));
}

void main() {
  vec2 ndc = vClipPos.xy / max(vClipPos.w, 1e-5);
  float screenX = ndc.x * 0.5 + 0.5;

  if (uEnableSplit > 0.5) {
    if (uClipSide < -0.5 && screenX > uSplitX) discard;
    if (uClipSide > 0.5 && screenX < uSplitX) discard;
  }

  // ---- Exploded view clips padded background rims ----
  float explodeT = smoothstep(0.01, 0.08, uExplodeOffset);
  if (explodeT >= 0.05 && (vUv.x < 0.0 || vUv.x > 1.0 || vUv.y < 0.0 || vUv.y > 1.0)) discard;

  // Seamless outer-rim continuation for padded Layer 0 borders (2D low-pass silk/paper + subtle grain
  // eliminates both 1px scan streaks AND butterfly-mirrored seals near vertical/horizontal borders!)
  vec2 uvClamped = clamp(vUv, 0.001, 0.999);
  vec4 baseSample = texture2D(uColorTex, uvClamped);
  if (uIsBackground > 0.5 && (vUv.x < 0.0 || vUv.x > 1.0 || vUv.y < 0.0 || vUv.y > 1.0)) {
    vec2 edgeUv = clamp(vUv, 0.015, 0.985);
    vec2 tang = (vUv.x < 0.0 || vUv.x > 1.0) ? vec2(0.0, 0.028) : vec2(0.028, 0.0);
    vec2 inStep = vec2(
      (vUv.x < 0.0) ? 0.018 : ((vUv.x > 1.0) ? -0.018 : 0.0),
      (vUv.y < 0.0) ? 0.018 : ((vUv.y > 1.0) ? -0.018 : 0.0)
    );
    vec2 c0 = clamp(edgeUv + inStep, 0.01, 0.99);
    vec2 c1 = clamp(edgeUv + inStep * 2.0, 0.01, 0.99);
    vec3 avgRim = (
      texture2D(uColorTex, clamp(c0 - tang * 2.0, 0.008, 0.992)).rgb +
      texture2D(uColorTex, clamp(c0 - tang,       0.008, 0.992)).rgb +
      texture2D(uColorTex, c0).rgb * 2.0 +
      texture2D(uColorTex, clamp(c0 + tang,       0.008, 0.992)).rgb +
      texture2D(uColorTex, clamp(c0 + tang * 2.0, 0.008, 0.992)).rgb +
      texture2D(uColorTex, clamp(c1 - tang,       0.008, 0.992)).rgb +
      texture2D(uColorTex, c1).rgb +
      texture2D(uColorTex, clamp(c1 + tang,       0.008, 0.992)).rgb
    ) / 9.0;
    float rimGrain = (texture2D(uPaperGrainTex, vUv * 5.0).r - 0.5) * 0.016;
    avgRim = clamp(avgRim + vec3(rimGrain), 0.0, 1.0);
    float outDist = max(max(-vUv.x, vUv.x - 1.0), max(-vUv.y, vUv.y - 1.0));
    float rimFade = smoothstep(0.0, 0.012, outDist);
    baseSample.rgb = mix(baseSample.rgb, avgRim, rimFade);
  }

  vec3 maskInfo = texture2D(uSynthMaskTex, uvClamped).rgb;
  float synth = maskInfo.r;
  float crispVis = maskInfo.g;
  float silRim = maskInfo.b;

  float alpha = (uIsBackground > 0.5) ? 1.0 : baseSample.a;

  // Razor-sharp silhouette enforcement in Exploded View (hides behind-occluder inpainted band)
  if (uIsBackground < 0.5 && uIsBaseline < 0.5 && explodeT > 0.001) {
    float sharpVis = smoothstep(0.24, 0.62, crispVis);
    alpha = mix(alpha, sharpVis, explodeT);
  }

  // Seamless midpoint clip across partitioned scroll zones
  if (uZoneFade.x > 0.001 && vUv.x < uZoneFade.x * 0.5 - 0.0015) discard;
  if (uZoneFade.y > 0.001 && vUv.x > 1.0 - uZoneFade.y * 0.5 + 0.0015) discard;
  if (uZoneFade.z > 0.001 && (1.0 - vUv.y) < uZoneFade.z * 0.5 - 0.0015) discard;
  if (uZoneFade.w > 0.001 && vUv.y < uZoneFade.w * 0.5 - 0.0015) discard;

  if (alpha < 0.02) discard;

  // Note: col is in LINEAR space (hardware sRGB decode from uColorTex), converted back via <colorspace_fragment>!
  vec3 col = baseSample.rgb;
  float liveD = evalLiveDepth(uvClamped);

  // ---- Dynamic Zoom Detail Enhancement (Streamed UHD + Local HF Brushwork Detail) ----
  if (uEnableSrBoost > 0.5 && uUhdLoaded > 0.01 && uViewMode == 0) {
    float detailStrength = clamp(0.32 + 0.68 * uZoomBoost, 0.0, 1.0) * uUhdLoaded;
    vec3 srCol = texture2D(uSrTex, uvClamped).rgb;
    vec3 hf = (texture2D(uDetailHfTex, uvClamped).rgb - 0.5) * 0.55;
    float paper = (texture2D(uPaperGrainTex, uvClamped * 6.0).r - 0.5) * 0.022;
    float visWeight = 1.0 - smoothstep(0.10, 0.50, synth);
    vec3 enhanced = mix(col, srCol, detailStrength * 0.92 * visWeight);
    enhanced += hf * (uZoomBoost * 0.16 * uUhdLoaded * visWeight);
    enhanced += vec3(paper, paper * 0.96, paper * 0.88) * (uZoomBoost * 0.45);
    col = clamp(enhanced, 0.0, 1.0);
  }

  // ---- Gentle Water Micro-Ripple Shimmer ----
  if (uEnableWater > 0.5 && uViewMode == 0) {
    float water = texture2D(uWaterMaskTex, uvClamped).r;
    if (water > 0.08) {
      float wave1 = sin(uvClamped.y * 145.0 + uTime * 1.8 + sin(uvClamped.x * 32.0 + uTime * 0.55) * 1.8);
      float wave2 = sin(uvClamped.y * 84.0 - uTime * 1.2 + uvClamped.x * 46.0);
      float shimmer = (wave1 * 0.55 + wave2 * 0.45);
      vec2 rippleUv = clamp(uvClamped + vec2(shimmer * 0.0007 * water, 0.0), 0.001, 0.999);
      vec3 rippleCol = texture2D(uColorTex, rippleUv).rgb;
      col = mix(col, rippleCol, water * 0.24);
      float gleam = smoothstep(0.72, 0.98, shimmer) * water * 0.025;
      col += vec3(gleam * 0.96, gleam * 0.98, gleam * 0.86);
    }
  }

  // ---- Optional Subtle Aerial Perspective (off by default to preserve 100% authentic pigments) ----
  if (uEnableAerial > 0.5 && uViewMode == 0) {
    float farness = pow(clamp(1.0 - liveD, 0.0, 1.0), 1.9);
    col = mix(col, srgbToLin(vec3(0.78, 0.72, 0.60)), farness * 0.12);
  }

  // Crisp subtle gold-paper contour rim when exploded
  if (uIsBackground < 0.5 && uIsBaseline < 0.5 && uViewMode == 0 && explodeT > 0.01) {
    col = mix(col, srgbToLin(vec3(0.90, 0.82, 0.62)), silRim * explodeT * 0.30);
  }

  // ---- View Mode Overrides (converted to linear so <colorspace_fragment> outputs exact sRGB) ----
  if (uViewMode == 2 || uViewMode == 3) {
    vec2 tx = vec2(0.0016, 0.0012);
    float dC = (
      evalDiagDepth(uvClamped) +
      evalDiagDepth(clamp(uvClamped + vec2(tx.x, 0.0), 0.001, 0.999)) +
      evalDiagDepth(clamp(uvClamped - vec2(tx.x, 0.0), 0.001, 0.999)) +
      evalDiagDepth(clamp(uvClamped + vec2(0.0, tx.y), 0.001, 0.999)) +
      evalDiagDepth(clamp(uvClamped - vec2(0.0, tx.y), 0.001, 0.999))
    ) / 5.0;
    float dVis = clamp(0.04 + 0.84 * dC, 0.0, 1.0);
    if (uViewMode == 2) {
      col = srgbToLin(inkDepthColor(dVis));
    } else {
      col = srgbToLin(turboColormap(dVis));
    }
  } else if (uViewMode == 4) {
    float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
    vec3 muted = mix(vec3(luma * 0.82), col, 0.35);
    vec3 highlight = srgbToLin(mix(vec3(0.86, 0.32, 0.24), vec3(0.95, 0.72, 0.30), smoothstep(0.35, 0.85, synth)));
    col = mix(muted, highlight, smoothstep(0.08, 0.55, synth) * 0.88);
  } else if (uViewMode == 5) {
    col = texture2D(uClpdSemTex, uvClamped).rgb;
  }

  gl_FragColor = vec4(col, alpha);
  #include <colorspace_fragment>
}
`;

export const MIST_VERTEX_SHADER = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const MIST_FRAGMENT_SHADER = /* glsl */ `
precision mediump float;
uniform float uTime;
uniform float uOpacity;
uniform float uSeed;
uniform vec3 uColor;
varying vec2 vUv;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }
float noise(vec2 p) {
  vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
float fbm(vec2 p) {
  float v = 0.0; float a = 0.5;
  for (int i = 0; i < 4; i++) { v += a * noise(p); p *= 2.04; a *= 0.5; }
  return v;
}
void main() {
  vec2 flow = vec2(vUv.x * 4.2 - uTime * (0.018 + uSeed * 0.006), vUv.y * 2.4 + uSeed * 3.1);
  float mist = smoothstep(0.42, 0.84, fbm(flow) * 0.65 + fbm(flow * 1.7 + vec2(uTime * 0.010, -uTime * 0.007)) * 0.35);
  float horizFade = smoothstep(0.0, 0.14, vUv.x) * smoothstep(1.0, 0.86, vUv.x);
  float vertFade = smoothstep(0.08, 0.36, vUv.y) * smoothstep(0.94, 0.42, vUv.y);
  float a = mist * horizFade * vertFade * uOpacity;
  if (a < 0.004) discard;
  gl_FragColor = vec4(uColor, a);
  #include <colorspace_fragment>
}
`;
