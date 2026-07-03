// Modular image / mask filter pipeline for the crack detection app.
// Each filter is its own pure function so filters can be added, removed
// or reordered without touching the rest of the code.
//
// Two data flavours:
//   - Float32Array grayscale image ("gray")
//   - Uint8Array binary mask (0/1)
//
// The pipeline in `applyPipeline` runs filters in a fixed, sensible order:
//   1. Pre-blur (gray)          → smoothed gray
//   2. Source selection         → binary mask from model OR threshold/edge
//   3. Morphology (mask)
//   4. Shape / component filters (mask)
//   5. ROI mask, pixel-area gate, skeletonize (mask)
// See FilterState for every knob.

// ============ Types ============

export type FilterState = {
  // 1. Pre-blur (applied to gray before any threshold / edge filter)
  gaussian:   { enabled: boolean; kernel: number; sigma: number };
  median:     { enabled: boolean; kernel: number };
  bilateral:  { enabled: boolean; diameter: number; sigmaColor: number; sigmaSpace: number };
  average:    { enabled: boolean; kernel: number };

  // 2. Source: which base mask feeds the rest of the pipeline.
  //    "model" uses the model output as-is. The threshold / edge options
  //    IGNORE the model and derive the mask from the (pre-blurred) gray.
  source:
    | { kind: "model" }
    | { kind: "manual"; threshold: number }
    | { kind: "adaptive"; blockSize: number; C: number }
    | { kind: "otsu" }
    | { kind: "canny"; low: number; high: number }
    | { kind: "sobel"; kernel: number; threshold: number }
    | { kind: "laplacian"; threshold: number };

  // 3. Morphology (applied in this order)
  opening:  { enabled: boolean; kernel: number };
  closing:  { enabled: boolean; kernel: number };
  erode:    { enabled: boolean; kernel: number; iterations: number };
  dilate:   { enabled: boolean; kernel: number; iterations: number };

  // 4. Component / shape filters
  components:  { enabled: boolean; minArea: number; maxArea: number };
  aspect:      { enabled: boolean; min: number; max: number };
  circularity: { enabled: boolean; maxCirc: number }; // reject blobs "more round than" this
  bbox:        { enabled: boolean; minW: number; maxW: number; minH: number; maxH: number };
  length:      { enabled: boolean; minLength: number; maxLength: number };
  width:       { enabled: boolean; minWidth: number; maxWidth: number }; // via distance transform
  contour:     { enabled: boolean; minPerimeter: number; minSolidity: number };

  // 5. Global gates
  roi:        { enabled: boolean; x: number; y: number; w: number; h: number }; // fractions 0..1
  pixelArea:  { enabled: boolean; threshold: number };  // whole-mask pixel count
  confidence: { enabled: boolean; threshold: number };  // 0..1, applied at UI layer
  severity:   { enabled: boolean; min: "minor" | "moderate" | "severe" }; // by max width

  // 6. Presentation
  skeleton: { enabled: boolean };
};

export const DEFAULT_FILTERS: FilterState = {
  gaussian:   { enabled: false, kernel: 5, sigma: 1.4 },
  median:     { enabled: false, kernel: 3 },
  bilateral:  { enabled: false, diameter: 5, sigmaColor: 30, sigmaSpace: 30 },
  average:    { enabled: false, kernel: 3 },

  source:     { kind: "model" },

  opening:    { enabled: false, kernel: 3 },
  closing:    { enabled: false, kernel: 3 },
  erode:      { enabled: true,  kernel: 3, iterations: 1 },
  dilate:     { enabled: true,  kernel: 3, iterations: 1 },

  components: { enabled: true,  minArea: 25,  maxArea: 100000 },
  aspect:     { enabled: false, min: 1.5, max: 100 },
  circularity:{ enabled: false, maxCirc: 0.7 },
  bbox:       { enabled: false, minW: 0, maxW: 512, minH: 0, maxH: 512 },
  length:     { enabled: false, minLength: 10, maxLength: 1000 },
  width:      { enabled: false, minWidth: 1, maxWidth: 20 },
  contour:    { enabled: false, minPerimeter: 20, minSolidity: 0 },

  roi:        { enabled: false, x: 0, y: 0, w: 1, h: 1 },
  pixelArea:  { enabled: false, threshold: 40 },
  confidence: { enabled: false, threshold: 0.9 },
  severity:   { enabled: false, min: "minor" },

  skeleton:   { enabled: false },
};

// ============ Small helpers ============

const idx = (x: number, y: number, w: number) => y * w + x;

function ensureOdd(n: number) { return n % 2 === 0 ? n + 1 : n; }

// ============ 1. Pre-blur filters (gray → gray) ============

export function gaussianBlurGray(src: Float32Array, w: number, h: number, kernel: number, sigma: number): Float32Array {
  const k = ensureOdd(Math.max(3, kernel));
  const r = (k - 1) >> 1;
  const s = Math.max(0.1, sigma);
  const weights: number[] = [];
  let sum = 0;
  for (let i = -r; i <= r; i++) { const v = Math.exp(-(i * i) / (2 * s * s)); weights.push(v); sum += v; }
  for (let i = 0; i < weights.length; i++) weights[i] /= sum;
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = 0;
    for (let i = -r; i <= r; i++) { const xx = Math.min(w - 1, Math.max(0, x + i)); v += src[idx(xx, y, w)] * weights[i + r]; }
    tmp[idx(x, y, w)] = v;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = 0;
    for (let i = -r; i <= r; i++) { const yy = Math.min(h - 1, Math.max(0, y + i)); v += tmp[idx(x, yy, w)] * weights[i + r]; }
    out[idx(x, y, w)] = v;
  }
  return out;
}

export function medianBlurGray(src: Float32Array, w: number, h: number, kernel: number): Float32Array {
  const k = ensureOdd(Math.max(3, kernel));
  const r = (k - 1) >> 1;
  const out = new Float32Array(w * h);
  const buf: number[] = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    buf.length = 0;
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const xx = Math.min(w - 1, Math.max(0, x + dx));
      const yy = Math.min(h - 1, Math.max(0, y + dy));
      buf.push(src[idx(xx, yy, w)]);
    }
    buf.sort((a, b) => a - b);
    out[idx(x, y, w)] = buf[(buf.length - 1) >> 1];
  }
  return out;
}

export function bilateralGray(src: Float32Array, w: number, h: number, diameter: number, sigmaColor: number, sigmaSpace: number): Float32Array {
  const d = ensureOdd(Math.max(3, diameter));
  const r = (d - 1) >> 1;
  const sc = 2 * sigmaColor * sigmaColor;
  const ss = 2 * sigmaSpace * sigmaSpace;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = src[idx(x, y, w)];
    let wsum = 0, vsum = 0;
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const xx = Math.min(w - 1, Math.max(0, x + dx));
      const yy = Math.min(h - 1, Math.max(0, y + dy));
      const q = src[idx(xx, yy, w)];
      const wt = Math.exp(-(dx * dx + dy * dy) / ss - ((p - q) * (p - q)) / sc);
      wsum += wt; vsum += wt * q;
    }
    out[idx(x, y, w)] = vsum / (wsum || 1);
  }
  return out;
}

export function averageBlurGray(src: Float32Array, w: number, h: number, kernel: number): Float32Array {
  const k = ensureOdd(Math.max(3, kernel));
  const r = (k - 1) >> 1;
  const area = k * k;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const xx = Math.min(w - 1, Math.max(0, x + dx));
      const yy = Math.min(h - 1, Math.max(0, y + dy));
      s += src[idx(xx, yy, w)];
    }
    out[idx(x, y, w)] = s / area;
  }
  return out;
}

// ============ 2. Thresholds & edges (gray → mask). "dark" = crack (invert). ============

export function manualThreshold(src: Float32Array, w: number, h: number, t: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let i = 0; i < src.length; i++) out[i] = src[i] < t ? 1 : 0;
  return out;
}

export function otsuThreshold(src: Float32Array, w: number, h: number): Uint8Array {
  const hist = new Array(256).fill(0);
  for (let i = 0; i < src.length; i++) hist[Math.min(255, Math.max(0, src[i] | 0))]++;
  const total = src.length;
  let sum = 0; for (let i = 0; i < 256; i++) sum += i * hist[i];
  let sumB = 0, wB = 0, varMax = 0, t = 127;
  for (let i = 0; i < 256; i++) {
    wB += hist[i]; if (!wB) continue;
    const wF = total - wB; if (!wF) break;
    sumB += i * hist[i];
    const mB = sumB / wB, mF = (sum - sumB) / wF;
    const v = wB * wF * (mB - mF) * (mB - mF);
    if (v > varMax) { varMax = v; t = i; }
  }
  return manualThreshold(src, w, h, t);
}

export function adaptiveThreshold(src: Float32Array, w: number, h: number, blockSize: number, C: number): Uint8Array {
  const b = ensureOdd(Math.max(3, blockSize));
  const r = (b - 1) >> 1;
  const out = new Uint8Array(w * h);
  // integral image for fast mean
  const ii = new Float64Array((w + 1) * (h + 1));
  for (let y = 1; y <= h; y++) {
    let rs = 0;
    for (let x = 1; x <= w; x++) {
      rs += src[idx(x - 1, y - 1, w)];
      ii[y * (w + 1) + x] = ii[(y - 1) * (w + 1) + x] + rs;
    }
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const x0 = Math.max(0, x - r), y0 = Math.max(0, y - r);
    const x1 = Math.min(w - 1, x + r), y1 = Math.min(h - 1, y + r);
    const area = (x1 - x0 + 1) * (y1 - y0 + 1);
    const s = ii[(y1 + 1) * (w + 1) + (x1 + 1)] - ii[y0 * (w + 1) + (x1 + 1)] - ii[(y1 + 1) * (w + 1) + x0] + ii[y0 * (w + 1) + x0];
    const mean = s / area;
    out[idx(x, y, w)] = src[idx(x, y, w)] < mean - C ? 1 : 0;
  }
  return out;
}

export function sobelEdges(src: Float32Array, w: number, h: number, threshold: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const gx =
      -src[idx(x - 1, y - 1, w)] + src[idx(x + 1, y - 1, w)]
      - 2 * src[idx(x - 1, y, w)] + 2 * src[idx(x + 1, y, w)]
      - src[idx(x - 1, y + 1, w)] + src[idx(x + 1, y + 1, w)];
    const gy =
      -src[idx(x - 1, y - 1, w)] - 2 * src[idx(x, y - 1, w)] - src[idx(x + 1, y - 1, w)]
      + src[idx(x - 1, y + 1, w)] + 2 * src[idx(x, y + 1, w)] + src[idx(x + 1, y + 1, w)];
    if (Math.hypot(gx, gy) > threshold) out[idx(x, y, w)] = 1;
  }
  return out;
}

export function laplacianEdges(src: Float32Array, w: number, h: number, threshold: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const v = -4 * src[idx(x, y, w)] + src[idx(x - 1, y, w)] + src[idx(x + 1, y, w)] + src[idx(x, y - 1, w)] + src[idx(x, y + 1, w)];
    if (Math.abs(v) > threshold) out[idx(x, y, w)] = 1;
  }
  return out;
}

// Simplified Canny: Gaussian → Sobel magnitude → double threshold → hysteresis
export function cannyEdges(src: Float32Array, w: number, h: number, low: number, high: number): Uint8Array {
  const g = gaussianBlurGray(src, w, h, 5, 1.2);
  const mag = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const gx =
      -g[idx(x - 1, y - 1, w)] + g[idx(x + 1, y - 1, w)]
      - 2 * g[idx(x - 1, y, w)] + 2 * g[idx(x + 1, y, w)]
      - g[idx(x - 1, y + 1, w)] + g[idx(x + 1, y + 1, w)];
    const gy =
      -g[idx(x - 1, y - 1, w)] - 2 * g[idx(x, y - 1, w)] - g[idx(x + 1, y - 1, w)]
      + g[idx(x - 1, y + 1, w)] + 2 * g[idx(x, y + 1, w)] + g[idx(x + 1, y + 1, w)];
    mag[idx(x, y, w)] = Math.hypot(gx, gy);
  }
  const strong = new Uint8Array(w * h), weak = new Uint8Array(w * h);
  for (let i = 0; i < mag.length; i++) {
    if (mag[i] >= high) strong[i] = 1;
    else if (mag[i] >= low) weak[i] = 1;
  }
  // hysteresis
  const out = new Uint8Array(strong);
  const stack: number[] = [];
  for (let i = 0; i < out.length; i++) if (out[i]) stack.push(i);
  while (stack.length) {
    const p = stack.pop()!;
    const x = p % w, y = (p / w) | 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
      const q = idx(xx, yy, w);
      if (weak[q] && !out[q]) { out[q] = 1; stack.push(q); }
    }
  }
  return out;
}

// ============ 3. Morphology (mask → mask) ============

export function dilateMask(mask: Uint8Array, w: number, h: number, kernel: number, iterations = 1): Uint8Array {
  const k = ensureOdd(Math.max(3, kernel));
  const r = (k - 1) >> 1;
  let src = mask;
  for (let it = 0; it < iterations; it++) {
    const out = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let hit = 0;
      for (let dy = -r; dy <= r && !hit; dy++) for (let dx = -r; dx <= r && !hit; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx >= 0 && yy >= 0 && xx < w && yy < h && src[idx(xx, yy, w)]) hit = 1;
      }
      out[idx(x, y, w)] = hit;
    }
    src = out;
  }
  return src;
}

export function erodeMask(mask: Uint8Array, w: number, h: number, kernel: number, iterations = 1): Uint8Array {
  const k = ensureOdd(Math.max(3, kernel));
  const r = (k - 1) >> 1;
  let src = mask;
  for (let it = 0; it < iterations; it++) {
    const out = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let keep = 1;
      for (let dy = -r; dy <= r && keep; dy++) for (let dx = -r; dx <= r && keep; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= w || yy >= h || !src[idx(xx, yy, w)]) keep = 0;
      }
      out[idx(x, y, w)] = keep;
    }
    src = out;
  }
  return src;
}

export function morphOpen(mask: Uint8Array, w: number, h: number, kernel: number): Uint8Array {
  return dilateMask(erodeMask(mask, w, h, kernel, 1), w, h, kernel, 1);
}
export function morphClose(mask: Uint8Array, w: number, h: number, kernel: number): Uint8Array {
  return erodeMask(dilateMask(mask, w, h, kernel, 1), w, h, kernel, 1);
}

// ============ 4. Connected components & shape filters ============

export type Blob = {
  pixels: number[];
  area: number;
  minX: number; minY: number; maxX: number; maxY: number;
  perimeter: number;
  cx: number; cy: number;
  elong: number; // major/minor via PCA
};

export function extractBlobs(mask: Uint8Array, w: number, h: number): Blob[] {
  const visited = new Uint8Array(w * h);
  const blobs: Blob[] = [];
  const stack: number[] = [];
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i] || visited[i]) continue;
    stack.length = 0; stack.push(i);
    const pix: number[] = [];
    let minX = w, minY = h, maxX = 0, maxY = 0, per = 0;
    while (stack.length) {
      const p = stack.pop()!;
      if (visited[p] || !mask[p]) continue;
      visited[p] = 1; pix.push(p);
      const x = p % w, y = (p / w) | 0;
      if (x < minX) minX = x; if (y < minY) minY = y;
      if (x > maxX) maxX = x; if (y > maxY) maxY = y;
      let border = 0;
      const push = (xx: number, yy: number) => {
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) { border = 1; return; }
        const q = idx(xx, yy, w);
        if (!mask[q]) { border = 1; return; }
        if (!visited[q]) stack.push(q);
      };
      push(x - 1, y); push(x + 1, y); push(x, y - 1); push(x, y + 1);
      push(x - 1, y - 1); push(x + 1, y - 1); push(x - 1, y + 1); push(x + 1, y + 1);
      if (border) per++;
    }
    let mx = 0, my = 0;
    for (const p of pix) { mx += p % w; my += (p / w) | 0; }
    mx /= pix.length; my /= pix.length;
    let sxx = 0, syy = 0, sxy = 0;
    for (const p of pix) {
      const dx = (p % w) - mx, dy = ((p / w) | 0) - my;
      sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
    }
    sxx /= pix.length; syy /= pix.length; sxy /= pix.length;
    const tr = sxx + syy, det = sxx * syy - sxy * sxy;
    const disc = Math.max(0, tr * tr / 4 - det);
    const l1 = tr / 2 + Math.sqrt(disc);
    const l2 = Math.max(1e-6, tr / 2 - Math.sqrt(disc));
    blobs.push({
      pixels: pix, area: pix.length,
      minX, minY, maxX, maxY, perimeter: per,
      cx: mx, cy: my,
      elong: Math.sqrt(l1 / l2),
    });
  }
  return blobs;
}

function rasterize(blobs: Blob[], w: number, h: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (const b of blobs) for (const p of b.pixels) out[p] = 1;
  return out;
}

export function filterByArea(mask: Uint8Array, w: number, h: number, min: number, max: number): Uint8Array {
  return rasterize(extractBlobs(mask, w, h).filter(b => b.area >= min && b.area <= max), w, h);
}
export function filterByAspect(mask: Uint8Array, w: number, h: number, min: number, max: number): Uint8Array {
  return rasterize(extractBlobs(mask, w, h).filter(b => {
    const bw = Math.max(1, b.maxX - b.minX + 1), bh = Math.max(1, b.maxY - b.minY + 1);
    const a = Math.max(bw, bh) / Math.min(bw, bh);
    return a >= min && a <= max;
  }), w, h);
}
export function filterByCircularity(mask: Uint8Array, w: number, h: number, maxCirc: number): Uint8Array {
  return rasterize(extractBlobs(mask, w, h).filter(b => {
    const c = (4 * Math.PI * b.area) / Math.max(1, b.perimeter * b.perimeter);
    return c <= maxCirc; // reject round
  }), w, h);
}
export function filterByBBox(mask: Uint8Array, w: number, h: number, minW: number, maxW: number, minH: number, maxH: number): Uint8Array {
  return rasterize(extractBlobs(mask, w, h).filter(b => {
    const bw = b.maxX - b.minX + 1, bh = b.maxY - b.minY + 1;
    return bw >= minW && bw <= maxW && bh >= minH && bh <= maxH;
  }), w, h);
}
export function filterByLength(mask: Uint8Array, w: number, h: number, minLen: number, maxLen: number): Uint8Array {
  return rasterize(extractBlobs(mask, w, h).filter(b => {
    const bw = b.maxX - b.minX + 1, bh = b.maxY - b.minY + 1;
    const len = Math.max(bw, bh);
    return len >= minLen && len <= maxLen;
  }), w, h);
}
export function filterByContour(mask: Uint8Array, w: number, h: number, minPerimeter: number, minSolidity: number): Uint8Array {
  return rasterize(extractBlobs(mask, w, h).filter(b => {
    if (b.perimeter < minPerimeter) return false;
    const bboxArea = Math.max(1, (b.maxX - b.minX + 1) * (b.maxY - b.minY + 1));
    const solidity = b.area / bboxArea; // proxy for solidity (blob vs bounding box)
    return solidity >= minSolidity;
  }), w, h);
}

// ============ 5. Global gates & extras ============

// Chamfer distance transform (approx, 3x3). Higher = further from background.
export function distanceTransform(mask: Uint8Array, w: number, h: number): Float32Array {
  const INF = 1e9;
  const d = new Float32Array(w * h);
  for (let i = 0; i < mask.length; i++) d[i] = mask[i] ? INF : 0;
  // forward
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!d[idx(x, y, w)]) continue;
    let m = d[idx(x, y, w)];
    if (x > 0) m = Math.min(m, d[idx(x - 1, y, w)] + 1);
    if (y > 0) m = Math.min(m, d[idx(x, y - 1, w)] + 1);
    if (x > 0 && y > 0) m = Math.min(m, d[idx(x - 1, y - 1, w)] + 1.414);
    if (x < w - 1 && y > 0) m = Math.min(m, d[idx(x + 1, y - 1, w)] + 1.414);
    d[idx(x, y, w)] = m;
  }
  // backward
  for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--) {
    if (!d[idx(x, y, w)]) continue;
    let m = d[idx(x, y, w)];
    if (x < w - 1) m = Math.min(m, d[idx(x + 1, y, w)] + 1);
    if (y < h - 1) m = Math.min(m, d[idx(x, y + 1, w)] + 1);
    if (x < w - 1 && y < h - 1) m = Math.min(m, d[idx(x + 1, y + 1, w)] + 1.414);
    if (x > 0 && y < h - 1) m = Math.min(m, d[idx(x - 1, y + 1, w)] + 1.414);
    d[idx(x, y, w)] = m;
  }
  return d;
}

// Filter blobs by estimated width (2 * max distance transform value within blob).
export function filterByWidth(mask: Uint8Array, w: number, h: number, minWidth: number, maxWidth: number): Uint8Array {
  const dist = distanceTransform(mask, w, h);
  const blobs = extractBlobs(mask, w, h);
  return rasterize(blobs.filter(b => {
    let maxD = 0;
    for (const p of b.pixels) if (dist[p] > maxD) maxD = dist[p];
    const width = 2 * maxD;
    return width >= minWidth && width <= maxWidth;
  }), w, h);
}

export function applyROI(mask: Uint8Array, w: number, h: number, roi: { x: number; y: number; w: number; h: number }): Uint8Array {
  const out = new Uint8Array(mask);
  const x0 = Math.max(0, Math.floor(roi.x * w));
  const y0 = Math.max(0, Math.floor(roi.y * h));
  const x1 = Math.min(w, Math.floor((roi.x + roi.w) * w));
  const y1 = Math.min(h, Math.floor((roi.y + roi.h) * h));
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (x < x0 || x >= x1 || y < y0 || y >= y1) out[idx(x, y, w)] = 0;
  }
  return out;
}

export function pixelAreaGate(mask: Uint8Array, threshold: number): Uint8Array {
  let c = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i]) c++;
  return c >= threshold ? mask : new Uint8Array(mask.length);
}

// Zhang-Suen thinning
export function skeletonize(mask: Uint8Array, w: number, h: number): Uint8Array {
  const m = new Uint8Array(mask);
  const at = (x: number, y: number) => (x < 0 || y < 0 || x >= w || y >= h ? 0 : m[idx(x, y, w)]);
  let changed = true;
  while (changed) {
    changed = false;
    for (const step of [0, 1]) {
      const kill: number[] = [];
      for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
        if (!m[idx(x, y, w)]) continue;
        const P = [
          at(x, y - 1), at(x + 1, y - 1), at(x + 1, y),
          at(x + 1, y + 1), at(x, y + 1), at(x - 1, y + 1),
          at(x - 1, y), at(x - 1, y - 1),
        ];
        const B = P.reduce((a, b) => a + b, 0);
        if (B < 2 || B > 6) continue;
        let A = 0;
        for (let i = 0; i < 8; i++) if (P[i] === 0 && P[(i + 1) % 8] === 1) A++;
        if (A !== 1) continue;
        if (step === 0) {
          if (P[0] * P[2] * P[4] !== 0) continue;
          if (P[2] * P[4] * P[6] !== 0) continue;
        } else {
          if (P[0] * P[2] * P[6] !== 0) continue;
          if (P[0] * P[4] * P[6] !== 0) continue;
        }
        kill.push(idx(x, y, w));
      }
      if (kill.length) { changed = true; for (const k of kill) m[k] = 0; }
    }
  }
  return m;
}

// ============ Severity ============

export function severityFromDistance(mask: Uint8Array, w: number, h: number): "none" | "minor" | "moderate" | "severe" {
  let has = false;
  for (let i = 0; i < mask.length; i++) if (mask[i]) { has = true; break; }
  if (!has) return "none";
  const d = distanceTransform(mask, w, h);
  let maxW = 0;
  for (let i = 0; i < d.length; i++) if (d[i] > maxW) maxW = d[i];
  const width = 2 * maxW;
  if (width < 3) return "minor";
  if (width < 6) return "moderate";
  return "severe";
}

// ============ Pipeline ============

export type PipelineInput = {
  gray: Float32Array;
  w: number;
  h: number;
  modelMask: Uint8Array;
};

export type PipelineOutput = {
  mask: Uint8Array;
  severity: "none" | "minor" | "moderate" | "severe";
  gatedByPixelArea: boolean;
  gatedByConfidence: boolean;
};

export function applyPipeline(input: PipelineInput, s: FilterState, confidence: number): PipelineOutput {
  const { w, h } = input;
  let gray = input.gray;

  // 1. Pre-blur
  if (s.gaussian.enabled)  gray = gaussianBlurGray(gray, w, h, s.gaussian.kernel, s.gaussian.sigma);
  if (s.median.enabled)    gray = medianBlurGray(gray, w, h, s.median.kernel);
  if (s.bilateral.enabled) gray = bilateralGray(gray, w, h, s.bilateral.diameter, s.bilateral.sigmaColor, s.bilateral.sigmaSpace);
  if (s.average.enabled)   gray = averageBlurGray(gray, w, h, s.average.kernel);

  // 2. Source
  let mask: Uint8Array;
  switch (s.source.kind) {
    case "manual":    mask = manualThreshold(gray, w, h, s.source.threshold); break;
    case "adaptive":  mask = adaptiveThreshold(gray, w, h, s.source.blockSize, s.source.C); break;
    case "otsu":      mask = otsuThreshold(gray, w, h); break;
    case "canny":     mask = cannyEdges(gray, w, h, s.source.low, s.source.high); break;
    case "sobel":     mask = sobelEdges(gray, w, h, s.source.threshold); break;
    case "laplacian": mask = laplacianEdges(gray, w, h, s.source.threshold); break;
    default:          mask = new Uint8Array(input.modelMask);
  }

  // 3. Morphology
  if (s.opening.enabled) mask = morphOpen(mask, w, h, s.opening.kernel);
  if (s.closing.enabled) mask = morphClose(mask, w, h, s.closing.kernel);
  if (s.erode.enabled)   mask = erodeMask(mask, w, h, s.erode.kernel, s.erode.iterations);
  if (s.dilate.enabled)  mask = dilateMask(mask, w, h, s.dilate.kernel, s.dilate.iterations);

  // 4. Shape / component filters
  if (s.components.enabled)  mask = filterByArea(mask, w, h, s.components.minArea, s.components.maxArea);
  if (s.aspect.enabled)      mask = filterByAspect(mask, w, h, s.aspect.min, s.aspect.max);
  if (s.circularity.enabled) mask = filterByCircularity(mask, w, h, s.circularity.maxCirc);
  if (s.bbox.enabled)        mask = filterByBBox(mask, w, h, s.bbox.minW, s.bbox.maxW, s.bbox.minH, s.bbox.maxH);
  if (s.length.enabled)      mask = filterByLength(mask, w, h, s.length.minLength, s.length.maxLength);
  if (s.width.enabled)       mask = filterByWidth(mask, w, h, s.width.minWidth, s.width.maxWidth);
  if (s.contour.enabled)     mask = filterByContour(mask, w, h, s.contour.minPerimeter, s.contour.minSolidity);

  // 5. ROI + pixel-area gate
  if (s.roi.enabled) mask = applyROI(mask, w, h, s.roi);
  let gatedPix = false;
  if (s.pixelArea.enabled) {
    const before = mask;
    mask = pixelAreaGate(mask, s.pixelArea.threshold);
    let any = false; for (let i = 0; i < mask.length; i++) if (mask[i]) { any = true; break; }
    let anyBefore = false; for (let i = 0; i < before.length; i++) if (before[i]) { anyBefore = true; break; }
    gatedPix = anyBefore && !any;
  }

  // 6. Skeleton (presentation)
  if (s.skeleton.enabled) mask = skeletonize(mask, w, h);

  const severity = severityFromDistance(mask, w, h);
  const order = { none: 0, minor: 1, moderate: 2, severe: 3 } as const;
  let gatedSev = false;
  if (s.severity.enabled && order[severity] < order[s.severity.min]) {
    mask = new Uint8Array(mask.length);
    gatedSev = true;
  }

  const gatedByConfidence = s.confidence.enabled && confidence < s.confidence.threshold;
  if (gatedByConfidence) mask = new Uint8Array(mask.length);

  return {
    mask,
    severity: gatedSev ? "none" : severity,
    gatedByPixelArea: gatedPix,
    gatedByConfidence,
  };
}
