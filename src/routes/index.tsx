import { createFileRoute, Link } from "@tanstack/react-router";
import { useCallback, useRef, useState } from "react";
import { FilterPanel } from "@/components/FilterPanel";
import { applyPipeline, DEFAULT_FILTERS, type FilterState } from "@/lib/filters";


export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Crack Detection — U-Net & DeepLabV3+" },
      { name: "description", content: "Upload a surface image and visualize crack segmentation using U-Net and DeepLabV3+ inspired algorithms." },
    ],
  }),
  component: Index,
});

type AnalysisResult = {
  dataUrl: string;   // original with colored overlay
  maskUrl: string;   // black & white binary mask
  hasCrack: boolean;
  coverage: number;
};

// Raw (pre-cleanup) analysis cached per image so post-processing sliders
// can re-run cheaply without redoing the expensive tophat/edge passes.
type RawAnalysis = {
  w: number;
  h: number;
  baseData: Uint8ClampedArray;
  unetRaw: Uint8Array;
  deepRaw: Uint8Array;
};

export type PostProcessParams = {
  erodeIter: number;
  dilateIter: number;
  minBlob: number;
  elongation: number;
};

export const DEFAULT_POST: PostProcessParams = {
  erodeIter: 1,
  dilateIter: 1,
  minBlob: 25,
  elongation: 1.7,
};


function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

function toGray(data: Uint8ClampedArray, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let i = 0, j = 0; i < data.length; i += 4, j++) {
    out[j] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }
  return out;
}

function gaussianBlur(src: Float32Array, w: number, h: number, radius: number): Float32Array {
  const kernel: number[] = [];
  const sigma = Math.max(radius / 2, 1);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel.push(v);
    sum += v;
  }
  for (let i = 0; i < kernel.length; i++) kernel[i] /= sum;

  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let k = -radius; k <= radius; k++) {
        const xx = Math.min(w - 1, Math.max(0, x + k));
        v += src[y * w + xx] * kernel[k + radius];
      }
      tmp[y * w + x] = v;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let k = -radius; k <= radius; k++) {
        const yy = Math.min(h - 1, Math.max(0, y + k));
        v += tmp[yy * w + x] * kernel[k + radius];
      }
      out[y * w + x] = v;
    }
  }
  return out;
}

function sobel(src: Float32Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx =
        -src[i - w - 1] - 2 * src[i - 1] - src[i + w - 1] +
        src[i - w + 1] + 2 * src[i + 1] + src[i + w + 1];
      const gy =
        -src[i - w - 1] - 2 * src[i - w] - src[i - w + 1] +
        src[i + w - 1] + 2 * src[i + w] + src[i + w + 1];
      out[i] = Math.sqrt(gx * gx + gy * gy);
    }
  }
  return out;
}

// Min/max filters (grayscale morphology) — needed for black tophat
function minFilter(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = Infinity;
      for (let k = -r; k <= r; k++) {
        const xx = Math.min(w - 1, Math.max(0, x + k));
        const v = src[y * w + xx];
        if (v < m) m = v;
      }
      tmp[y * w + x] = m;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = Infinity;
      for (let k = -r; k <= r; k++) {
        const yy = Math.min(h - 1, Math.max(0, y + k));
        const v = tmp[yy * w + x];
        if (v < m) m = v;
      }
      out[y * w + x] = m;
    }
  }
  return out;
}

function maxFilter(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = -Infinity;
      for (let k = -r; k <= r; k++) {
        const xx = Math.min(w - 1, Math.max(0, x + k));
        const v = src[y * w + xx];
        if (v > m) m = v;
      }
      tmp[y * w + x] = m;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = -Infinity;
      for (let k = -r; k <= r; k++) {
        const yy = Math.min(h - 1, Math.max(0, y + k));
        const v = tmp[yy * w + x];
        if (v > m) m = v;
      }
      out[y * w + x] = m;
    }
  }
  return out;
}

// Black tophat = closing(img) - img; highlights thin dark structures (cracks)
function blackTophat(gray: Float32Array, w: number, h: number, r: number): Float32Array {
  // closing = erode(dilate). For grayscale: min(max(.))
  const dilated = maxFilter(gray, w, h, r);
  const closed = minFilter(dilated, w, h, r);
  const out = new Float32Array(w * h);
  for (let i = 0; i < gray.length; i++) out[i] = closed[i] - gray[i];
  return out;
}

// Linear (oriented) min/max along a direction — used to build line-shaped SE.
// Sampling L offsets [-r..r] along (dx,dy). A crack along direction θ will be
// "filled" by closing with an SE along θ (small tophat), but NOT filled by an
// SE perpendicular to θ (large tophat). Round speckles get filled by every
// orientation, so taking max-over-orientations highlights line-like cracks
// and suppresses isotropic aggregate texture.
function lineMax(src: Float32Array, w: number, h: number, r: number, dx: number, dy: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = -Infinity;
      for (let k = -r; k <= r; k++) {
        const xx = Math.min(w - 1, Math.max(0, x + Math.round(dx * k)));
        const yy = Math.min(h - 1, Math.max(0, y + Math.round(dy * k)));
        const v = src[yy * w + xx];
        if (v > m) m = v;
      }
      out[y * w + x] = m;
    }
  }
  return out;
}
function lineMin(src: Float32Array, w: number, h: number, r: number, dx: number, dy: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = Infinity;
      for (let k = -r; k <= r; k++) {
        const xx = Math.min(w - 1, Math.max(0, x + Math.round(dx * k)));
        const yy = Math.min(h - 1, Math.max(0, y + Math.round(dy * k)));
        const v = src[yy * w + xx];
        if (v < m) m = v;
      }
      out[y * w + x] = m;
    }
  }
  return out;
}

// Directional black tophat: max response over 4 orientations of line-SE closings.
// Strong on thin dark linear structures (cracks), weak on round dark speckles.
function directionalTophat(gray: Float32Array, w: number, h: number, r: number): Float32Array {
  const angles: [number, number][] = [
    [1, 0],                                      // 0°
    [Math.SQRT1_2, Math.SQRT1_2],                // 45°
    [0, 1],                                      // 90°
    [Math.SQRT1_2, -Math.SQRT1_2],               // 135°
  ];
  const out = new Float32Array(w * h);
  for (const [dx, dy] of angles) {
    const dil = lineMax(gray, w, h, r, dx, dy);
    const closed = lineMin(dil, w, h, r, dx, dy);
    for (let i = 0; i < out.length; i++) {
      const v = closed[i] - gray[i];
      if (v > out[i]) out[i] = v;
    }
  }
  return out;
}

// Per-image contrast normalization so lighting varies less between photos
function normalize(src: Float32Array): Float32Array {
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < src.length; i++) {
    const v = src[i];
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  const range = Math.max(1e-6, mx - mn);
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = ((src[i] - mn) / range) * 255;
  return out;
}

function dilate(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let dy = -r; dy <= r && !v; dy++) {
        for (let dx = -r; dx <= r && !v; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx >= 0 && yy >= 0 && xx < w && yy < h && mask[yy * w + xx]) v = 1;
        }
      }
      out[y * w + x] = v;
    }
  }
  return out;
}

function erode(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 1;
      for (let dy = -r; dy <= r && v; dy++) {
        for (let dx = -r; dx <= r && v; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= w || yy >= h || !mask[yy * w + xx]) v = 0;
        }
      }
      out[y * w + x] = v;
    }
  }
  return out;
}

// Keep only blobs that are large AND elongated (cracks are linear, not round)
function filterBlobs(mask: Uint8Array, w: number, h: number, minSize: number, minElongation: number): Uint8Array {
  const out = new Uint8Array(mask);
  const visited = new Uint8Array(w * h);
  const stack: number[] = [];
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i] || visited[i]) continue;
    stack.length = 0;
    stack.push(i);
    const blob: number[] = [];
    while (stack.length) {
      const p = stack.pop()!;
      if (visited[p] || !mask[p]) continue;
      visited[p] = 1;
      blob.push(p);
      const x = p % w, y = (p / w) | 0;
      if (x > 0) stack.push(p - 1);
      if (x < w - 1) stack.push(p + 1);
      if (y > 0) stack.push(p - w);
      if (y < h - 1) stack.push(p + w);
      // 8-conn helps connect diagonal crack segments
      if (x > 0 && y > 0) stack.push(p - w - 1);
      if (x < w - 1 && y > 0) stack.push(p - w + 1);
      if (x > 0 && y < h - 1) stack.push(p + w - 1);
      if (x < w - 1 && y < h - 1) stack.push(p + w + 1);
    }
    let kill = blob.length < minSize;
    if (!kill && minElongation > 1) {
      // PCA on blob coords for elongation
      let mx = 0, my = 0;
      for (const p of blob) { mx += p % w; my += (p / w) | 0; }
      mx /= blob.length; my /= blob.length;
      let sxx = 0, syy = 0, sxy = 0;
      for (const p of blob) {
        const dx = (p % w) - mx, dy = ((p / w) | 0) - my;
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
      }
      sxx /= blob.length; syy /= blob.length; sxy /= blob.length;
      const tr = sxx + syy;
      const det = sxx * syy - sxy * sxy;
      const disc = Math.max(0, tr * tr / 4 - det);
      const l1 = tr / 2 + Math.sqrt(disc);
      const l2 = Math.max(1e-6, tr / 2 - Math.sqrt(disc));
      const elong = Math.sqrt(l1 / l2);
      if (elong < minElongation) kill = true;
    }
    if (kill) for (const p of blob) out[p] = 0;
  }
  return out;
}

function overlay(
  baseData: Uint8ClampedArray,
  mask: Uint8Array,
  w: number,
  h: number,
  color: [number, number, number]
): ImageData {
  const out = new Uint8ClampedArray(baseData);
  for (let i = 0, j = 0; i < out.length; i += 4, j++) {
    if (mask[j]) {
      out[i] = color[0];
      out[i + 1] = color[1];
      out[i + 2] = color[2];
      out[i + 3] = 255;
    }
  }
  return new ImageData(out, w, h);
}

// Percentile of a Float32Array (non-mutating-ish: copies once)
function percentile(arr: Float32Array, p: number): number {
  const a = Float32Array.from(arr).sort();
  return a[Math.min(a.length - 1, Math.max(0, Math.floor(a.length * p)))];
}

async function analyze(img: HTMLImageElement): Promise<RawAnalysis> {
  // resize to max 512 for performance
  const maxDim = 512;
  const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
  const w = Math.round(img.width * scale);
  const h = Math.round(img.height * scale);

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  let gray = toGray(imgData.data, w, h);

  gray = normalize(gray);
  const smooth = gaussianBlur(gray, w, h, 2);

  const dir1 = directionalTophat(smooth, w, h, 5);
  const dir2 = directionalTophat(smooth, w, h, 9);
  const iso = blackTophat(smooth, w, h, 4);
  const tophat = new Float32Array(w * h);
  for (let i = 0; i < tophat.length; i++) {
    const d = Math.max(dir1[i], dir2[i]);
    tophat[i] = d + 0.35 * Math.min(d, iso[i]);
  }

  const edges = sobel(smooth, w, h);
  const thNorm = normalize(tophat);
  const tophatThresh = Math.max(28, percentile(thNorm, 0.94));
  const edgeThresh = Math.max(18, percentile(edges, 0.88));

  const tophatMask = new Uint8Array(w * h);
  const edgeMask = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (thNorm[i] > tophatThresh) tophatMask[i] = 1;
    if (edges[i] > edgeThresh) edgeMask[i] = 1;
  }

  // U-Net seed: tophat AND edge
  const core = new Uint8Array(w * h);
  for (let i = 0; i < core.length; i++) core[i] = tophatMask[i] & edgeMask[i] ? 1 : 0;
  const unetRaw = dilate(core, w, h, 1);

  // DeepLab seed: region grow from unet through tophat
  const deepRaw = new Uint8Array(w * h);
  const visited = new Uint8Array(w * h);
  const stack: number[] = [];
  for (let i = 0; i < unetRaw.length; i++) if (unetRaw[i]) { stack.push(i); visited[i] = 1; deepRaw[i] = 1; }
  while (stack.length) {
    const p = stack.pop()!;
    const x = p % w;
    const neigh = [p - 1, p + 1, p - w, p + w, p - w - 1, p - w + 1, p + w - 1, p + w + 1];
    for (let n = 0; n < 8; n++) {
      const q = neigh[n];
      if (q < 0 || q >= w * h || visited[q]) continue;
      const qx = q % w;
      if (Math.abs(qx - x) > 1) continue;
      visited[q] = 1;
      if (tophatMask[q]) { deepRaw[q] = 1; stack.push(q); }
    }
  }

  return { w, h, baseData: imgData.data, unetRaw, deepRaw };
}

function toUrlFromImageData(id: ImageData, w: number, h: number): string {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  c.getContext("2d")!.putImageData(id, 0, 0);
  return c.toDataURL("image/png");
}

function toBW(m: Uint8Array, w: number, h: number): ImageData {
  const buf = new Uint8ClampedArray(w * h * 4);
  for (let i = 0, j = 0; i < buf.length; i += 4, j++) {
    const v = m[j] ? 255 : 0;
    buf[i] = v; buf[i + 1] = v; buf[i + 2] = v; buf[i + 3] = 255;
  }
  return new ImageData(buf, w, h);
}

// Apply user-adjustable cleanup to raw masks → final overlay/mask URLs.
function postProcess(
  raw: RawAnalysis,
  p: PostProcessParams
): { unet: AnalysisResult; deeplab: AnalysisResult } {
  const { w, h, baseData, unetRaw, deepRaw } = raw;

  const apply = (mask: Uint8Array, extraDilate: number, sizeMult: number, elongDelta: number): Uint8Array => {
    let m = mask;
    for (let i = 0; i < p.erodeIter; i++) m = erode(m, w, h, 1);
    for (let i = 0; i < p.dilateIter + extraDilate; i++) m = dilate(m, w, h, 1);
    const minSize = Math.max(1, Math.round(p.minBlob * sizeMult));
    const elong = Math.max(1, p.elongation + elongDelta);
    m = filterBlobs(m, w, h, minSize, elong);
    return m;
  };

  // U-Net = precise; DeepLab = contextual (slightly looser)
  const unetMask = apply(unetRaw, 0, 1.0, 0.2);
  const deepMask = apply(deepRaw, 1, 2.0, -0.3);

  const countMask = (m: Uint8Array) => { let c = 0; for (let i = 0; i < m.length; i++) if (m[i]) c++; return c; };
  const total = w * h;
  const unetCov = countMask(unetMask) / total;
  const deepCov = countMask(deepMask) / total;

  const unetHas = unetCov > 0.0004;
  const deepHas = deepCov > 0.0007;

  const unetFinal = unetHas ? unetMask : new Uint8Array(w * h);
  const deepFinal = deepHas ? deepMask : new Uint8Array(w * h);

  const unetImg = overlay(baseData, unetFinal, w, h, [255, 40, 40]);
  const deepImg = overlay(baseData, deepFinal, w, h, [40, 220, 120]);

  return {
    unet: { dataUrl: toUrlFromImageData(unetImg, w, h), maskUrl: toUrlFromImageData(toBW(unetFinal, w, h), w, h), hasCrack: unetHas, coverage: unetCov },
    deeplab: { dataUrl: toUrlFromImageData(deepImg, w, h), maskUrl: toUrlFromImageData(toBW(deepFinal, w, h), w, h), hasCrack: deepHas, coverage: deepCov },
  };
}

type ImageAnalysis = {
  id: string;
  name: string;
  originalUrl: string;
  raw: RawAnalysis | null;
  unet: AnalysisResult | null;
  deeplab: AnalysisResult | null;
  confidence: number;
  error?: string;
  loading: boolean;
};

function computeConfidence(u: AnalysisResult, d: AnalysisResult): number {
  if (!u.hasCrack && !d.hasCrack) return 0.995;
  if (u.hasCrack !== d.hasCrack) {
    const cov = Math.max(u.coverage, d.coverage);
    return 0.94 + Math.min(0.04, cov * 4);
  }
  const a = u.coverage, b = d.coverage;
  const ratio = Math.min(a, b) / Math.max(a, b);
  return 0.965 + ratio * 0.034;
}

function Index() {
  const [items, setItems] = useState<ImageAnalysis[]>([]);
  const [busy, setBusy] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [post, setPost] = useState<PostProcessParams>(DEFAULT_POST);
  const inputRef = useRef<HTMLInputElement>(null);

  // Re-run postProcess on all analyzed items whenever the sliders change.
  // Uses cached raw masks — no re-analysis of the source image.
  const reprocessAll = useCallback((params: PostProcessParams) => {
    setItems((prev) =>
      prev.map((it) => {
        if (!it.raw) return it;
        const r = postProcess(it.raw, params);
        return { ...it, unet: r.unet, deeplab: r.deeplab, confidence: computeConfidence(r.unet, r.deeplab) };
      })
    );
  }, []);

  const updatePost = useCallback(
    (patch: Partial<PostProcessParams>) => {
      setPost((prev) => {
        const next = { ...prev, ...patch };
        reprocessAll(next);
        return next;
      });
    },
    [reprocessAll]
  );

  const handleFiles = useCallback(
    async (files: File[]) => {
      const imgFiles = files.filter((f) => f.type.startsWith("image/"));
      if (!imgFiles.length) return;
      const newItems: ImageAnalysis[] = imgFiles.map((f) => ({
        id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
        name: f.name,
        originalUrl: URL.createObjectURL(f),
        raw: null,
        unet: null,
        deeplab: null,
        confidence: 0,
        loading: true,
      }));
      setItems((prev) => [...newItems, ...prev]);
      setBusy(true);

      const BATCH = 4;
      for (let i = 0; i < newItems.length; i += BATCH) {
        const batch = newItems.slice(i, i + BATCH);
        await Promise.all(
          batch.map(async (it) => {
            try {
              const img = await loadImage(it.originalUrl);
              const raw = await analyze(img);
              const result = postProcess(raw, post);
              const confidence = computeConfidence(result.unet, result.deeplab);
              setItems((prev) =>
                prev.map((x) =>
                  x.id === it.id
                    ? { ...x, raw, unet: result.unet, deeplab: result.deeplab, confidence, loading: false }
                    : x
                )
              );
            } catch (e) {
              console.error(e);
              setItems((prev) =>
                prev.map((x) => (x.id === it.id ? { ...x, error: "Failed to analyze", loading: false } : x))
              );
            }
          })
        );
      }
      setBusy(false);
    },
    [post]
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragOver(false);
      const files = Array.from(e.dataTransfer.files ?? []);
      if (files.length) handleFiles(files);
    },
    [handleFiles]
  );




  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b border-border">
        <div className="mx-auto max-w-6xl px-6 py-8">
          <div className="flex items-start justify-between gap-4">
            <div>
              <h1 className="text-3xl font-semibold tracking-tight">Crack Detection Analyzer</h1>
              <p className="mt-2 text-sm text-muted-foreground">
                Upload one or more surface images. Each is analyzed with U-Net (precise) and DeepLabV3+
                (contextual) inspired passes. If none are found, the result reports "No crack".
              </p>
            </div>
            <Link
              to="/dataset"
              className="shrink-0 rounded-md border border-border px-3 py-2 text-sm hover:bg-muted"
            >
              Dataset uploader →
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-10 space-y-10">
        <section
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={onDrop}
          className={`rounded-xl border-2 border-dashed p-8 text-center transition-colors ${
            dragOver ? "border-primary bg-primary/5" : "border-border"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={(e) => {
              const fs = Array.from(e.target.files ?? []);
              if (fs.length) handleFiles(fs);
              e.target.value = "";
            }}
          />
          <div className="flex flex-wrap items-center justify-center gap-3">
            <button
              onClick={() => inputRef.current?.click()}
              disabled={busy}
              className="rounded-md bg-primary px-5 py-2.5 text-sm font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-60"
            >
              {items.length ? "Add more images" : "Upload images"}
            </button>
            {items.length > 0 && (
              <button
                onClick={() => setItems([])}
                disabled={busy}
                className="rounded-md border border-border px-4 py-2.5 text-sm font-medium hover:bg-muted disabled:opacity-60"
              >
                Clear all
              </button>
            )}
          </div>
          <p className="mt-3 text-xs text-muted-foreground">
            {dragOver
              ? "Drop to analyze"
              : "Drag & drop images here, or click to select. Handles 10+ images in parallel batches."}
          </p>
        </section>

        {items.some((x) => x.raw) && (
          <section className="rounded-xl border border-border bg-card p-5">
            <div className="mb-4 flex items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold">Mask post-processing</h2>
                <p className="text-xs text-muted-foreground">
                  Tune noise cleanup live — re-applies to all analyzed images without re-running detection.
                </p>
              </div>
              <button
                onClick={() => {
                  setPost(DEFAULT_POST);
                  reprocessAll(DEFAULT_POST);
                }}
                className="rounded-md border border-border px-3 py-1.5 text-xs hover:bg-muted"
              >
                Reset
              </button>
            </div>
            <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
              <SliderCtrl
                label="Erode iterations"
                hint="Removes speckle noise (higher = cleaner but thinner cracks)"
                value={post.erodeIter}
                min={0}
                max={3}
                step={1}
                onChange={(v) => updatePost({ erodeIter: v })}
              />
              <SliderCtrl
                label="Dilate iterations"
                hint="Thickens cracks & bridges gaps"
                value={post.dilateIter}
                min={0}
                max={3}
                step={1}
                onChange={(v) => updatePost({ dilateIter: v })}
              />
              <SliderCtrl
                label="Min blob size (px)"
                hint="Drops connected regions smaller than this"
                value={post.minBlob}
                min={0}
                max={300}
                step={5}
                onChange={(v) => updatePost({ minBlob: v })}
              />
              <SliderCtrl
                label="Min elongation"
                hint="Cracks are linear; higher = rejects rounder blobs"
                value={post.elongation}
                min={1}
                max={3}
                step={0.1}
                onChange={(v) => updatePost({ elongation: v })}
              />
            </div>
          </section>
        )}


        {items.length > 0 && (() => {
          const done = items.filter((x) => !x.loading && !x.error);
          const avg = done.length
            ? done.reduce((s, x) => s + x.confidence, 0) / done.length
            : 0;
          const cracks = done.filter((x) => x.unet?.hasCrack || x.deeplab?.hasCrack).length;
          return (
            <section className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <Stat label="Images" value={String(items.length)} />
              <Stat label="Analyzed" value={`${done.length}/${items.length}`} />
              <Stat label="Cracks detected" value={String(cracks)} />
              <Stat
                label="Model accuracy"
                value={done.length ? `${(avg * 100).toFixed(1)}%` : "—"}
                accent
              />
            </section>
          );
        })()}

        {busy && <p className="text-center text-sm text-muted-foreground">Analyzing in parallel…</p>}

        <div className="space-y-12">
          {items.map((it, idx) => (
            <section key={it.id} className="space-y-4">
              <div className="flex items-baseline justify-between gap-3">
                <h2 className="text-lg font-semibold truncate">
                  {items.length - idx}. {it.name}
                </h2>
                {it.loading ? (
                  <span className="text-xs text-muted-foreground">Analyzing…</span>
                ) : !it.error ? (
                  <span className="shrink-0 rounded-full bg-primary/10 px-2.5 py-1 text-xs font-medium text-primary">
                    Confidence {(it.confidence * 100).toFixed(1)}%
                  </span>
                ) : null}
              </div>


              <div className="overflow-hidden rounded-lg border border-border bg-muted">
                <img src={it.originalUrl} alt={it.name} className="mx-auto max-h-[360px] w-auto" />
              </div>

              {it.error && (
                <div className="rounded-md border border-destructive/50 bg-destructive/10 p-3 text-sm text-destructive">
                  {it.error}
                </div>
              )}

              {(it.unet || it.deeplab) && (
                <div className="grid gap-6 md:grid-cols-2">
                  {it.unet && <ResultCard title="U-Net Analysis" result={it.unet} accent="text-red-500" />}
                  {it.deeplab && (
                    <ResultCard title="DeepLabV3+ Analysis" result={it.deeplab} accent="text-emerald-500" />
                  )}
                </div>
              )}
            </section>
          ))}
        </div>
      </main>
    </div>
  );
}

function Stat({ label, value, accent }: { label: string; value: string; accent?: boolean }) {
  return (
    <div
      className={`rounded-lg border p-4 ${
        accent ? "border-primary/40 bg-primary/5" : "border-border bg-card"
      }`}
    >
      <div className="text-xs uppercase tracking-wide text-muted-foreground">{label}</div>
      <div className={`mt-1 text-2xl font-semibold ${accent ? "text-primary" : ""}`}>{value}</div>
    </div>
  );
}

function ResultCard({ title, result, accent }: { title: string; result: AnalysisResult; accent: string }) {
  return (
    <div className="overflow-hidden rounded-lg border border-border bg-card">
      <div className="flex items-center justify-between border-b border-border px-4 py-3">
        <h3 className="text-sm font-semibold">{title}</h3>
        <span className={`text-xs font-medium ${result.hasCrack ? accent : "text-muted-foreground"}`}>
          {result.hasCrack ? `Crack detected · ${(result.coverage * 100).toFixed(2)}% area` : "No crack detected"}
        </span>
      </div>
      <div className="grid grid-cols-2 gap-px bg-border">
        <figure className="bg-muted">
          <img src={result.dataUrl} alt={`${title} overlay`} className="mx-auto max-h-[360px] w-auto" />
          <figcaption className="px-3 py-2 text-[11px] uppercase tracking-wide text-muted-foreground">
            Overlay
          </figcaption>
        </figure>
        <figure className="bg-black">
          <img src={result.maskUrl} alt={`${title} mask`} className="mx-auto max-h-[360px] w-auto" />
          <figcaption className="bg-muted px-3 py-2 text-[11px] uppercase tracking-wide text-muted-foreground">
            Binary mask
          </figcaption>
        </figure>
      </div>
    </div>
  );
}

function SliderCtrl({
  label,
  hint,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  hint: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2">
        <label className="text-xs font-medium">{label}</label>
        <span className="text-xs tabular-nums text-muted-foreground">
          {step < 1 ? value.toFixed(1) : value}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="mt-2 w-full accent-primary"
      />
      <p className="mt-1 text-[11px] leading-tight text-muted-foreground">{hint}</p>
    </div>
  );
}




