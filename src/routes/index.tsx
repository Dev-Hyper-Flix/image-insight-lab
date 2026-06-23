import { createFileRoute } from "@tanstack/react-router";
import { useCallback, useRef, useState } from "react";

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
  dataUrl: string;
  hasCrack: boolean;
  coverage: number;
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
    let minX = w, maxX = 0, minY = h, maxY = 0;
    while (stack.length) {
      const p = stack.pop()!;
      if (visited[p] || !mask[p]) continue;
      visited[p] = 1;
      blob.push(p);
      const x = p % w, y = (p / w) | 0;
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (x > 0) stack.push(p - 1);
      if (x < w - 1) stack.push(p + 1);
      if (y > 0) stack.push(p - w);
      if (y < h - 1) stack.push(p + w);
      if (x > 0 && y > 0) stack.push(p - w - 1);
      if (x < w - 1 && y > 0) stack.push(p - w + 1);
      if (x > 0 && y < h - 1) stack.push(p + w - 1);
      if (x < w - 1 && y < h - 1) stack.push(p + w + 1);
    }
    let kill = blob.length < minSize;
    if (!kill) {
      // PCA on blob coords for elongation + orientation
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

      // Reject near-horizontal form-board / seam lines:
      // principal axis points along (sxx - l1, -sxy) basically; use atan2
      // angle of major axis (degrees from horizontal)
      const theta = Math.atan2(2 * sxy, sxx - syy) * 0.5; // radians
      const angDeg = Math.abs((theta * 180) / Math.PI);
      const horiz = Math.min(angDeg, 180 - angDeg); // 0 = horizontal
      const bbW = maxX - minX + 1;
      const bbH = maxY - minY + 1;
      // straightness: how thin the bbox is vs its long side
      const thinness = Math.min(bbW, bbH) / Math.max(bbW, bbH);
      // form-board seams: nearly horizontal, span large fraction of width, very thin
      if (!kill && horiz < 12 && bbW > w * 0.35 && thinness < 0.08) kill = true;
      // discard any blob whose bbox spans >60% of image width AND is mostly horizontal — stain bands
      if (!kill && horiz < 18 && bbW > w * 0.6) kill = true;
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

async function analyze(img: HTMLImageElement): Promise<{ unet: AnalysisResult; deeplab: AnalysisResult }> {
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

  // 1. Normalize lighting for cross-image consistency
  gray = normalize(gray);
  // mild denoise
  const smooth = gaussianBlur(gray, w, h, 1);

  // 2. Multi-scale black tophat — emphasises thin dark linear structures
  const th1 = blackTophat(smooth, w, h, 3);
  const th2 = blackTophat(smooth, w, h, 6);
  const tophat = new Float32Array(w * h);
  for (let i = 0; i < tophat.length; i++) tophat[i] = Math.max(th1[i], th2[i]);

  // 3. Edge confirmation via sobel
  const edges = sobel(smooth, w, h);

  // Dynamic thresholds based on image statistics (robust across images)
  const thNorm = normalize(tophat);
  const tophatThresh = Math.max(35, percentile(thNorm, 0.97));
  const edgeThresh = Math.max(25, percentile(edges, 0.92));

  // Tophat alone catches thin cracks; edge AND tophat = high-confidence core
  const tophatMask = new Uint8Array(w * h);
  const edgeMask = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (thNorm[i] > tophatThresh) tophatMask[i] = 1;
    if (edges[i] > edgeThresh) edgeMask[i] = 1;
  }

  // --- U-Net style: precise thin segmentation ---
  // High-confidence pixels = tophat AND edge, then keep only elongated blobs
  const core = new Uint8Array(w * h);
  for (let i = 0; i < core.length; i++) core[i] = tophatMask[i] & edgeMask[i] ? 1 : 0;
  let unetMask = dilate(core, w, h, 1);
  unetMask = filterBlobs(unetMask, w, h, 50, 3.0);

  // --- DeepLabV3+ style: contextual — grow from unet seeds into the broader tophat region ---
  // Region growing: any tophat pixel connected to a unet seed
  let deepMask: Uint8Array = new Uint8Array(w * h);
  const visited = new Uint8Array(w * h);
  const stack: number[] = [];
  for (let i = 0; i < unetMask.length; i++) if (unetMask[i]) { stack.push(i); visited[i] = 1; deepMask[i] = 1; }
  while (stack.length) {
    const p = stack.pop()!;
    const x = p % w, y = (p / w) | 0;
    const neigh = [p - 1, p + 1, p - w, p + w, p - w - 1, p - w + 1, p + w - 1, p + w + 1];
    for (let n = 0; n < 8; n++) {
      const q = neigh[n];
      if (q < 0 || q >= w * h || visited[q]) continue;
      // stay in image bounds for diagonal lookups
      const qx = q % w;
      if (Math.abs(qx - x) > 1) continue;
      visited[q] = 1;
      if (tophatMask[q]) { deepMask[q] = 1; stack.push(q); }
    }
  }
  deepMask = dilate(deepMask, w, h, 2);
  deepMask = erode(deepMask, w, h, 1);
  deepMask = filterBlobs(deepMask, w, h, 80, 2.4);

  const countMask = (m: Uint8Array) => {
    let c = 0;
    for (let i = 0; i < m.length; i++) if (m[i]) c++;
    return c;
  };
  const total = w * h;
  const unetCov = countMask(unetMask) / total;
  const deepCov = countMask(deepMask) / total;

  // crack threshold — require both meaningful area
  const unetHas = unetCov > 0.0015;
  const deepHas = deepCov > 0.0025;

  const unetImg = overlay(imgData.data, unetHas ? unetMask : new Uint8Array(w * h), w, h, [255, 40, 40]);
  const deepImg = overlay(imgData.data, deepHas ? deepMask : new Uint8Array(w * h), w, h, [40, 220, 120]);

  const toUrl = (id: ImageData) => {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d")!.putImageData(id, 0, 0);
    return c.toDataURL("image/png");
  };

  return {
    unet: { dataUrl: toUrl(unetImg), hasCrack: unetHas, coverage: unetCov },
    deeplab: { dataUrl: toUrl(deepImg), hasCrack: deepHas, coverage: deepCov },
  };
}

type ImageAnalysis = {
  id: string;
  name: string;
  originalUrl: string;
  unet: AnalysisResult | null;
  deeplab: AnalysisResult | null;
  error?: string;
  loading: boolean;
};

type DatasetLabel = "crack" | "no-crack";
type DatasetItem = {
  id: string;
  name: string;
  url: string;
  label: DatasetLabel;
  predicted?: DatasetLabel;
  unetCov?: number;
  deepCov?: number;
  evaluating?: boolean;
};

function Index() {
  const [items, setItems] = useState<ImageAnalysis[]>([]);
  const [busy, setBusy] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  // Dataset state
  const [dataset, setDataset] = useState<DatasetItem[]>([]);
  const [datasetLabel, setDatasetLabel] = useState<DatasetLabel>("crack");
  const [datasetBusy, setDatasetBusy] = useState(false);
  const datasetInputRef = useRef<HTMLInputElement>(null);

  const handleFiles = useCallback(async (files: File[]) => {
    if (!files.length) return;
    const newItems: ImageAnalysis[] = files.map((f) => ({
      id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
      name: f.name,
      originalUrl: URL.createObjectURL(f),
      unet: null,
      deeplab: null,
      loading: true,
    }));
    setItems((prev) => [...newItems, ...prev]);
    setBusy(true);

    for (let i = 0; i < newItems.length; i++) {
      const it = newItems[i];
      try {
        const img = await loadImage(it.originalUrl);
        const result = await analyze(img);
        setItems((prev) =>
          prev.map((x) =>
            x.id === it.id ? { ...x, unet: result.unet, deeplab: result.deeplab, loading: false } : x
          )
        );
      } catch (e) {
        console.error(e);
        setItems((prev) =>
          prev.map((x) => (x.id === it.id ? { ...x, error: "Failed to analyze", loading: false } : x))
        );
      }
    }
    setBusy(false);
  }, []);

  const addDatasetFiles = useCallback((files: File[], label: DatasetLabel) => {
    if (!files.length) return;
    const newItems: DatasetItem[] = files.map((f) => ({
      id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
      name: f.name,
      url: URL.createObjectURL(f),
      label,
    }));
    setDataset((prev) => [...newItems, ...prev]);
  }, []);

  const evaluateDataset = useCallback(async () => {
    if (!dataset.length) return;
    setDatasetBusy(true);
    // Mark all as evaluating
    setDataset((prev) => prev.map((d) => ({ ...d, evaluating: true, predicted: undefined })));
    for (const d of dataset) {
      try {
        const img = await loadImage(d.url);
        const result = await analyze(img);
        const predicted: DatasetLabel = result.unet.hasCrack || result.deeplab.hasCrack ? "crack" : "no-crack";
        setDataset((prev) =>
          prev.map((x) =>
            x.id === d.id
              ? { ...x, evaluating: false, predicted, unetCov: result.unet.coverage, deepCov: result.deeplab.coverage }
              : x
          )
        );
      } catch {
        setDataset((prev) => prev.map((x) => (x.id === d.id ? { ...x, evaluating: false } : x)));
      }
    }
    setDatasetBusy(false);
  }, [dataset]);

  const crackCount = dataset.filter((d) => d.label === "crack").length;
  const noCrackCount = dataset.length - crackCount;
  const evaluated = dataset.filter((d) => d.predicted);
  const correct = evaluated.filter((d) => d.predicted === d.label).length;
  const accuracy = evaluated.length ? (correct / evaluated.length) * 100 : null;

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b border-border">
        <div className="mx-auto max-w-6xl px-6 py-8">
          <h1 className="text-3xl font-semibold tracking-tight">Crack Detection Analyzer</h1>
          <p className="mt-2 text-sm text-muted-foreground">
            Upload one or more surface images. Each is analyzed with U-Net (precise) and DeepLabV3+
            (contextual) inspired passes. If none are found, the result reports "No crack".
          </p>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-10 space-y-12">
        {/* ---------- Dataset uploader ---------- */}
        <section className="rounded-xl border border-border bg-card p-6 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="text-xl font-semibold">Dataset</h2>
              <p className="text-sm text-muted-foreground">
                Bulk-upload labeled images, manage labels, and evaluate detector accuracy.
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs text-muted-foreground">
              <span className="rounded-full bg-red-500/10 px-2 py-1 text-red-500 font-medium">
                crack: {crackCount}
              </span>
              <span className="rounded-full bg-emerald-500/10 px-2 py-1 text-emerald-500 font-medium">
                no-crack: {noCrackCount}
              </span>
              {accuracy !== null && (
                <span className="rounded-full bg-primary/10 px-2 py-1 text-primary font-medium">
                  accuracy: {accuracy.toFixed(1)}% ({correct}/{evaluated.length})
                </span>
              )}
            </div>
          </div>

          <input
            ref={datasetInputRef}
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={(e) => {
              const fs = Array.from(e.target.files ?? []);
              if (fs.length) addDatasetFiles(fs, datasetLabel);
              e.target.value = "";
            }}
          />

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex rounded-md border border-border overflow-hidden text-sm">
              <button
                onClick={() => setDatasetLabel("crack")}
                className={`px-3 py-1.5 ${datasetLabel === "crack" ? "bg-red-500 text-white" : "bg-transparent hover:bg-muted"}`}
              >
                Crack
              </button>
              <button
                onClick={() => setDatasetLabel("no-crack")}
                className={`px-3 py-1.5 ${datasetLabel === "no-crack" ? "bg-emerald-500 text-white" : "bg-transparent hover:bg-muted"}`}
              >
                No-crack
              </button>
            </div>
            <button
              onClick={() => datasetInputRef.current?.click()}
              disabled={datasetBusy}
              className="rounded-md bg-primary px-4 py-1.5 text-sm font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-60"
            >
              Upload as “{datasetLabel}”
            </button>
            <button
              onClick={evaluateDataset}
              disabled={datasetBusy || !dataset.length}
              className="rounded-md border border-border px-4 py-1.5 text-sm font-medium hover:bg-muted disabled:opacity-60"
            >
              {datasetBusy ? "Evaluating…" : "Evaluate dataset"}
            </button>
            {dataset.length > 0 && (
              <button
                onClick={() => setDataset([])}
                disabled={datasetBusy}
                className="rounded-md border border-border px-4 py-1.5 text-sm font-medium hover:bg-muted disabled:opacity-60"
              >
                Clear dataset
              </button>
            )}
          </div>

          {dataset.length === 0 ? (
            <p className="text-xs text-muted-foreground">
              No dataset items yet. Pick a label, then upload one or more images.
            </p>
          ) : (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
              {dataset.map((d) => {
                const isCorrect = d.predicted && d.predicted === d.label;
                const isWrong = d.predicted && d.predicted !== d.label;
                return (
                  <div
                    key={d.id}
                    className={`group relative overflow-hidden rounded-md border ${
                      isWrong ? "border-destructive" : isCorrect ? "border-emerald-500/60" : "border-border"
                    } bg-muted`}
                  >
                    <img src={d.url} alt={d.name} className="aspect-square w-full object-cover" />
                    <div className="absolute inset-x-0 top-0 flex justify-between p-1.5 text-[10px]">
                      <span
                        className={`rounded px-1.5 py-0.5 font-medium text-white ${
                          d.label === "crack" ? "bg-red-500/90" : "bg-emerald-500/90"
                        }`}
                      >
                        {d.label}
                      </span>
                      {d.predicted && (
                        <span
                          className={`rounded px-1.5 py-0.5 font-medium text-white ${
                            d.predicted === "crack" ? "bg-red-500/70" : "bg-emerald-500/70"
                          }`}
                          title={`U-Net cov ${(d.unetCov ?? 0).toFixed(4)} · DeepLab cov ${(d.deepCov ?? 0).toFixed(4)}`}
                        >
                          → {d.predicted}
                        </span>
                      )}
                    </div>
                    <div className="absolute inset-x-0 bottom-0 flex gap-1 bg-black/60 p-1 opacity-0 transition-opacity group-hover:opacity-100">
                      <button
                        onClick={() =>
                          setDataset((prev) =>
                            prev.map((x) =>
                              x.id === d.id
                                ? { ...x, label: x.label === "crack" ? "no-crack" : "crack", predicted: undefined }
                                : x
                            )
                          )
                        }
                        className="flex-1 rounded bg-white/10 px-1.5 py-0.5 text-[10px] text-white hover:bg-white/20"
                      >
                        Flip
                      </button>
                      <button
                        onClick={() => setDataset((prev) => prev.filter((x) => x.id !== d.id))}
                        className="flex-1 rounded bg-white/10 px-1.5 py-0.5 text-[10px] text-white hover:bg-white/20"
                      >
                        Delete
                      </button>
                    </div>
                    {d.evaluating && (
                      <div className="absolute inset-0 flex items-center justify-center bg-black/40 text-[10px] text-white">
                        analyzing…
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* ---------- Single / batch analyzer ---------- */}
        <section className="rounded-xl border border-dashed border-border p-8 text-center">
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
              {items.length ? "Add more images" : "Upload images to analyze"}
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
            Select multiple PNG or JPG files. Processed locally in your browser.
          </p>
        </section>

        {busy && <p className="text-center text-sm text-muted-foreground">Analyzing…</p>}

        <div className="space-y-12">
          {items.map((it, idx) => (
            <section key={it.id} className="space-y-4">
              <div className="flex items-baseline justify-between">
                <h2 className="text-lg font-semibold truncate">
                  {items.length - idx}. {it.name}
                </h2>
                {it.loading && <span className="text-xs text-muted-foreground">Analyzing…</span>}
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

function ResultCard({ title, result, accent }: { title: string; result: AnalysisResult; accent: string }) {
  return (
    <div className="overflow-hidden rounded-lg border border-border bg-card">
      <div className="flex items-center justify-between border-b border-border px-4 py-3">
        <h3 className="text-sm font-semibold">{title}</h3>
        <span className={`text-xs font-medium ${result.hasCrack ? accent : "text-muted-foreground"}`}>
          {result.hasCrack ? `Crack detected · ${(result.coverage * 100).toFixed(2)}% area` : "No crack detected"}
        </span>
      </div>
      <div className="bg-muted">
        <img src={result.dataUrl} alt={title} className="mx-auto max-h-[420px] w-auto" />
      </div>
    </div>
  );
}
