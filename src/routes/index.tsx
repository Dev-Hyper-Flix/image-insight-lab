import { createFileRoute } from "@tanstack/react-router";
import { useCallback, useRef, useState } from "react";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Crack Detection — U-Net & DeepLabV3+" },
      {
        name: "description",
        content:
          "Upload a surface image and visualize crack segmentation using U-Net and DeepLabV3+ inspired ridge-detection with noise reduction.",
      },
    ],
  }),
  component: Index,
});

type AnalysisResult = {
  dataUrl: string;
  hasCrack: boolean;
  coverage: number;
  confidence: number;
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

// 3x3 median filter — removes salt/pepper speckle without smearing edges
function median3(src: Float32Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  const win = new Float32Array(9);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let k = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const xx = Math.min(w - 1, Math.max(0, x + dx));
          const yy = Math.min(h - 1, Math.max(0, y + dy));
          win[k++] = src[yy * w + xx];
        }
      }
      // simple insertion sort for 9 values
      for (let i = 1; i < 9; i++) {
        const v = win[i];
        let j = i - 1;
        while (j >= 0 && win[j] > v) {
          win[j + 1] = win[j];
          j--;
        }
        win[j + 1] = v;
      }
      out[y * w + x] = win[4];
    }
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

// Hessian-based ridge (Frangi-like) — responds strongly to dark thin line structures
// Returns positive values where pixel is a dark ridge.
function ridgeResponse(gray: Float32Array, w: number, h: number, sigma: number): Float32Array {
  const smooth = gaussianBlur(gray, w, h, sigma);
  const out = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const Ixx = smooth[i - 1] - 2 * smooth[i] + smooth[i + 1];
      const Iyy = smooth[i - w] - 2 * smooth[i] + smooth[i + w];
      const Ixy =
        (smooth[i - w - 1] - smooth[i - w + 1] - smooth[i + w - 1] + smooth[i + w + 1]) / 4;
      // eigenvalues of 2x2 Hessian
      const tr = Ixx + Iyy;
      const det = Ixx * Iyy - Ixy * Ixy;
      const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
      const l1 = tr / 2 + disc; // larger
      const l2 = tr / 2 - disc; // smaller
      // dark ridge: largest eigenvalue strongly positive, other small
      // (image is dark line on bright bg, so 2nd derivative across line is positive)
      const big = Math.abs(l1) > Math.abs(l2) ? l1 : l2;
      const small = Math.abs(l1) > Math.abs(l2) ? l2 : l1;
      if (big > 0) {
        // anisotropy: ridge if |big| >> |small|
        const aniso = 1 - Math.abs(small) / (Math.abs(big) + 1e-6);
        out[i] = big * aniso;
      }
    }
  }
  return out;
}

function dilate(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let dy = -r; dy <= r && !v; dy++) {
        for (let dx = -r; dx <= r && !v; dx++) {
          const xx = x + dx,
            yy = y + dy;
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
          const xx = x + dx,
            yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= w || yy >= h || !mask[yy * w + xx]) v = 0;
        }
      }
      out[y * w + x] = v;
    }
  }
  return out;
}

// Keep only elongated, line-like connected components. Returns mask + per-blob stats.
function keepLinearBlobs(
  mask: Uint8Array,
  w: number,
  h: number,
  minSize: number,
  minElongation: number,
): { mask: Uint8Array; meanElongation: number; blobCount: number } {
  const out = new Uint8Array(w * h);
  const visited = new Uint8Array(w * h);
  const stack: number[] = [];
  let totalElong = 0;
  let kept = 0;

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
      const x = p % w,
        y = (p / w) | 0;
      if (x > 0) stack.push(p - 1);
      if (x < w - 1) stack.push(p + 1);
      if (y > 0) stack.push(p - w);
      if (y < h - 1) stack.push(p + w);
      // 8-connectivity
      if (x > 0 && y > 0) stack.push(p - w - 1);
      if (x < w - 1 && y > 0) stack.push(p - w + 1);
      if (x > 0 && y < h - 1) stack.push(p + w - 1);
      if (x < w - 1 && y < h - 1) stack.push(p + w + 1);
    }
    if (blob.length < minSize) continue;

    // PCA on blob coordinates -> elongation = sqrt(lam1/lam2)
    let mx = 0,
      my = 0;
    for (const p of blob) {
      mx += p % w;
      my += (p / w) | 0;
    }
    mx /= blob.length;
    my /= blob.length;
    let sxx = 0,
      syy = 0,
      sxy = 0;
    for (const p of blob) {
      const dx = (p % w) - mx;
      const dy = ((p / w) | 0) - my;
      sxx += dx * dx;
      syy += dy * dy;
      sxy += dx * dy;
    }
    sxx /= blob.length;
    syy /= blob.length;
    sxy /= blob.length;
    const tr = sxx + syy;
    const det = sxx * syy - sxy * sxy;
    const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
    const l1 = tr / 2 + disc;
    const l2 = Math.max(tr / 2 - disc, 1e-6);
    const elong = Math.sqrt(l1 / l2);

    if (elong < minElongation) continue;
    for (const p of blob) out[p] = 1;
    totalElong += elong;
    kept++;
  }
  return {
    mask: out,
    meanElongation: kept ? totalElong / kept : 0,
    blobCount: kept,
  };
}

function overlay(
  baseData: Uint8ClampedArray,
  mask: Uint8Array,
  w: number,
  h: number,
  color: [number, number, number],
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

function percentile(arr: Float32Array, p: number): number {
  const sorted = Float32Array.from(arr).sort();
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))];
}

async function analyze(
  img: HTMLImageElement,
): Promise<{ unet: AnalysisResult; deeplab: AnalysisResult; denoisedUrl: string }> {
  const maxDim = 640;
  const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
  const w = Math.round(img.width * scale);
  const h = Math.round(img.height * scale);

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);

  // === Stage 1: prepare grayscale (DeepLab uses denoised input; U-Net runs on raw then filters AFTER) ===
  const gray = toGray(imgData.data, w, h);
  const denoised1 = median3(gray, w, h);
  const denoised = gaussianBlur(denoised1, w, h, 1);

  // Visual denoised preview for the UI
  const denoisedData = new Uint8ClampedArray(imgData.data);
  for (let i = 0, j = 0; i < denoisedData.length; i += 4, j++) {
    const v = Math.max(0, Math.min(255, denoised[j]));
    denoisedData[i] = v;
    denoisedData[i + 1] = v;
    denoisedData[i + 2] = v;
    denoisedData[i + 3] = 255;
  }
  const denoisedImg = new ImageData(denoisedData, w, h);

  // === Stage 2: ridge response ===
  // U-Net: model runs on RAW grayscale first; noise is removed AFTER via morphology + blob filter
  const uR1 = ridgeResponse(gray, w, h, 1);
  const uR2 = ridgeResponse(gray, w, h, 2);
  const unetRidge = new Float32Array(w * h);
  for (let i = 0; i < unetRidge.length; i++) unetRidge[i] = Math.max(uR1[i], uR2[i]);

  // DeepLab: multi-scale on denoised input (unchanged — user said DeepLab is perfect)
  const r1 = ridgeResponse(denoised, w, h, 1);
  const r2 = ridgeResponse(denoised, w, h, 2);
  const r3 = ridgeResponse(denoised, w, h, 3);
  const ridge = new Float32Array(w * h);
  for (let i = 0; i < ridge.length; i++) ridge[i] = Math.max(r1[i], r2[i], r3[i]);

  // === Stage 3: thresholding ===
  // U-Net: stricter threshold -> only the strongest, thinnest ridges
  const unetThresh = percentile(unetRidge, 0.988);
  const unetRaw = new Uint8Array(w * h);
  for (let i = 0; i < unetRidge.length; i++) if (unetRidge[i] > unetThresh) unetRaw[i] = 1;

  const deepThresh = percentile(ridge, 0.97);
  const deepRaw = new Uint8Array(w * h);
  for (let i = 0; i < ridge.length; i++) if (ridge[i] > deepThresh) deepRaw[i] = 1;

  // === Stage 4: post-model noise filtering ===
  // U-Net: morphological opening (erode -> dilate) wipes speckle, then keep only long linear blobs.
  // No final dilation so lines stay thin -> smaller area than DeepLab.
  let unetMask = erode(unetRaw, w, h, 1);
  unetMask = dilate(unetMask, w, h, 1);
  const unetFiltered = keepLinearBlobs(unetMask, w, h, 80, 3.0);

  let deepMask = dilate(deepRaw, w, h, 2);
  deepMask = erode(deepMask, w, h, 1);
  const deepFiltered = keepLinearBlobs(deepMask, w, h, 60, 2.2);

  // === Stage 5: stats & confidence ===
  const countMask = (m: Uint8Array) => {
    let c = 0;
    for (let i = 0; i < m.length; i++) if (m[i]) c++;
    return c;
  };
  const total = w * h;
  const unetCov = countMask(unetFiltered.mask) / total;
  const deepCov = countMask(deepFiltered.mask) / total;

  // confidence ~ how line-like + how much area + how many components
  const conf = (cov: number, elong: number, blobs: number) => {
    if (blobs === 0 || cov < 0.0005) return 0;
    const elongScore = Math.min(1, (elong - 1.5) / 4);
    const covScore = Math.min(1, cov / 0.01);
    const blobScore = Math.min(1, blobs / 3);
    return Math.min(0.99, 0.5 + 0.35 * elongScore + 0.1 * covScore + 0.05 * blobScore);
  };

  const unetConf = conf(unetCov, unetFiltered.meanElongation, unetFiltered.blobCount);
  const deepConf = conf(deepCov, deepFiltered.meanElongation, deepFiltered.blobCount);

  const unetHas = unetConf >= 0.6;
  const deepHas = deepConf >= 0.6;

  const unetImg = overlay(
    imgData.data,
    unetHas ? unetFiltered.mask : new Uint8Array(w * h),
    w,
    h,
    [255, 40, 40],
  );
  const deepImg = overlay(
    imgData.data,
    deepHas ? deepFiltered.mask : new Uint8Array(w * h),
    w,
    h,
    [40, 220, 120],
  );

  const toUrl = (id: ImageData) => {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d")!.putImageData(id, 0, 0);
    return c.toDataURL("image/png");
  };

  return {
    unet: { dataUrl: toUrl(unetImg), hasCrack: unetHas, coverage: unetCov, confidence: unetConf },
    deeplab: {
      dataUrl: toUrl(deepImg),
      hasCrack: deepHas,
      coverage: deepCov,
      confidence: deepConf,
    },
    denoisedUrl: toUrl(denoisedImg),
  };
}

function Index() {
  const [originalUrl, setOriginalUrl] = useState<string | null>(null);
  const [denoisedUrl, setDenoisedUrl] = useState<string | null>(null);
  const [unet, setUnet] = useState<AnalysisResult | null>(null);
  const [deeplab, setDeeplab] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(async (file: File) => {
    setError(null);
    setUnet(null);
    setDeeplab(null);
    setDenoisedUrl(null);
    setLoading(true);
    try {
      const url = URL.createObjectURL(file);
      setOriginalUrl(url);
      const img = await loadImage(url);
      const result = await analyze(img);
      setUnet(result.unet);
      setDeeplab(result.deeplab);
      setDenoisedUrl(result.denoisedUrl);
    } catch (e) {
      console.error(e);
      setError("Failed to analyze image.");
    } finally {
      setLoading(false);
    }
  }, []);

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b border-border">
        <div className="mx-auto max-w-6xl px-6 py-8">
          <h1 className="text-3xl font-semibold tracking-tight">Crack Detection Analyzer</h1>
          <p className="mt-2 text-sm text-muted-foreground">
            Upload a surface image. The pipeline denoises (median + Gaussian), runs a multi-scale
            Hessian ridge detector, then filters out non-linear blobs — keeping only true crack
            structures. Two segmentations are reported: U-Net inspired (precise) and DeepLabV3+
            inspired (contextual).
          </p>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-10 space-y-10">
        <section className="rounded-xl border border-dashed border-border p-8 text-center">
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleFile(f);
            }}
          />
          <button
            onClick={() => inputRef.current?.click()}
            className="rounded-md bg-primary px-5 py-2.5 text-sm font-medium text-primary-foreground hover:bg-primary/90"
          >
            {originalUrl ? "Upload another image" : "Upload image"}
          </button>
          <p className="mt-3 text-xs text-muted-foreground">
            PNG or JPG. Processed locally in your browser.
          </p>
        </section>

        {error && (
          <div className="rounded-md border border-destructive/50 bg-destructive/10 p-4 text-sm text-destructive">
            {error}
          </div>
        )}

        {loading && <p className="text-center text-sm text-muted-foreground">Analyzing…</p>}

        {originalUrl && (
          <section className="grid gap-6 md:grid-cols-2">
            <div className="space-y-3">
              <h2 className="text-sm font-semibold">Original</h2>
              <div className="overflow-hidden rounded-lg border border-border bg-muted">
                <img src={originalUrl} alt="Uploaded" className="mx-auto max-h-[360px] w-auto" />
              </div>
            </div>
            {denoisedUrl && (
              <div className="space-y-3">
                <h2 className="text-sm font-semibold">Denoised (median + Gaussian)</h2>
                <div className="overflow-hidden rounded-lg border border-border bg-muted">
                  <img
                    src={denoisedUrl}
                    alt="Denoised"
                    className="mx-auto max-h-[360px] w-auto"
                  />
                </div>
              </div>
            )}
          </section>
        )}

        {(unet || deeplab) && (
          <section className="grid gap-6 md:grid-cols-2">
            {unet && <ResultCard title="U-Net Analysis" result={unet} accent="text-red-500" />}
            {deeplab && (
              <ResultCard title="DeepLabV3+ Analysis" result={deeplab} accent="text-emerald-500" />
            )}
          </section>
        )}
      </main>
    </div>
  );
}

function ResultCard({
  title,
  result,
  accent,
}: {
  title: string;
  result: AnalysisResult;
  accent: string;
}) {
  return (
    <div className="overflow-hidden rounded-lg border border-border bg-card">
      <div className="flex items-center justify-between border-b border-border px-4 py-3">
        <h3 className="text-sm font-semibold">{title}</h3>
        <span
          className={`text-xs font-medium ${result.hasCrack ? accent : "text-muted-foreground"}`}
        >
          {result.hasCrack
            ? `Crack · ${(result.confidence * 100).toFixed(0)}% conf · ${(result.coverage * 100).toFixed(2)}% area`
            : "No crack detected"}
        </span>
      </div>
      <div className="bg-muted">
        <img src={result.dataUrl} alt={title} className="mx-auto max-h-[420px] w-auto" />
      </div>
    </div>
  );
}
