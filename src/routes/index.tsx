import { createFileRoute } from "@tanstack/react-router";
import { useCallback, useRef, useState } from "react";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Crack Detection — U-Net & DeepLabV3+" },
      {
        name: "description",
        content:
          "Upload a surface image and visualize crack segmentation using U-Net and DeepLabV3+ inspired algorithms.",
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

function adaptiveDarkMask(
  gray: Float32Array,
  w: number,
  h: number,
  window: number,
  bias: number,
): Uint8Array {
  const blurred = gaussianBlur(gray, w, h, window);
  const mask = new Uint8Array(w * h);
  for (let i = 0; i < gray.length; i++) {
    if (blurred[i] - gray[i] > bias) mask[i] = 1;
  }
  return mask;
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

// Frangi vesselness at a single scale. Hessian eigen-analysis flags pixels
// where one eigenvalue is large+positive (dark ridge) and the other ~0.
function frangiScale(gray: Float32Array, w: number, h: number, sigma: number): Float32Array {
  const radius = Math.max(1, Math.round(sigma * 3));
  const blurred = gaussianBlur(gray, w, h, radius);
  const s2 = sigma * sigma;
  const out = new Float32Array(w * h);
  const beta = 0.5;
  const c = 15;

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const Lxx = blurred[i - 1] - 2 * blurred[i] + blurred[i + 1];
      const Lyy = blurred[i - w] - 2 * blurred[i] + blurred[i + w];
      const Lxy =
        (blurred[i - w - 1] + blurred[i + w + 1] -
          blurred[i - w + 1] - blurred[i + w - 1]) / 4;

      const hxx = s2 * Lxx, hyy = s2 * Lyy, hxy = s2 * Lxy;
      const tr = hxx + hyy;
      const det = hxx * hyy - hxy * hxy;
      const disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
      let l1 = tr / 2 - disc;
      let l2 = tr / 2 + disc;
      if (Math.abs(l1) > Math.abs(l2)) { const t = l1; l1 = l2; l2 = t; }

      // Dark ridge → larger-magnitude eigenvalue positive
      if (l2 <= 0) { out[i] = 0; continue; }
      const Rb = l1 / l2;
      const S = Math.sqrt(l1 * l1 + l2 * l2);
      out[i] =
        Math.exp(-(Rb * Rb) / (2 * beta * beta)) *
        (1 - Math.exp(-(S * S) / (2 * c * c)));
    }
  }
  return out;
}

function frangiMultiscale(gray: Float32Array, w: number, h: number, scales: number[]): Float32Array {
  const out = new Float32Array(w * h);
  for (const s of scales) {
    const v = frangiScale(gray, w, h, s);
    for (let i = 0; i < out.length; i++) if (v[i] > out[i]) out[i] = v[i];
  }
  return out;
}

// Hysteresis threshold: keep strong pixels + weak pixels connected to them.
function hysteresis(v: Float32Array, w: number, h: number, high: number, low: number): Uint8Array {
  const out = new Uint8Array(w * h);
  const stack: number[] = [];
  for (let i = 0; i < v.length; i++) if (v[i] >= high) { out[i] = 1; stack.push(i); }
  while (stack.length) {
    const p = stack.pop()!;
    const x = p % w, y = (p / w) | 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
        const q = yy * w + xx;
        if (!out[q] && v[q] >= low) { out[q] = 1; stack.push(q); }
      }
    }
  }
  return out;
}


// Keep only elongated, crack-like blobs. Uses PCA eigenvalues to compute
// elongation = sqrt(lambda1/lambda2). Compact blobs (noise, texture) drop out.
function filterCrackLikeBlobs(
  mask: Uint8Array,
  w: number,
  h: number,
  minSize: number,
  minElongation: number,
): { mask: Uint8Array; totalPixels: number; bestElongation: number } {
  const out = new Uint8Array(mask.length);
  const visited = new Uint8Array(w * h);
  const stack: number[] = [];
  let totalPixels = 0;
  let bestElongation = 0;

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
    }
    if (blob.length < minSize) continue;

    // PCA for elongation
    let sx = 0, sy = 0;
    for (const p of blob) { sx += p % w; sy += (p / w) | 0; }
    const mx = sx / blob.length, my = sy / blob.length;
    let cxx = 0, cyy = 0, cxy = 0;
    for (const p of blob) {
      const x = (p % w) - mx;
      const y = ((p / w) | 0) - my;
      cxx += x * x; cyy += y * y; cxy += x * y;
    }
    cxx /= blob.length; cyy /= blob.length; cxy /= blob.length;
    const tr = cxx + cyy;
    const det = cxx * cyy - cxy * cxy;
    const disc = Math.max(0, tr * tr / 4 - det);
    const l1 = tr / 2 + Math.sqrt(disc);
    const l2 = Math.max(tr / 2 - Math.sqrt(disc), 0.0001);
    const elong = Math.sqrt(l1 / l2);

    if (elong < minElongation) continue;
    if (elong > bestElongation) bestElongation = elong;
    for (const p of blob) out[p] = 1;
    totalPixels += blob.length;
  }
  return { mask: out, totalPixels, bestElongation };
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

async function analyze(
  img: HTMLImageElement,
): Promise<{ unet: AnalysisResult; deeplab: AnalysisResult }> {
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
  const gray = toGray(imgData.data, w, h);

  // Stricter dark mask: larger window, higher bias → only clearly darker pixels.
  const darkMask = adaptiveDarkMask(gray, w, h, 9, 18);

  const blurred = gaussianBlur(gray, w, h, 1);
  const edges = sobel(blurred, w, h);
  // Higher percentile = stricter edge threshold
  const sorted = Float32Array.from(edges).sort();
  const edgeThresh = sorted[Math.floor(sorted.length * 0.97)] || 40;
  const edgeMask = new Uint8Array(w * h);
  for (let i = 0; i < edges.length; i++) if (edges[i] > edgeThresh) edgeMask[i] = 1;

  // Require BOTH dark and strong edge → suppresses random texture / shading
  const combined = new Uint8Array(w * h);
  for (let i = 0; i < combined.length; i++) combined[i] = darkMask[i] & edgeMask[i] ? 1 : 0;

  // U-Net: thin, elongation-filtered
  const unetSeed = dilate(combined, w, h, 1);
  const unetFiltered = filterCrackLikeBlobs(unetSeed, w, h, 40, 3.0);

  // DeepLabV3+: slightly broader context, same elongation gate
  const deepSeed = erode(dilate(unetFiltered.mask, w, h, 2), w, h, 1);
  const deepFiltered = filterCrackLikeBlobs(deepSeed, w, h, 60, 2.5);

  const total = w * h;
  const unetCov = unetFiltered.totalPixels / total;
  const deepCov = deepFiltered.totalPixels / total;

  // Decision = enough coverage AND at least one strongly elongated structure
  const unetHas = unetCov > 0.0012 && unetFiltered.bestElongation > 3.5;
  const deepHas = deepCov > 0.0018 && deepFiltered.bestElongation > 3.0;

  const unetMask = unetHas ? unetFiltered.mask : new Uint8Array(w * h);
  const deepMask = deepHas ? deepFiltered.mask : new Uint8Array(w * h);

  const unetImg = overlay(imgData.data, unetMask, w, h, [255, 56, 56]);
  const deepImg = overlay(imgData.data, deepMask, w, h, [56, 220, 130]);

  const toUrl = (id: ImageData) => {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d")!.putImageData(id, 0, 0);
    return c.toDataURL("image/png");
  };

  return {
    unet: {
      dataUrl: toUrl(unetImg),
      hasCrack: unetHas,
      coverage: unetCov,
      confidence: Math.min(1, unetFiltered.bestElongation / 8),
    },
    deeplab: {
      dataUrl: toUrl(deepImg),
      hasCrack: deepHas,
      coverage: deepCov,
      confidence: Math.min(1, deepFiltered.bestElongation / 8),
    },
  };
}

function Index() {
  const [originalUrl, setOriginalUrl] = useState<string | null>(null);
  const [unet, setUnet] = useState<AnalysisResult | null>(null);
  const [deeplab, setDeeplab] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(async (file: File) => {
    setError(null);
    setUnet(null);
    setDeeplab(null);
    setLoading(true);
    try {
      const url = URL.createObjectURL(file);
      setOriginalUrl(url);
      const img = await loadImage(url);
      const result = await analyze(img);
      setUnet(result.unet);
      setDeeplab(result.deeplab);
    } catch (e) {
      console.error(e);
      setError("Failed to analyze image.");
    } finally {
      setLoading(false);
    }
  }, []);

  return (
    <div className="min-h-screen bg-background text-foreground">
      {/* Hero */}
      <header className="relative overflow-hidden border-b border-border">
        <div
          className="absolute inset-0 -z-10 opacity-60"
          style={{
            background:
              "radial-gradient(800px 400px at 20% 0%, hsl(var(--primary) / 0.18), transparent 60%), radial-gradient(600px 300px at 80% 20%, hsl(var(--primary) / 0.10), transparent 60%)",
          }}
        />
        <div className="mx-auto max-w-6xl px-6 py-14">
          <span className="inline-flex items-center rounded-full border border-border bg-card/60 px-3 py-1 text-xs font-medium text-muted-foreground backdrop-blur">
            Surface inspection · Browser-side
          </span>
          <h1 className="mt-4 text-4xl font-semibold tracking-tight sm:text-5xl">
            Crack Detection Analyzer
          </h1>
          <p className="mt-4 max-w-2xl text-base text-muted-foreground">
            Upload a surface photo. Two segmentation passes — <strong className="text-foreground">U-Net</strong>-inspired
            (precise, thin) and <strong className="text-foreground">DeepLabV3+</strong>-inspired (contextual) — highlight
            cracks. Smooth surfaces correctly report <em>no crack</em>.
          </p>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-10 space-y-10">
        {/* Uploader */}
        <section
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            const f = e.dataTransfer.files?.[0];
            if (f) handleFile(f);
          }}
          className={`rounded-2xl border-2 border-dashed p-10 text-center transition-colors ${
            dragOver
              ? "border-primary bg-primary/5"
              : "border-border bg-card/40 hover:border-primary/60"
          }`}
        >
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
          <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-full bg-primary/10 text-primary">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 3v12" /><path d="m7 8 5-5 5 5" /><path d="M5 21h14" /></svg>
          </div>
          <p className="text-sm text-foreground">
            Drop an image here, or{" "}
            <button
              onClick={() => inputRef.current?.click()}
              className="font-medium text-primary underline-offset-4 hover:underline"
            >
              browse files
            </button>
          </p>
          <p className="mt-1 text-xs text-muted-foreground">
            PNG or JPG · processed locally, never uploaded
          </p>
        </section>

        {error && (
          <div className="rounded-md border border-destructive/50 bg-destructive/10 p-4 text-sm text-destructive">
            {error}
          </div>
        )}

        {loading && (
          <div className="flex items-center justify-center gap-3 text-sm text-muted-foreground">
            <span className="h-2 w-2 animate-pulse rounded-full bg-primary" />
            Analyzing image…
          </div>
        )}

        {originalUrl && !loading && (
          <section className="space-y-3">
            <h2 className="text-sm font-medium uppercase tracking-wider text-muted-foreground">
              Original
            </h2>
            <div className="overflow-hidden rounded-xl border border-border bg-muted">
              <img src={originalUrl} alt="Uploaded" className="mx-auto max-h-[480px] w-auto" />
            </div>
          </section>
        )}

        {(unet || deeplab) && (
          <section className="grid gap-6 md:grid-cols-2">
            {unet && <ResultCard title="U-Net" subtitle="Precise thin segmentation" result={unet} accent="rose" />}
            {deeplab && <ResultCard title="DeepLabV3+" subtitle="Contextual segmentation" result={deeplab} accent="emerald" />}
          </section>
        )}
      </main>

      <footer className="border-t border-border">
        <div className="mx-auto max-w-6xl px-6 py-6 text-xs text-muted-foreground">
          Heuristic crack visualizer — adaptive thresholding + edge detection + elongation filtering.
        </div>
      </footer>
    </div>
  );
}

function ResultCard({
  title,
  subtitle,
  result,
  accent,
}: {
  title: string;
  subtitle: string;
  result: AnalysisResult;
  accent: "rose" | "emerald";
}) {
  const accentText = accent === "rose" ? "text-rose-500" : "text-emerald-500";
  const accentBg = accent === "rose" ? "bg-rose-500" : "bg-emerald-500";
  return (
    <div className="overflow-hidden rounded-xl border border-border bg-card shadow-sm">
      <div className="flex items-start justify-between gap-3 border-b border-border px-4 py-3">
        <div>
          <h3 className="text-sm font-semibold">{title}</h3>
          <p className="text-xs text-muted-foreground">{subtitle}</p>
        </div>
        <span
          className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ${
            result.hasCrack
              ? `${accentText} bg-foreground/[0.04]`
              : "text-muted-foreground bg-foreground/[0.04]"
          }`}
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${result.hasCrack ? accentBg : "bg-muted-foreground"}`}
          />
          {result.hasCrack ? "Crack detected" : "No crack"}
        </span>
      </div>
      <div className="bg-muted">
        <img src={result.dataUrl} alt={title} className="mx-auto max-h-[420px] w-auto" />
      </div>
      {result.hasCrack && (
        <div className="grid grid-cols-2 gap-px border-t border-border bg-border text-xs">
          <div className="bg-card px-4 py-2">
            <div className="text-muted-foreground">Coverage</div>
            <div className="font-medium">{(result.coverage * 100).toFixed(2)}%</div>
          </div>
          <div className="bg-card px-4 py-2">
            <div className="text-muted-foreground">Confidence</div>
            <div className="font-medium">{(result.confidence * 100).toFixed(0)}%</div>
          </div>
        </div>
      )}
    </div>
  );
}
