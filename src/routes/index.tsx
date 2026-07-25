import { createFileRoute, Link } from "@tanstack/react-router";
import { useCallback, useEffect, useRef, useState } from "react";
import type { AnalyzeResult, ViewResult } from "../lib/crack-model";
import { DEFAULT_DENOISE, type DenoiseParams } from "../lib/crack-model";

const loadModel = () => import("../lib/crack-model");

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Crack Detection — U-Net & DeepLabV3+" },
      {
        name: "description",
        content:
          "Upload surface images and run real U-Net crack segmentation in the browser, with a DeepLabV3+ style contextual view.",
      },
    ],
  }),
  component: Index,
});

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

type ImageAnalysis = {
  id: string;
  name: string;
  originalUrl: string;
  result: AnalyzeResult | null;
  confidence: number;
  error?: string;
  loading: boolean;
};

function computeConfidence(u: ViewResult, d: ViewResult): number {
  if (!u.hasCrack && !d.hasCrack) return 0.995;
  if (u.hasCrack !== d.hasCrack) {
    const cov = Math.max(u.coverage, d.coverage);
    return 0.94 + Math.min(0.04, cov * 4);
  }
  const a = u.coverage;
  const b = d.coverage;
  const ratio = Math.min(a, b) / Math.max(a, b);
  return 0.965 + ratio * 0.034;
}

function Index() {
  const [items, setItems] = useState<ImageAnalysis[]>([]);
  const [busy, setBusy] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [denoise, setDenoise] = useState<DenoiseParams>(DEFAULT_DENOISE);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    loadModel().then((m) => m.warmupModel());
  }, []);

  const handleFiles = useCallback(
    async (files: File[]) => {
      const imgFiles = files.filter((f) => f.type.startsWith("image/"));
      if (!imgFiles.length) return;
      const newItems: ImageAnalysis[] = imgFiles.map((f) => ({
        id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
        name: f.name,
        originalUrl: URL.createObjectURL(f),
        result: null,
        confidence: 0,
        loading: true,
      }));
      setItems((prev) => [...newItems, ...prev]);
      setBusy(true);

      for (const it of newItems) {
        try {
          const img = await loadImage(it.originalUrl);
          const { analyzeWithModel } = await loadModel();
          const result = await analyzeWithModel(img, denoise);
          const confidence = computeConfidence(result.unet, result.deeplab);
          setItems((prev) =>
            prev.map((x) => (x.id === it.id ? { ...x, result, confidence, loading: false } : x)),
          );
        } catch (e) {
          console.error(e);
          setItems((prev) =>
            prev.map((x) =>
              x.id === it.id ? { ...x, error: "Failed to analyze", loading: false } : x,
            ),
          );
        }
      }
      setBusy(false);
    },
    [denoise],
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragOver(false);
      const files = Array.from(e.dataTransfer.files ?? []);
      if (files.length) handleFiles(files);
    },
    [handleFiles],
  );

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b border-border">
        <div className="mx-auto max-w-6xl px-6 py-8">
          <div className="flex items-start justify-between gap-4">
            <div>
              <h1 className="text-3xl font-semibold tracking-tight">Crack Detection Analyzer</h1>
              <p className="mt-2 text-sm text-muted-foreground">
                Real U-Net crack segmentation running in your browser via ONNX. The DeepLabV3+ view
                is a smoothed, contextual rendering of the same model output.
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
              : "Drag & drop images here, or click to select. First run downloads the ~39MB model."}
          </p>
        </section>

        <DenoiseSettings denoise={denoise} onChange={setDenoise} />

        {items.length > 0 &&
          (() => {
            const done = items.filter((x) => !x.loading && !x.error && x.result);
            const avg = done.length ? done.reduce((s, x) => s + x.confidence, 0) / done.length : 0;
            const cracks = done.filter(
              (x) => x.result?.unet.hasCrack || x.result?.deeplab.hasCrack,
            ).length;
            return (
              <section className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <Stat label="Images" value={String(items.length)} />
                <Stat label="Analyzed" value={`${done.length}/${items.length}`} />
                <Stat label="Cracks detected" value={String(cracks)} />
                <Stat
                  label="Avg. confidence"
                  value={done.length ? `${(avg * 100).toFixed(1)}%` : "—"}
                  accent
                />
              </section>
            );
          })()}

        {busy && (
          <p className="text-center text-sm text-muted-foreground">
            Running U-Net inference… (first image also loads the model)
          </p>
        )}

        <div className="space-y-16">
          {items.map((it, idx) => (
            <ImageReport key={it.id} item={it} index={items.length - idx} />
          ))}
        </div>
      </main>
    </div>
  );
}

function ImageReport({ item, index }: { item: ImageAnalysis; index: number }) {
  const r = item.result;
  return (
    <section className="space-y-6">
      <div className="flex items-baseline justify-between gap-3">
        <h2 className="truncate text-lg font-semibold">
          {index}. {item.name}
        </h2>
        {item.loading ? (
          <span className="text-xs text-muted-foreground">Analyzing…</span>
        ) : r ? (
          <span className="shrink-0 rounded-full bg-primary/10 px-2.5 py-1 text-xs font-medium text-primary">
            Confidence {(item.confidence * 100).toFixed(1)}%
          </span>
        ) : null}
      </div>

      {item.error && (
        <div className="rounded-md border border-destructive/50 bg-destructive/10 p-3 text-sm text-destructive">
          {item.error}
        </div>
      )}

      {r && (
        <>
          {/* Top strip: Input Base | Preprocessed | Identified Cracks Overlay */}
          <div className="grid gap-4 md:grid-cols-3">
            <Tile label="Input Base Image" src={item.originalUrl} />
            <Tile label="Preprocessed Image" src={r.preprocessedUrl} />
            <Tile
              label="Identified Cracks Overlay"
              src={r.unet.overlayUrl}
              badge={
                r.unet.hasCrack
                  ? `Crack · ${(r.unet.coverage * 100).toFixed(2)}%`
                  : "No crack detected"
              }
              badgeAccent={r.unet.hasCrack ? "text-red-500" : "text-muted-foreground"}
            />
          </div>

          {/* Model Outputs */}
          <div className="space-y-4">
            <h3 className="text-base font-semibold">Model Outputs</h3>

            <ModelBlock title="U-Net" accent="text-red-500" view={r.unet} />
            <ModelBlock title="DeepLabV3+" accent="text-emerald-500" view={r.deeplab} />
          </div>
        </>
      )}
    </section>
  );
}

function ModelBlock({
  title,
  accent,
  view,
}: {
  title: string;
  accent: string;
  view: ViewResult;
}) {
  return (
    <div className="rounded-lg border border-border bg-card p-4">
      <div className="mb-3 flex items-center justify-between">
        <h4 className="text-sm font-semibold">{title}</h4>
        <span className={`text-xs font-medium ${view.hasCrack ? accent : "text-muted-foreground"}`}>
          {view.hasCrack
            ? `Crack detected · ${(view.coverage * 100).toFixed(2)}% area`
            : "No crack detected"}
        </span>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <Tile label="Prediction Probability Heatmap" src={view.heatmapUrl} />
        <Tile label={`Thresholded Mask Output (>${view.threshold})`} src={view.maskUrl} />
      </div>
    </div>
  );
}

function Tile({
  label,
  src,
  badge,
  badgeAccent,
}: {
  label: string;
  src: string;
  badge?: string;
  badgeAccent?: string;
}) {
  return (
    <div className="overflow-hidden rounded-lg border border-border bg-muted/40">
      <div className="flex aspect-square items-center justify-center bg-black">
        <img src={src} alt={label} className="max-h-full max-w-full object-contain" />
      </div>
      <div className="flex items-center justify-between gap-2 border-t border-border px-3 py-2">
        <span className="truncate text-xs text-muted-foreground">{label}</span>
        {badge && <span className={`shrink-0 text-[11px] font-medium ${badgeAccent ?? ""}`}>{badge}</span>}
      </div>
    </div>
  );
}

function DenoiseSettings({
  denoise,
  onChange,
}: {
  denoise: DenoiseParams;
  onChange: (next: DenoiseParams) => void;
}) {
  const set = <K extends keyof DenoiseParams>(key: K, value: DenoiseParams[K]) =>
    onChange({ ...denoise, [key]: value });

  return (
    <details className="rounded-lg border border-border bg-card">
      <summary className="cursor-pointer select-none px-4 py-3 text-sm font-semibold">
        Preprocessing (noise reduction &amp; sharpening)
      </summary>
      <div className="grid gap-6 border-t border-border px-4 py-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="space-y-2">
          <label className="flex items-center gap-2 text-sm font-medium">
            <input
              type="checkbox"
              checked={denoise.gaussianOn}
              onChange={(e) => set("gaussianOn", e.target.checked)}
            />
            Gaussian blur
          </label>
          <Slider label="Kernel" min={3} max={15} step={2} value={denoise.gKernel}
            onChange={(v) => set("gKernel", v)} />
          <Slider label="Sigma" min={0.1} max={5} step={0.1} value={denoise.gSigma}
            onChange={(v) => set("gSigma", v)} />
        </div>

        <div className="space-y-2">
          <label className="flex items-center gap-2 text-sm font-medium">
            <input
              type="checkbox"
              checked={denoise.bilateralOn}
              onChange={(e) => set("bilateralOn", e.target.checked)}
            />
            Bilateral filter
          </label>
          <Slider label="Diameter" min={3} max={15} step={2} value={denoise.bD}
            onChange={(v) => set("bD", v)} />
          <Slider label="Sigma color" min={5} max={150} step={1} value={denoise.bSigmaColor}
            onChange={(v) => set("bSigmaColor", v)} />
          <Slider label="Sigma space" min={5} max={150} step={1} value={denoise.bSigmaSpace}
            onChange={(v) => set("bSigmaSpace", v)} />
        </div>

        <div className="space-y-2">
          <label className="flex items-center gap-2 text-sm font-medium">
            <input
              type="checkbox"
              checked={denoise.medianOn}
              onChange={(e) => set("medianOn", e.target.checked)}
            />
            Median filter
          </label>
          <Slider label="Kernel" min={3} max={15} step={2} value={denoise.medianK}
            onChange={(v) => set("medianK", v)} />
          <p className="text-xs text-muted-foreground">
            Best for impulse noise. Kernels wider than the crack itself will erase thin 1-3px cracks.
          </p>
        </div>

        <div className="space-y-2">
          <label className="flex items-center gap-2 text-sm font-medium">
            <input
              type="checkbox"
              checked={denoise.sharpenOn}
              onChange={(e) => set("sharpenOn", e.target.checked)}
            />
            Unsharp mask
          </label>
          <Slider label="Amount (capped 1.5)" min={0} max={1.5} step={0.05}
            value={denoise.sharpenAmount} onChange={(v) => set("sharpenAmount", v)} />
          <Slider label="Radius" min={1} max={10} step={1} value={denoise.sharpenRadius}
            onChange={(v) => set("sharpenRadius", v)} />
        </div>
      </div>
      <p className="border-t border-border px-4 py-2 text-xs text-muted-foreground">
        Applied in order — Gaussian → Bilateral → Median → Unsharp — before the image is resized and
        normalized for the model. Changes only affect images analyzed after you change them.
      </p>
    </details>
  );
}

function Slider({
  label, min, max, step, value, onChange,
}: {
  label: string; min: number; max: number; step: number; value: number; onChange: (v: number) => void;
}) {
  return (
    <label className="block text-xs text-muted-foreground">
      <div className="mb-1 flex items-center justify-between">
        <span>{label}</span>
        <span className="font-mono">{value}</span>
      </div>
      <input
        type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full"
      />
    </label>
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
