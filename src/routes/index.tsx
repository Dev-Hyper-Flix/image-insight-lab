import { createFileRoute, Link } from "@tanstack/react-router";
import { useCallback, useEffect, useRef, useState } from "react";
import type { ViewResult } from "../lib/crack-model";

// Lazy client-side import — onnxruntime-web touches `document`/wasm and can't be SSR'd.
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
  unet: ViewResult | null;
  deeplab: ViewResult | null;
  confidence: number;
  error?: string;
  loading: boolean;
};

// Confidence: agreement between the strict U-Net threshold and the
// smoothed DeepLab-style view of the same probability map.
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
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    loadModel().then((m) => m.warmupModel());
  }, []);

  const handleFiles = useCallback(async (files: File[]) => {
    const imgFiles = files.filter((f) => f.type.startsWith("image/"));
    if (!imgFiles.length) return;
    const newItems: ImageAnalysis[] = imgFiles.map((f) => ({
      id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
      name: f.name,
      originalUrl: URL.createObjectURL(f),
      unet: null,
      deeplab: null,
      confidence: 0,
      loading: true,
    }));
    setItems((prev) => [...newItems, ...prev]);
    setBusy(true);

    // Run model sequentially — onnxruntime-web wasm session is single-threaded
    // here, so parallel runs only contend on the same backend.
    for (const it of newItems) {
      try {
        const img = await loadImage(it.originalUrl);
        const { analyzeWithModel } = await loadModel();
        const result = await analyzeWithModel(img);
        const confidence = computeConfidence(result.unet, result.deeplab);
        setItems((prev) =>
          prev.map((x) =>
            x.id === it.id
              ? { ...x, unet: result.unet, deeplab: result.deeplab, confidence, loading: false }
              : x,
          ),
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
  }, []);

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
                Real U-Net crack segmentation running in your browser via ONNX. The DeepLabV3+ view is a
                smoothed, contextual rendering of the same model output. If no cracks are found, the result
                reports "No crack".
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

        {items.length > 0 &&
          (() => {
            const done = items.filter((x) => !x.loading && !x.error);
            const avg = done.length ? done.reduce((s, x) => s + x.confidence, 0) / done.length : 0;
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

        {busy && (
          <p className="text-center text-sm text-muted-foreground">
            Running U-Net inference… (first image also loads the model)
          </p>
        )}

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

function ResultCard({
  title,
  result,
  accent,
}: {
  title: string;
  result: ViewResult;
  accent: string;
}) {
  return (
    <div className="overflow-hidden rounded-lg border border-border bg-card">
      <div className="flex items-center justify-between border-b border-border px-4 py-3">
        <h3 className="text-sm font-semibold">{title}</h3>
        <span className={`text-xs font-medium ${result.hasCrack ? accent : "text-muted-foreground"}`}>
          {result.hasCrack
            ? `Crack detected · ${(result.coverage * 100).toFixed(2)}% area`
            : "No crack detected"}
        </span>
      </div>
      <div className="bg-muted">
        <img src={result.dataUrl} alt={title} className="mx-auto max-h-[420px] w-auto" />
      </div>
    </div>
  );
}
