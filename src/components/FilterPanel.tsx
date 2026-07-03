import { useCallback, useMemo, useRef, useState } from "react";
import type { FilterState } from "@/lib/filters";
import { DEFAULT_FILTERS } from "@/lib/filters";

const STORAGE_KEY = "crack-detection.filter-presets";

type Presets = Record<string, FilterState>;

function loadPresets(): Presets {
  if (typeof window === "undefined") return {};
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}") ?? {}; } catch { return {}; }
}
function savePresets(p: Presets) {
  if (typeof window !== "undefined") localStorage.setItem(STORAGE_KEY, JSON.stringify(p));
}

export function FilterPanel({
  state,
  onChange,
}: {
  state: FilterState;
  onChange: (next: FilterState) => void;
}) {
  const [presets, setPresets] = useState<Presets>(() => loadPresets());
  const [presetName, setPresetName] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);

  const set = useCallback(
    <K extends keyof FilterState>(key: K, patch: Partial<FilterState[K]>) => {
      onChange({ ...state, [key]: { ...(state[key] as object), ...patch } as FilterState[K] });
    },
    [state, onChange]
  );

  const savePreset = () => {
    const name = presetName.trim();
    if (!name) return;
    const next = { ...presets, [name]: state };
    setPresets(next); savePresets(next); setPresetName("");
  };
  const loadPreset = (name: string) => { if (presets[name]) onChange(presets[name]); };
  const deletePreset = (name: string) => {
    const next = { ...presets }; delete next[name];
    setPresets(next); savePresets(next);
  };
  const exportJSON = () => {
    const blob = new Blob([JSON.stringify(state, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "filter-preset.json"; a.click();
    URL.revokeObjectURL(url);
  };
  const importJSON = (f: File) => {
    const r = new FileReader();
    r.onload = () => { try { onChange(JSON.parse(String(r.result)) as FilterState); } catch { /* ignore */ } };
    r.readAsText(f);
  };

  return (
    <section className="rounded-xl border border-border bg-card p-5">
      <header className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold">Filter pipeline</h2>
          <p className="text-xs text-muted-foreground">
            Enable any combination of filters. Changes re-apply to all analyzed images in real time.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            placeholder="Preset name"
            value={presetName}
            onChange={(e) => setPresetName(e.target.value)}
            className="rounded-md border border-border bg-background px-2 py-1 text-xs"
          />
          <button onClick={savePreset} className="rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">Save preset</button>
          <select
            onChange={(e) => { if (e.target.value) loadPreset(e.target.value); e.currentTarget.value = ""; }}
            className="rounded-md border border-border bg-background px-2 py-1 text-xs"
            defaultValue=""
          >
            <option value="" disabled>Load preset…</option>
            {Object.keys(presets).map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
          <select
            onChange={(e) => { if (e.target.value) deletePreset(e.target.value); e.currentTarget.value = ""; }}
            className="rounded-md border border-border bg-background px-2 py-1 text-xs"
            defaultValue=""
          >
            <option value="" disabled>Delete preset…</option>
            {Object.keys(presets).map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
          <button onClick={exportJSON} className="rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">Export</button>
          <button onClick={() => fileRef.current?.click()} className="rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">Import</button>
          <input ref={fileRef} type="file" accept="application/json" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) importJSON(f); e.target.value = ""; }} />
          <button onClick={() => onChange(DEFAULT_FILTERS)} className="rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">Reset all</button>
        </div>
      </header>

      <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
        {/* Pre-blur */}
        <Group title="Pre-blur (grayscale)">
          <Toggle label="Gaussian Blur" checked={state.gaussian.enabled} onChange={(v) => set("gaussian", { enabled: v })}>
            <NumIn label="Kernel" value={state.gaussian.kernel} min={3} max={15} step={2} onChange={(v) => set("gaussian", { kernel: v })} />
            <NumIn label="Sigma"  value={state.gaussian.sigma}  min={0.1} max={5} step={0.1} onChange={(v) => set("gaussian", { sigma: v })} />
          </Toggle>
          <Toggle label="Median Blur" checked={state.median.enabled} onChange={(v) => set("median", { enabled: v })}>
            <NumIn label="Kernel" value={state.median.kernel} min={3} max={9} step={2} onChange={(v) => set("median", { kernel: v })} />
          </Toggle>
          <Toggle label="Bilateral Filter" checked={state.bilateral.enabled} onChange={(v) => set("bilateral", { enabled: v })}>
            <NumIn label="Diameter"    value={state.bilateral.diameter}    min={3} max={11} step={2} onChange={(v) => set("bilateral", { diameter: v })} />
            <NumIn label="σ color"     value={state.bilateral.sigmaColor}  min={1} max={150} step={1} onChange={(v) => set("bilateral", { sigmaColor: v })} />
            <NumIn label="σ space"     value={state.bilateral.sigmaSpace}  min={1} max={150} step={1} onChange={(v) => set("bilateral", { sigmaSpace: v })} />
          </Toggle>
          <Toggle label="Average Blur" checked={state.average.enabled} onChange={(v) => set("average", { enabled: v })}>
            <NumIn label="Kernel" value={state.average.kernel} min={3} max={9} step={2} onChange={(v) => set("average", { kernel: v })} />
          </Toggle>
        </Group>

        {/* Source selection */}
        <Group title="Mask source">
          <p className="text-[11px] text-muted-foreground">"Model" uses the network output. The others override it with a threshold or edge detector.</p>
          <SourceRadio state={state} onChange={onChange} />
        </Group>

        {/* Morphology */}
        <Group title="Morphology">
          <Toggle label="Opening" checked={state.opening.enabled} onChange={(v) => set("opening", { enabled: v })}>
            <NumIn label="Kernel" value={state.opening.kernel} min={3} max={9} step={2} onChange={(v) => set("opening", { kernel: v })} />
          </Toggle>
          <Toggle label="Closing" checked={state.closing.enabled} onChange={(v) => set("closing", { enabled: v })}>
            <NumIn label="Kernel" value={state.closing.kernel} min={3} max={9} step={2} onChange={(v) => set("closing", { kernel: v })} />
          </Toggle>
          <Toggle label="Erosion" checked={state.erode.enabled} onChange={(v) => set("erode", { enabled: v })}>
            <NumIn label="Kernel"     value={state.erode.kernel}     min={3} max={9} step={2} onChange={(v) => set("erode", { kernel: v })} />
            <NumIn label="Iterations" value={state.erode.iterations} min={1} max={5} step={1} onChange={(v) => set("erode", { iterations: v })} />
          </Toggle>
          <Toggle label="Dilation" checked={state.dilate.enabled} onChange={(v) => set("dilate", { enabled: v })}>
            <NumIn label="Kernel"     value={state.dilate.kernel}     min={3} max={9} step={2} onChange={(v) => set("dilate", { kernel: v })} />
            <NumIn label="Iterations" value={state.dilate.iterations} min={1} max={5} step={1} onChange={(v) => set("dilate", { iterations: v })} />
          </Toggle>
        </Group>

        {/* Component / shape */}
        <Group title="Component filtering">
          <Toggle label="Connected components / Area" checked={state.components.enabled} onChange={(v) => set("components", { enabled: v })}>
            <NumIn label="Min area" value={state.components.minArea} min={0}   max={5000}   step={5}   onChange={(v) => set("components", { minArea: v })} />
            <NumIn label="Max area" value={state.components.maxArea} min={100} max={200000} step={100} onChange={(v) => set("components", { maxArea: v })} />
          </Toggle>
          <Toggle label="Aspect ratio" checked={state.aspect.enabled} onChange={(v) => set("aspect", { enabled: v })}>
            <NumIn label="Min" value={state.aspect.min} min={1} max={50}  step={0.1} onChange={(v) => set("aspect", { min: v })} />
            <NumIn label="Max" value={state.aspect.max} min={1} max={200} step={1}   onChange={(v) => set("aspect", { max: v })} />
          </Toggle>
          <Toggle label="Circularity (reject round)" checked={state.circularity.enabled} onChange={(v) => set("circularity", { enabled: v })}>
            <NumIn label="Max circ." value={state.circularity.maxCirc} min={0} max={1} step={0.05} onChange={(v) => set("circularity", { maxCirc: v })} />
          </Toggle>
          <Toggle label="Bounding box" checked={state.bbox.enabled} onChange={(v) => set("bbox", { enabled: v })}>
            <NumIn label="Min W" value={state.bbox.minW} min={0} max={512} step={1} onChange={(v) => set("bbox", { minW: v })} />
            <NumIn label="Max W" value={state.bbox.maxW} min={0} max={512} step={1} onChange={(v) => set("bbox", { maxW: v })} />
            <NumIn label="Min H" value={state.bbox.minH} min={0} max={512} step={1} onChange={(v) => set("bbox", { minH: v })} />
            <NumIn label="Max H" value={state.bbox.maxH} min={0} max={512} step={1} onChange={(v) => set("bbox", { maxH: v })} />
          </Toggle>
          <Toggle label="Contour (perimeter & solidity)" checked={state.contour.enabled} onChange={(v) => set("contour", { enabled: v })}>
            <NumIn label="Min perimeter" value={state.contour.minPerimeter} min={0} max={2000} step={1} onChange={(v) => set("contour", { minPerimeter: v })} />
            <NumIn label="Min solidity"  value={state.contour.minSolidity}  min={0} max={1}    step={0.05} onChange={(v) => set("contour", { minSolidity: v })} />
          </Toggle>
        </Group>

        {/* Crack-specific */}
        <Group title="Crack filtering">
          <Toggle label="Crack length" checked={state.length.enabled} onChange={(v) => set("length", { enabled: v })}>
            <NumIn label="Min length" value={state.length.minLength} min={0} max={1000} step={1} onChange={(v) => set("length", { minLength: v })} />
            <NumIn label="Max length" value={state.length.maxLength} min={0} max={2000} step={1} onChange={(v) => set("length", { maxLength: v })} />
          </Toggle>
          <Toggle label="Crack width (distance transform)" checked={state.width.enabled} onChange={(v) => set("width", { enabled: v })}>
            <NumIn label="Min width" value={state.width.minWidth} min={0} max={50} step={0.5} onChange={(v) => set("width", { minWidth: v })} />
            <NumIn label="Max width" value={state.width.maxWidth} min={0} max={50} step={0.5} onChange={(v) => set("width", { maxWidth: v })} />
          </Toggle>
          <Toggle label="Severity (by width)" checked={state.severity.enabled} onChange={(v) => set("severity", { enabled: v })}>
            <label className="text-[11px]">Keep at least
              <select
                value={state.severity.min}
                onChange={(e) => set("severity", { min: e.target.value as "minor" | "moderate" | "severe" })}
                className="ml-2 rounded border border-border bg-background px-1 py-0.5 text-[11px]"
              >
                <option value="minor">Minor</option>
                <option value="moderate">Moderate</option>
                <option value="severe">Severe</option>
              </select>
            </label>
          </Toggle>
        </Group>

        {/* Global gates & presentation */}
        <Group title="Gates & presentation">
          <Toggle label="Total pixel-area gate" checked={state.pixelArea.enabled} onChange={(v) => set("pixelArea", { enabled: v })}>
            <NumIn label="Min pixels" value={state.pixelArea.threshold} min={0} max={20000} step={10} onChange={(v) => set("pixelArea", { threshold: v })} />
          </Toggle>
          <Toggle label="Confidence gate" checked={state.confidence.enabled} onChange={(v) => set("confidence", { enabled: v })}>
            <NumIn label="Min conf. (0-1)" value={state.confidence.threshold} min={0} max={1} step={0.01} onChange={(v) => set("confidence", { threshold: v })} />
          </Toggle>
          <Toggle label="ROI (fractions 0-1)" checked={state.roi.enabled} onChange={(v) => set("roi", { enabled: v })}>
            <NumIn label="x" value={state.roi.x} min={0} max={1} step={0.01} onChange={(v) => set("roi", { x: v })} />
            <NumIn label="y" value={state.roi.y} min={0} max={1} step={0.01} onChange={(v) => set("roi", { y: v })} />
            <NumIn label="w" value={state.roi.w} min={0} max={1} step={0.01} onChange={(v) => set("roi", { w: v })} />
            <NumIn label="h" value={state.roi.h} min={0} max={1} step={0.01} onChange={(v) => set("roi", { h: v })} />
          </Toggle>
          <Toggle label="Skeletonize (centerline only)" checked={state.skeleton.enabled} onChange={(v) => set("skeleton", { enabled: v })} />
        </Group>
      </div>
    </section>
  );
}

function Group({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-border bg-background/40 p-3">
      <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted-foreground">{title}</h3>
      <div className="space-y-2">{children}</div>
    </div>
  );
}

function Toggle({
  label, checked, onChange, children,
}: { label: string; checked: boolean; onChange: (v: boolean) => void; children?: React.ReactNode }) {
  return (
    <div className="rounded-md border border-border/60 bg-card p-2">
      <label className="flex items-center gap-2 text-xs font-medium">
        <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} className="accent-primary" />
        {label}
      </label>
      {checked && children && <div className="mt-2 flex flex-wrap gap-2">{children}</div>}
    </div>
  );
}

function NumIn({
  label, value, min, max, step, onChange,
}: { label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void }) {
  return (
    <label className="flex items-center gap-1 text-[11px] text-muted-foreground">
      <span className="min-w-0">{label}</span>
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => { const n = parseFloat(e.target.value); if (!Number.isNaN(n)) onChange(n); }}
        className="w-20 rounded border border-border bg-background px-1 py-0.5 text-[11px] tabular-nums"
      />
    </label>
  );
}

function SourceRadio({ state, onChange }: { state: FilterState; onChange: (next: FilterState) => void }) {
  const kind = state.source.kind;
  const setKind = (next: FilterState["source"]) => onChange({ ...state, source: next });
  const setField = (patch: Partial<FilterState["source"]>) => onChange({ ...state, source: { ...state.source, ...patch } as FilterState["source"] });

  const opts: FilterState["source"]["kind"][] = ["model", "manual", "adaptive", "otsu", "canny", "sobel", "laplacian"];
  const labels: Record<string, string> = { model: "Model output", manual: "Manual threshold", adaptive: "Adaptive threshold", otsu: "Otsu threshold", canny: "Canny edges", sobel: "Sobel edges", laplacian: "Laplacian edges" };

  const defaults = useMemo<Record<string, FilterState["source"]>>(() => ({
    model: { kind: "model" },
    manual: { kind: "manual", threshold: 100 },
    adaptive: { kind: "adaptive", blockSize: 11, C: 2 },
    otsu: { kind: "otsu" },
    canny: { kind: "canny", low: 40, high: 100 },
    sobel: { kind: "sobel", kernel: 3, threshold: 60 },
    laplacian: { kind: "laplacian", threshold: 30 },
  }), []);

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-2">
        {opts.map((k) => (
          <label key={k} className="flex items-center gap-1 text-[11px]">
            <input
              type="radio"
              name="source"
              checked={kind === k}
              onChange={() => setKind(defaults[k])}
              className="accent-primary"
            />
            {labels[k]}
          </label>
        ))}
      </div>
      {state.source.kind === "manual" && (
        <div className="flex flex-wrap gap-2">
          <NumIn label="Threshold" value={state.source.threshold} min={0} max={255} step={1} onChange={(v) => setField({ threshold: v })} />
        </div>
      )}
      {state.source.kind === "adaptive" && (
        <div className="flex flex-wrap gap-2">
          <NumIn label="Block size" value={state.source.blockSize} min={3} max={51} step={2} onChange={(v) => setField({ blockSize: v })} />
          <NumIn label="C"          value={state.source.C}         min={-20} max={20} step={1} onChange={(v) => setField({ C: v })} />
        </div>
      )}
      {state.source.kind === "canny" && (
        <div className="flex flex-wrap gap-2">
          <NumIn label="Low"  value={state.source.low}  min={0} max={255} step={1} onChange={(v) => setField({ low: v })} />
          <NumIn label="High" value={state.source.high} min={0} max={255} step={1} onChange={(v) => setField({ high: v })} />
        </div>
      )}
      {state.source.kind === "sobel" && (
        <div className="flex flex-wrap gap-2">
          <NumIn label="Kernel"    value={state.source.kernel}    min={3} max={7} step={2} onChange={(v) => setField({ kernel: v })} />
          <NumIn label="Threshold" value={state.source.threshold} min={0} max={255} step={1} onChange={(v) => setField({ threshold: v })} />
        </div>
      )}
      {state.source.kind === "laplacian" && (
        <div className="flex flex-wrap gap-2">
          <NumIn label="Threshold" value={state.source.threshold} min={0} max={255} step={1} onChange={(v) => setField({ threshold: v })} />
        </div>
      )}
    </div>
  );
}
