import { createFileRoute, Link } from "@tanstack/react-router";
import { useCallback, useMemo, useRef, useState } from "react";

export const Route = createFileRoute("/dataset")({
  head: () => ({
    meta: [
      { title: "Dataset Uploader — Crack Labels" },
      {
        name: "description",
        content:
          "Bulk-upload crack and no-crack images, assign labels, filter, and export the dataset manifest.",
      },
    ],
  }),
  component: DatasetPage,
});

type Label = "crack" | "no-crack" | "unlabeled";

type DatasetItem = {
  id: string;
  name: string;
  size: number;
  url: string;
  label: Label;
};

const LABELS: Label[] = ["crack", "no-crack", "unlabeled"];

function uid() {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function formatSize(n: number) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(2)} MB`;
}

function DatasetPage() {
  const [items, setItems] = useState<DatasetItem[]>([]);
  const [filter, setFilter] = useState<Label | "all">("all");
  const [pendingLabel, setPendingLabel] = useState<Label>("crack");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const inputRef = useRef<HTMLInputElement>(null);

  const addFiles = useCallback(
    (files: File[], label: Label) => {
      if (!files.length) return;
      const next: DatasetItem[] = files
        .filter((f) => f.type.startsWith("image/"))
        .map((f) => ({
          id: uid(),
          name: f.name,
          size: f.size,
          url: URL.createObjectURL(f),
          label,
        }));
      setItems((prev) => [...next, ...prev]);
    },
    []
  );

  const counts = useMemo(() => {
    const c = { crack: 0, "no-crack": 0, unlabeled: 0 } as Record<Label, number>;
    for (const it of items) c[it.label]++;
    return c;
  }, [items]);

  const visible = useMemo(
    () => (filter === "all" ? items : items.filter((it) => it.label === filter)),
    [items, filter]
  );

  const setLabel = (id: string, label: Label) =>
    setItems((prev) => prev.map((it) => (it.id === id ? { ...it, label } : it)));

  const removeItem = (id: string) =>
    setItems((prev) => {
      const it = prev.find((x) => x.id === id);
      if (it) URL.revokeObjectURL(it.url);
      return prev.filter((x) => x.id !== id);
    });

  const toggleSelect = (id: string) =>
    setSelected((prev) => {
      const n = new Set(prev);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });

  const selectAllVisible = () =>
    setSelected(new Set(visible.map((v) => v.id)));
  const clearSelection = () => setSelected(new Set());

  const bulkLabel = (label: Label) => {
    if (!selected.size) return;
    setItems((prev) => prev.map((it) => (selected.has(it.id) ? { ...it, label } : it)));
  };

  const bulkDelete = () => {
    if (!selected.size) return;
    setItems((prev) => {
      const keep: DatasetItem[] = [];
      for (const it of prev) {
        if (selected.has(it.id)) URL.revokeObjectURL(it.url);
        else keep.push(it);
      }
      return keep;
    });
    clearSelection();
  };

  const clearAll = () => {
    items.forEach((it) => URL.revokeObjectURL(it.url));
    setItems([]);
    clearSelection();
  };

  const exportManifest = () => {
    const manifest = {
      exportedAt: new Date().toISOString(),
      total: items.length,
      counts,
      items: items.map(({ id, name, size, label }) => ({ id, name, size, label })),
    };
    const blob = new Blob([JSON.stringify(manifest, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `crack-dataset-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b border-border">
        <div className="mx-auto max-w-6xl px-6 py-8">
          <div className="flex items-center justify-between gap-4">
            <div>
              <h1 className="text-3xl font-semibold tracking-tight">Dataset Uploader</h1>
              <p className="mt-2 text-sm text-muted-foreground">
                Bulk-upload images, assign <span className="font-medium">crack</span> /{" "}
                <span className="font-medium">no-crack</span> labels, filter, and export a manifest
                for training.
              </p>
            </div>
            <Link
              to="/"
              className="rounded-md border border-border px-3 py-2 text-sm hover:bg-muted"
            >
              ← Analyzer
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-8 px-6 py-8">
        {/* Upload */}
        <section className="rounded-xl border border-dashed border-border p-6">
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={(e) => {
              const fs = Array.from(e.target.files ?? []);
              addFiles(fs, pendingLabel);
              e.target.value = "";
            }}
          />
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-sm font-medium">Upload as:</span>
            {(["crack", "no-crack", "unlabeled"] as Label[]).map((l) => (
              <label key={l} className="flex cursor-pointer items-center gap-2 text-sm">
                <input
                  type="radio"
                  name="pendingLabel"
                  checked={pendingLabel === l}
                  onChange={() => setPendingLabel(l)}
                />
                <LabelBadge label={l} />
              </label>
            ))}
            <div className="ml-auto flex gap-2">
              <button
                onClick={() => inputRef.current?.click()}
                className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary/90"
              >
                Add images
              </button>
              {items.length > 0 && (
                <>
                  <button
                    onClick={exportManifest}
                    className="rounded-md border border-border px-4 py-2 text-sm hover:bg-muted"
                  >
                    Export manifest
                  </button>
                  <button
                    onClick={clearAll}
                    className="rounded-md border border-border px-4 py-2 text-sm hover:bg-muted"
                  >
                    Clear all
                  </button>
                </>
              )}
            </div>
          </div>
          <p className="mt-3 text-xs text-muted-foreground">
            Tip: switch the radio before uploading to bulk-label a whole folder at once.
          </p>
        </section>

        {/* Stats + filter */}
        <section className="flex flex-wrap items-center gap-3">
          <div className="text-sm text-muted-foreground">
            Total <span className="font-semibold text-foreground">{items.length}</span> · crack{" "}
            <span className="font-semibold text-foreground">{counts.crack}</span> · no-crack{" "}
            <span className="font-semibold text-foreground">{counts["no-crack"]}</span> · unlabeled{" "}
            <span className="font-semibold text-foreground">{counts.unlabeled}</span>
          </div>
          <div className="ml-auto flex flex-wrap gap-2">
            {(["all", ...LABELS] as const).map((f) => (
              <button
                key={f}
                onClick={() => setFilter(f)}
                className={`rounded-md border px-3 py-1.5 text-xs font-medium transition ${
                  filter === f
                    ? "border-primary bg-primary text-primary-foreground"
                    : "border-border hover:bg-muted"
                }`}
              >
                {f === "all" ? "All" : f}
              </button>
            ))}
          </div>
        </section>

        {/* Bulk actions */}
        {visible.length > 0 && (
          <section className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-muted/40 p-3 text-sm">
            <span className="font-medium">
              {selected.size} selected
            </span>
            <button
              onClick={selectAllVisible}
              className="rounded border border-border bg-background px-2 py-1 text-xs hover:bg-muted"
            >
              Select all visible
            </button>
            <button
              onClick={clearSelection}
              className="rounded border border-border bg-background px-2 py-1 text-xs hover:bg-muted"
            >
              Clear
            </button>
            <div className="ml-2 flex gap-2">
              {LABELS.map((l) => (
                <button
                  key={l}
                  onClick={() => bulkLabel(l)}
                  disabled={!selected.size}
                  className="rounded border border-border bg-background px-2 py-1 text-xs hover:bg-muted disabled:opacity-50"
                >
                  Set: {l}
                </button>
              ))}
            </div>
            <button
              onClick={bulkDelete}
              disabled={!selected.size}
              className="ml-auto rounded border border-destructive/50 bg-destructive/10 px-2 py-1 text-xs text-destructive hover:bg-destructive/20 disabled:opacity-50"
            >
              Delete selected
            </button>
          </section>
        )}

        {/* Grid */}
        {visible.length === 0 ? (
          <div className="rounded-lg border border-border p-12 text-center text-sm text-muted-foreground">
            {items.length === 0 ? "No images yet. Add some above." : "No images match this filter."}
          </div>
        ) : (
          <ul className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4">
            {visible.map((it) => {
              const isSel = selected.has(it.id);
              return (
                <li
                  key={it.id}
                  className={`group relative overflow-hidden rounded-lg border bg-card transition ${
                    isSel ? "border-primary ring-2 ring-primary/40" : "border-border"
                  }`}
                >
                  <button
                    onClick={() => toggleSelect(it.id)}
                    className="absolute left-2 top-2 z-10 rounded bg-background/80 px-1.5 py-0.5 text-xs backdrop-blur"
                  >
                    {isSel ? "✓" : "○"}
                  </button>
                  <div className="aspect-square w-full bg-muted">
                    <img
                      src={it.url}
                      alt={it.name}
                      className="h-full w-full object-cover"
                      loading="lazy"
                    />
                  </div>
                  <div className="space-y-2 p-2">
                    <p className="truncate text-xs" title={it.name}>
                      {it.name}
                    </p>
                    <p className="text-[10px] text-muted-foreground">{formatSize(it.size)}</p>
                    <select
                      value={it.label}
                      onChange={(e) => setLabel(it.id, e.target.value as Label)}
                      className="w-full rounded border border-border bg-background px-1.5 py-1 text-xs"
                    >
                      {LABELS.map((l) => (
                        <option key={l} value={l}>
                          {l}
                        </option>
                      ))}
                    </select>
                    <button
                      onClick={() => removeItem(it.id)}
                      className="w-full rounded border border-border px-1.5 py-1 text-xs hover:bg-muted"
                    >
                      Remove
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </main>
    </div>
  );
}

function LabelBadge({ label }: { label: Label }) {
  const cls =
    label === "crack"
      ? "bg-red-500/15 text-red-500 border-red-500/30"
      : label === "no-crack"
      ? "bg-emerald-500/15 text-emerald-500 border-emerald-500/30"
      : "bg-muted text-muted-foreground border-border";
  return (
    <span className={`rounded-full border px-2 py-0.5 text-xs font-medium ${cls}`}>{label}</span>
  );
}
