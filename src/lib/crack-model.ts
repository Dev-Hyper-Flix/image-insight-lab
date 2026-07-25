// Real U-Net crack segmentation model (ImprovedUNet, 256x256) loaded as ONNX
// and run client-side via onnxruntime-web.
import * as ort from "onnxruntime-web";
import { applyDenoisePipeline, DEFAULT_DENOISE, type DenoiseParams } from "./image-preprocess";
import modelAsset from "../assets/unet_crack.onnx.asset.json";

export type { DenoiseParams };
export { DEFAULT_DENOISE };

// Pin wasm artifacts to the matching CDN build so we don't need to ship them.
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/";
ort.env.wasm.numThreads = 1;

// The uploaded onnx weights (~39MB) are served from the Lovable asset CDN.
// Override with VITE_MODEL_URL if you host it elsewhere (e.g. /unet_crack.onnx from public/).
const MODEL_URL =
  (import.meta.env.VITE_MODEL_URL as string | undefined) ?? modelAsset.url;
const INPUT_SIZE = 256;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

let sessionPromise: Promise<ort.InferenceSession> | null = null;
function getSession() {
  if (!sessionPromise) {
    sessionPromise = ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  }
  return sessionPromise;
}

export function warmupModel() {
  void getSession().catch(() => {});
}

// Returns { tensor, preprocessedImageData } so callers can also render the
// preprocessed frame (the middle image in the reference layout).
function preprocess(
  img: HTMLImageElement,
  denoise: DenoiseParams,
): { tensor: Float32Array; preprocessed: ImageData } {
  const c = document.createElement("canvas");
  c.width = INPUT_SIZE;
  c.height = INPUT_SIZE;
  const ctx = c.getContext("2d")!;
  ctx.drawImage(img, 0, 0, INPUT_SIZE, INPUT_SIZE);
  const preprocessed = applyDenoisePipeline(
    ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE),
    denoise,
  );
  const { data } = preprocessed;
  const out = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  const plane = INPUT_SIZE * INPUT_SIZE;
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    out[p] = (data[i] / 255 - MEAN[0]) / STD[0];
    out[p + plane] = (data[i + 1] / 255 - MEAN[1]) / STD[1];
    out[p + 2 * plane] = (data[i + 2] / 255 - MEAN[2]) / STD[2];
  }
  return { tensor: out, preprocessed };
}

export type ModelOutput = {
  prob: Float32Array;
  size: number;
  preprocessed: ImageData;
};

export async function runCrackModel(
  img: HTMLImageElement,
  denoise: DenoiseParams = DEFAULT_DENOISE,
): Promise<ModelOutput> {
  const session = await getSession();
  const { tensor, preprocessed } = preprocess(img, denoise);
  const t = new ort.Tensor("float32", tensor, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const out = await session.run({ [inputName]: t });
  let prob = out[outputName].data as Float32Array;
  // Model may return logits — apply sigmoid if values fall outside [0,1].
  let needSig = false;
  for (let i = 0; i < prob.length; i += 4096) {
    if (prob[i] < 0 || prob[i] > 1) { needSig = true; break; }
  }
  if (needSig) {
    const s = new Float32Array(prob.length);
    for (let i = 0; i < prob.length; i++) s[i] = 1 / (1 + Math.exp(-prob[i]));
    prob = s;
  }
  return { prob, size: INPUT_SIZE, preprocessed };
}

// ───────────────── post-processing helpers ─────────────────

function threshold(prob: Float32Array, t: number): Uint8Array {
  const m = new Uint8Array(prob.length);
  for (let i = 0; i < prob.length; i++) m[i] = prob[i] >= t ? 1 : 0;
  return m;
}

function dilate(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  let cur = mask;
  for (let s = 0; s < r; s++) {
    const next = new Uint8Array(cur.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (cur[i]) { next[i] = 1; continue; }
        if (
          (x > 0 && cur[i - 1]) || (x < w - 1 && cur[i + 1]) ||
          (y > 0 && cur[i - w]) || (y < h - 1 && cur[i + w])
        ) next[i] = 1;
      }
    }
    cur = next;
  }
  return cur;
}

function erode(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  let cur = mask;
  for (let s = 0; s < r; s++) {
    const next = new Uint8Array(cur.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (!cur[i]) continue;
        if (x === 0 || x === w - 1 || y === 0 || y === h - 1) continue;
        if (cur[i - 1] && cur[i + 1] && cur[i - w] && cur[i + w]) next[i] = 1;
      }
    }
    cur = next;
  }
  return cur;
}

// ───────────────── rendering ─────────────────

function imageDataToUrl(id: ImageData): string {
  const c = document.createElement("canvas");
  c.width = id.width;
  c.height = id.height;
  c.getContext("2d")!.putImageData(id, 0, 0);
  return c.toDataURL("image/png");
}

// Colored overlay: draws `mask` (256x256) over the original image using `color`.
function overlayMaskOnImage(
  img: HTMLImageElement,
  mask: Uint8Array,
  srcSize: number,
  color: [number, number, number],
): string {
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  ctx.drawImage(img, 0, 0, w, h);
  const id = ctx.getImageData(0, 0, w, h);
  const data = id.data;
  const sx = srcSize / w;
  const sy = srcSize / h;
  for (let y = 0; y < h; y++) {
    const my = Math.min(srcSize - 1, Math.floor(y * sy));
    for (let x = 0; x < w; x++) {
      const mx = Math.min(srcSize - 1, Math.floor(x * sx));
      if (mask[my * srcSize + mx]) {
        const j = (y * w + x) * 4;
        data[j]     = Math.round(data[j]     * 0.30 + color[0] * 0.70);
        data[j + 1] = Math.round(data[j + 1] * 0.30 + color[1] * 0.70);
        data[j + 2] = Math.round(data[j + 2] * 0.30 + color[2] * 0.70);
      }
    }
  }
  ctx.putImageData(id, 0, 0);
  return c.toDataURL("image/png");
}

// Grayscale probability heatmap (0-1 → 0-255), same as the "Prediction
// Probability Heatmap" pane in the reference.
function probToHeatmapUrl(prob: Float32Array, size: number): string {
  const id = new ImageData(size, size);
  for (let i = 0, j = 0; i < prob.length; i++, j += 4) {
    const v = Math.max(0, Math.min(1, prob[i]));
    const g = Math.round(v * 255);
    id.data[j] = g;
    id.data[j + 1] = g;
    id.data[j + 2] = g;
    id.data[j + 3] = 255;
  }
  return imageDataToUrl(id);
}

// Binary black/white thresholded mask (white = crack).
function maskToBwUrl(mask: Uint8Array, size: number): string {
  const id = new ImageData(size, size);
  for (let i = 0, j = 0; i < mask.length; i++, j += 4) {
    const g = mask[i] ? 255 : 0;
    id.data[j] = g;
    id.data[j + 1] = g;
    id.data[j + 2] = g;
    id.data[j + 3] = 255;
  }
  return imageDataToUrl(id);
}

export type ViewResult = {
  overlayUrl: string;   // colored crack overlay on original
  heatmapUrl: string;   // grayscale probability heatmap
  maskUrl: string;      // black/white thresholded mask
  hasCrack: boolean;
  coverage: number;
  threshold: number;
};

export type AnalyzeResult = {
  preprocessedUrl: string;   // the middle "Preprocessed Image" tile
  unet: ViewResult;
  deeplab: ViewResult;
  modelMeanProb: number;
};

export async function analyzeWithModel(
  img: HTMLImageElement,
  denoise: DenoiseParams = DEFAULT_DENOISE,
): Promise<AnalyzeResult> {
  const { prob, size, preprocessed } = await runCrackModel(img, denoise);
  const total = size * size;

  let mean = 0;
  for (let i = 0; i < total; i++) mean += prob[i];
  mean /= total;

  // U-Net: strict 0.5 threshold, native output.
  const unetT = 0.5;
  const unetMask = threshold(prob, unetT);
  const unetCov = count(unetMask) / total;
  const unetHas = unetCov > 0.0005;

  // DeepLab-style: lower threshold + closing (dilate → erode) for context.
  const deepT = 0.35;
  let deep = threshold(prob, deepT);
  deep = dilate(deep, size, size, 2);
  deep = erode(deep, size, size, 2);
  const deepCov = count(deep) / total;
  const deepHas = deepCov > 0.0008 && unetHas;

  const emptyMask = new Uint8Array(total);

  return {
    preprocessedUrl: imageDataToUrl(preprocessed),
    unet: {
      overlayUrl: overlayMaskOnImage(img, unetHas ? unetMask : emptyMask, size, [255, 40, 40]),
      heatmapUrl: probToHeatmapUrl(prob, size),
      maskUrl: maskToBwUrl(unetHas ? unetMask : emptyMask, size),
      hasCrack: unetHas,
      coverage: unetCov,
      threshold: unetT,
    },
    deeplab: {
      overlayUrl: overlayMaskOnImage(img, deepHas ? deep : emptyMask, size, [40, 220, 120]),
      heatmapUrl: probToHeatmapUrl(prob, size),
      maskUrl: maskToBwUrl(deepHas ? deep : emptyMask, size),
      hasCrack: deepHas,
      coverage: deepCov,
      threshold: deepT,
    },
    modelMeanProb: mean,
  };
}

function count(m: Uint8Array) {
  let c = 0;
  for (let i = 0; i < m.length; i++) if (m[i]) c++;
  return c;
}
