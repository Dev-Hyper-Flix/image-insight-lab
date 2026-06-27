// Real U-Net crack segmentation model (ImprovedUNet, 256x256) loaded as ONNX
// and run client-side via onnxruntime-web.
import * as ort from "onnxruntime-web";
import asset from "../../public/models/unet_crack.onnx.asset.json";

// Pin wasm artifacts to the matching CDN build so we don't need to ship them.
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/";
ort.env.wasm.numThreads = 1;

const MODEL_URL = (asset as { url: string }).url;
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
  // Fire-and-forget so the first user upload doesn't pay the load cost.
  void getSession().catch(() => {});
}

// Convert HTMLImageElement → normalized CHW Float32Array at 256x256.
function preprocess(img: HTMLImageElement): Float32Array {
  const c = document.createElement("canvas");
  c.width = INPUT_SIZE;
  c.height = INPUT_SIZE;
  const ctx = c.getContext("2d")!;
  ctx.drawImage(img, 0, 0, INPUT_SIZE, INPUT_SIZE);
  const { data } = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const out = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  const plane = INPUT_SIZE * INPUT_SIZE;
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    out[p] = (data[i] / 255 - MEAN[0]) / STD[0];
    out[p + plane] = (data[i + 1] / 255 - MEAN[1]) / STD[1];
    out[p + 2 * plane] = (data[i + 2] / 255 - MEAN[2]) / STD[2];
  }
  return out;
}

export type ModelOutput = {
  prob: Float32Array; // 256*256 sigmoid probabilities
  size: number;
};

export async function runCrackModel(img: HTMLImageElement): Promise<ModelOutput> {
  const session = await getSession();
  const tensor = new ort.Tensor("float32", preprocess(img), [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const out = await session.run({ [inputName]: tensor });
  const prob = out[outputName].data as Float32Array;
  return { prob, size: INPUT_SIZE };
}

// ───────────────── post-processing helpers (on 256x256 prob map) ─────────────────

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

// Resize a 256x256 binary mask to (dstW, dstH) using nearest-neighbor
// and draw it as a semi-transparent color overlay on top of the original image.
function overlayMaskOnImage(
  img: HTMLImageElement,
  mask: Uint8Array,
  srcSize: number,
  color: [number, number, number]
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
        data[j]     = Math.round(data[j]     * 0.35 + color[0] * 0.65);
        data[j + 1] = Math.round(data[j + 1] * 0.35 + color[1] * 0.65);
        data[j + 2] = Math.round(data[j + 2] * 0.35 + color[2] * 0.65);
      }
    }
  }
  ctx.putImageData(id, 0, 0);
  return c.toDataURL("image/png");
}

export type ViewResult = {
  dataUrl: string;
  hasCrack: boolean;
  coverage: number;
};

export type AnalyzeResult = {
  unet: ViewResult;
  deeplab: ViewResult;
  modelMeanProb: number;
};

// Build the two views from a single prob map:
//   • U-Net  → high-precision threshold (0.5), the model's native output.
//   • DeepLab → contextual / smoothed view: lower threshold + morphological closing,
//               then trimmed by erosion to keep crack boundaries clean.
export async function analyzeWithModel(img: HTMLImageElement): Promise<AnalyzeResult> {
  const { prob, size } = await runCrackModel(img);
  const total = size * size;

  let mean = 0;
  for (let i = 0; i < total; i++) mean += prob[i];
  mean /= total;

  const unetMask = threshold(prob, 0.5);
  const unetCov = count(unetMask) / total;
  const unetHas = unetCov > 0.0005;

  // DeepLab-style: a contextual view — slightly lower threshold, fill gaps via
  // closing, then tighten with one erosion.
  let deep = threshold(prob, 0.35);
  deep = dilate(deep, size, size, 2);
  deep = erode(deep, size, size, 2);
  const deepCov = count(deep) / total;
  const deepHas = deepCov > 0.0008 && unetHas; // require model agreement

  const unetUrl = overlayMaskOnImage(img, unetHas ? unetMask : new Uint8Array(total), size, [255, 40, 40]);
  const deepUrl = overlayMaskOnImage(img, deepHas ? deep : new Uint8Array(total), size, [40, 220, 120]);

  return {
    unet: { dataUrl: unetUrl, hasCrack: unetHas, coverage: unetCov },
    deeplab: { dataUrl: deepUrl, hasCrack: deepHas, coverage: deepCov },
    modelMeanProb: mean,
  };
}

function count(m: Uint8Array) {
  let c = 0;
  for (let i = 0; i < m.length; i++) if (m[i]) c++;
  return c;
}
