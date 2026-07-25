// Canvas/ImageData ports of the OpenCV calls used in the Streamlit app's
// analyze() preprocessing step (app.py):
//   1. cv2.GaussianBlur(smooth, (kernel|1, kernel|1), sigma)
//   2. cv2.bilateralFilter(smooth, d, sigmaColor, sigmaSpace)
//   3. cv2.medianBlur(smooth, ksize)
//   4. unsharp_mask(): orig + amount * (orig - GaussianBlur(orig, (0,0), radius)), amount capped at 1.5
//
// The Python version runs these on a single grayscale channel; here they run
// per-RGB-channel (with alpha untouched) since the model needs a 3-channel
// image, but the kernel math, defaults, and step order are the same.

function gaussianKernel1D(radius: number, sigma: number): number[] {
  const size = radius * 2 + 1;
  const kernel = new Array<number>(size);
  const s2 = 2 * sigma * sigma;
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / s2);
    kernel[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < size; i++) kernel[i] /= sum;
  return kernel;
}

/**
 * kernelSize <= 0 mirrors cv2.GaussianBlur(img, (0, 0), sigma): kernel size is
 * derived from sigma alone (used by the unsharp-mask blur step).
 */
export function applyGaussianBlur(imgData: ImageData, kernelSize: number, sigma: number): ImageData {
  let radius: number;
  let effectiveSigma: number;
  if (kernelSize > 0) {
    const k = kernelSize % 2 === 0 ? kernelSize + 1 : kernelSize; // mirrors `p["g_kernel"] | 1`
    radius = (k - 1) / 2;
    effectiveSigma = sigma > 0 ? sigma : 0.3 * (radius - 1) + 0.8; // OpenCV's default-sigma formula
  } else {
    radius = Math.max(1, Math.round(sigma * 3));
    effectiveSigma = Math.max(0.1, sigma);
  }
  const kernel = gaussianKernel1D(radius, effectiveSigma);
  const { width: w, height: h, data } = imgData;

  const tmp = new Float32Array(data.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let r = 0, g = 0, b = 0;
      for (let i = -radius; i <= radius; i++) {
        const xx = Math.min(w - 1, Math.max(0, x + i));
        const idx = (y * w + xx) * 4;
        const wgt = kernel[i + radius];
        r += data[idx] * wgt;
        g += data[idx + 1] * wgt;
        b += data[idx + 2] * wgt;
      }
      const o = (y * w + x) * 4;
      tmp[o] = r; tmp[o + 1] = g; tmp[o + 2] = b; tmp[o + 3] = data[o + 3];
    }
  }

  const out = new Uint8ClampedArray(data.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let r = 0, g = 0, b = 0;
      for (let i = -radius; i <= radius; i++) {
        const yy = Math.min(h - 1, Math.max(0, y + i));
        const idx = (yy * w + x) * 4;
        const wgt = kernel[i + radius];
        r += tmp[idx] * wgt;
        g += tmp[idx + 1] * wgt;
        b += tmp[idx + 2] * wgt;
      }
      const o = (y * w + x) * 4;
      out[o] = r; out[o + 1] = g; out[o + 2] = b; out[o + 3] = tmp[o + 3];
    }
  }
  return new ImageData(out, w, h);
}

/** Port of cv2.bilateralFilter(smooth, d, sigmaColor, sigmaSpace). */
export function applyBilateralFilter(
  imgData: ImageData,
  diameter: number,
  sigmaColor: number,
  sigmaSpace: number
): ImageData {
  const d = diameter % 2 === 0 ? diameter + 1 : diameter;
  const radius = (d - 1) / 2;
  const { width: w, height: h, data } = imgData;
  const out = new Uint8ClampedArray(data.length);

  const spaceCoeff = -0.5 / (sigmaSpace * sigmaSpace);
  const colorCoeff = -0.5 / (sigmaColor * sigmaColor);

  const spatialWeights: number[] = [];
  const offsets: Array<[number, number]> = [];
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      spatialWeights.push(Math.exp((dx * dx + dy * dy) * spaceCoeff));
      offsets.push([dx, dy]);
    }
  }

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const ci = (y * w + x) * 4;
      const cr = data[ci], cg = data[ci + 1], cb = data[ci + 2];
      let sumR = 0, sumG = 0, sumB = 0, sumW = 0;
      for (let k = 0; k < offsets.length; k++) {
        const [dx, dy] = offsets[k];
        const xx = Math.min(w - 1, Math.max(0, x + dx));
        const yy = Math.min(h - 1, Math.max(0, y + dy));
        const ni = (yy * w + xx) * 4;
        const nr = data[ni], ng = data[ni + 1], nb = data[ni + 2];
        const colorDist2 = (nr - cr) ** 2 + (ng - cg) ** 2 + (nb - cb) ** 2;
        const weight = spatialWeights[k] * Math.exp(colorDist2 * colorCoeff);
        sumR += nr * weight;
        sumG += ng * weight;
        sumB += nb * weight;
        sumW += weight;
      }
      out[ci] = sumW > 0 ? sumR / sumW : cr;
      out[ci + 1] = sumW > 0 ? sumG / sumW : cg;
      out[ci + 2] = sumW > 0 ? sumB / sumW : cb;
      out[ci + 3] = data[ci + 3];
    }
  }
  return new ImageData(out, w, h);
}

/**
 * Port of unsharp_mask(): sharpened = orig + amount * (orig - blurred),
 * amount hard-capped at 1.5 to avoid oversharpening halos (same cap as app.py).
 */
export function applyUnsharpMask(imgData: ImageData, amount: number, radius: number): ImageData {
  const capped = Math.min(1.5, Math.max(0, amount));
  const blurred = applyGaussianBlur(imgData, 0, radius);
  const { width: w, height: h, data } = imgData;
  const out = new Uint8ClampedArray(data.length);
  for (let i = 0; i < data.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      out[i + c] = data[i + c] + capped * (data[i + c] - blurred.data[i + c]);
    }
    out[i + 3] = data[i + 3];
  }
  return new ImageData(out, w, h);
}

/**
 * Port of cv2.medianBlur(gray, ksize). Rank-order filter — replaces each
 * pixel with the median of its neighbourhood, per channel. Best against
 * impulse/salt-and-pepper noise; unlike Gaussian/bilateral it introduces no
 * new intensity values, so it doesn't smear a thin crack the way averaging
 * filters can. Mirrors app.py's median_denoise().
 */
export function applyMedianFilter(imgData: ImageData, ksize: number): ImageData {
  const k = ksize % 2 === 0 ? ksize + 1 : ksize;
  const radius = (k - 1) / 2;
  const { width: w, height: h, data } = imgData;
  const out = new Uint8ClampedArray(data.length);

  const windowVals: number[] = new Array(k * k);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) {
        let n = 0;
        for (let dy = -radius; dy <= radius; dy++) {
          const yy = Math.min(h - 1, Math.max(0, y + dy));
          for (let dx = -radius; dx <= radius; dx++) {
            const xx = Math.min(w - 1, Math.max(0, x + dx));
            windowVals[n++] = data[(yy * w + xx) * 4 + c];
          }
        }
        const sorted = windowVals.slice(0, n).sort((a, b) => a - b);
        const mid = Math.floor(n / 2);
        out[o + c] = n % 2 ? sorted[mid] : Math.round((sorted[mid - 1] + sorted[mid]) / 2);
      }
      out[o + 3] = data[o + 3];
    }
  }
  return new ImageData(out, w, h);
}

export type DenoiseParams = {
  gaussianOn: boolean;
  gKernel: number;
  gSigma: number;
  bilateralOn: boolean;
  bD: number;
  bSigmaColor: number;
  bSigmaSpace: number;
  medianOn: boolean;
  medianK: number;
  sharpenOn: boolean;
  sharpenAmount: number;
  sharpenRadius: number;
};

// Same defaults as app.py's sidebar. NOTE: gSigma was 1.4 here previously —
// that was the pre-fix Python default too. app.py has since been updated to
// 0.8 after we found 1.4 (plus a full denoise stack) was eroding 1-3px thin
// cracks; this port was out of sync with that fix until now. Median filter
// defaults to off, matching app.py (stacking multiple smoothing passes is
// what fragments thin cracks — pick one).
export const DEFAULT_DENOISE: DenoiseParams = {
  gaussianOn: true,
  gKernel: 5,
  gSigma: 0.8,
  bilateralOn: false,
  bD: 5,
  bSigmaColor: 20,
  bSigmaSpace: 20,
  medianOn: false,
  medianK: 3,
  sharpenOn: false,
  sharpenAmount: 0.5,
  sharpenRadius: 3,
};

/** Applies Gaussian blur -> Bilateral filter -> Median filter -> Unsharp mask,
 * in that order, matching app.py's analyze() denoising chain. */
export function applyDenoisePipeline(imgData: ImageData, p: DenoiseParams): ImageData {
  let out = imgData;
  if (p.gaussianOn) out = applyGaussianBlur(out, p.gKernel, p.gSigma);
  if (p.bilateralOn) out = applyBilateralFilter(out, p.bD, p.bSigmaColor, p.bSigmaSpace);
  if (p.medianOn) out = applyMedianFilter(out, p.medianK);
  if (p.sharpenOn) out = applyUnsharpMask(out, p.sharpenAmount, p.sharpenRadius);
  return out;
}
