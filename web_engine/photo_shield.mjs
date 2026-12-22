// Anti-stolen/duplicate-photo shield — browser/Node twin of
// src/vision/photo_shield.py. Pure ES module, zero dependencies.
//
// BIT-A-BIT parity contract with the Python implementation:
//   * Rec.601 luma (0.299/0.587/0.114) at full resolution;
//   * box resize of the luma plane: cell = mean of rows/cols in
//     [int(i*step), int((i+1)*step)) — non-empty for downscale factors >= 8;
//   * 32x32 orthonormal type-II DCT: coeffs = M * g * M^T computed as
//     temp = M*g then coeffs = temp * M^T, in row-major float64 order, so
//     every intermediate sum matches NumPy's `M @ g @ M.T` exactly;
//   * top-left 8x8 block minus DC: bit = coeff > mean(63 AC coeffs);
//   * dHash: 8x9 box-resized luma, bit = gray[r][c] < gray[r][c+1];
//   * 64-bit hashes as 16-char lowercase hex.
//
// Works in Node.js (v16+) and in the browser. Canvas/ImageData helpers at
// the bottom; core functions take {width, height, rgb}, where rgb is a
// Uint8/Uint8ClampedArray of length width*height*3 (RGB triplets).

export const HASH_INPUT = 32;

let DCT_MAT = null;

function dctMatrix(n = HASH_INPUT) {
  if (DCT_MAT && DCT_MAT.length === n * n) return DCT_MAT;
  // M[k, i] = scale_k * cos(pi*(2i+1)*k/(2n)) — freq k on ROWS, spatial i on
  // COLS; matches NumPy `_dct_matrix` (scipy dct norm='ortho' on both axes).
  const mat = new Float64Array(n * n);
  for (let k = 0; k < n; k++) {
    const scale = k === 0 ? Math.sqrt(1.0 / n) : Math.sqrt(2.0 / n);
    for (let i = 0; i < n; i++) {
      mat[k * n + i] = scale * Math.cos((Math.PI * (2 * i + 1) * k) / (2 * n));
    }
  }
  DCT_MAT = mat;
  return mat;
}

function lumaPlane({ width, height, rgb }) {
  const lum = new Float64Array(width * height);
  for (let p = 0, q = 0; p < width * height; p++, q += 3) {
    lum[p] = 0.299 * rgb[q] + 0.587 * rgb[q + 1] + 0.114 * rgb[q + 2];
  }
  return lum;
}

// Box resize of a Float64 luma plane to outW x outH (mean over
// [int(i*w/outW), int((i+1)*w/outW)) windows; requires w/outW >= 1).
function boxResize(lum, width, height, outW, outH) {
  const out = new Float64Array(outW * outH);
  const cw = width / outW;
  const ch = height / outH;
  for (let gy = 0; gy < outH; gy++) {
    let y0 = Math.floor(gy * ch);
    let y1 = Math.floor((gy + 1) * ch);
    if (y1 <= y0) y1 = y0 + 1;
    for (let gx = 0; gx < outW; gx++) {
      let x0 = Math.floor(gx * cw);
      let x1 = Math.floor((gx + 1) * cw);
      if (x1 <= x0) x1 = x0 + 1;
      let sum = 0;
      let count = 0;
      for (let y = y0; y < y1; y++) {
        const row = y * width;
        for (let x = x0; x < x1; x++) {
          sum += lum[row + x];
          count += 1;
        }
      }
      out[gy * outW + gx] = sum / count;
    }
  }
  return out;
}

function meanF(a) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i];
  return s / a.length;
}

// coeffs = (M * g) * M^T with the exact order NumPy uses for
// `M @ g @ M.T` of C-contiguous float64 arrays.
function dct32(gray32) {
  const n = HASH_INPUT;
  const m = dctMatrix(n);
  const temp = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let acc = 0;
      for (let k = 0; k < n; k++) acc += m[i * n + k] * gray32[k * n + j];
      temp[i * n + j] = acc;
    }
  }
  const coeffs = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let acc = 0;
      for (let k = 0; k < n; k++) acc += temp[i * n + k] * m[j * n + k];
      coeffs[i * n + j] = acc;
    }
  }
  return coeffs;
}

function bitsToHex(bits) {
  let hex = "";
  for (let i = 0; i < 64; i += 4) {
    hex = hex + (((bits[i] << 3) | (bits[i + 1] << 2) |
                  (bits[i + 2] << 1) | bits[i + 3]) >>> 0).toString(16);
  }
  return hex;
}

export function phashBits(gray32) {
  const coeffs = dct32(gray32);
  const flat = [];
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) flat.push(coeffs[y * 32 + x]);
  const ac = flat.slice(1);
  const meanAc = meanF(ac);
  // 63 AC bits + forced DC=1 (imagehash ordering; constant bit, distance-neutral)
  return ac.map((v) => (v > meanAc ? 1 : 0)).concat([1]);
}

export function dhashBits(gray8x9) {
  const bits = [];
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      bits.push(gray8x9[r * 9 + c] < gray8x9[r * 9 + c + 1] ? 1 : 0);
    }
  }
  return bits;
}

export function phashDhashRgb(img) {
  const lum = lumaPlane(img);
  const w = img.width, h = img.height;
  const gray32 = boxResize(lum, w, h, HASH_INPUT, HASH_INPUT);
  const pBits = phashBits(gray32);
  const gray89 = boxResize(lum, w, h, 9, 8);
  const dBits = dhashBits(gray89);
  return { phash: bitsToHex(pBits), dhash: bitsToHex(dBits) };
}

export function phashRgb(img) {
  return phashDhashRgb(img).phash;
}

export function hammingHex(a, b) {
  const xa = BigInt("0x" + a);
  const xb = BigInt("0x" + b);
  let x = xa ^ xb;
  let count = 0;
  while (x > 0n) {
    count += Number(x & 1n);
    x >>= 1n;
  }
  return count;
}

export function hammingBits(a, b) {
  let count = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) count += 1;
  return count;
}

// --- browser helpers (guarded so Node import never needs DOM) -----------
export async function loadImageDataCanvas(src) {
  // src: <img>/<canvas>/ImageBitmap-like; returns {width,height,rgb}
  if (typeof document === "undefined") {
    throw new Error("document not available — pass raw {width,height,rgb} instead");
  }
  const canvas = document.createElement("canvas");
  canvas.width = src.naturalWidth ?? src.width;
  canvas.height = src.naturalHeight ?? src.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(src, 0, 0);
  return imageDataToRgb(ctx.getImageData(0, 0, canvas.width, canvas.height));
}

export function imageDataToRgb(imageData) {
  const { width, height, data } = imageData; // RGBA from canvas
  const rgb = new Uint8Array(width * height * 3);
  for (let p = 0, q = 0; p < width * height; p++, q += 4) {
    rgb[p * 3] = data[q];
    rgb[p * 3 + 1] = data[q + 1];
    rgb[p * 3 + 2] = data[q + 2];
  }
  return { width, height, rgb };
}

export function phashDhashCanvas(src) {
  return loadImageDataCanvas(src).then(phashDhashRgb);
}
