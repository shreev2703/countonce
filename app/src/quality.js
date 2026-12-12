// Pure photo-quality checks on RGBA pixel data (ImageData.data layout). No DOM needed.

/** Convert RGBA to a luma array (Rec. 601). */
export function toGray(rgba, w, h) {
  const g = new Float32Array(w * h);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) {
    g[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
  }
  return g;
}

/** Variance of the 4-neighbour Laplacian: low values mean a blurry frame. */
export function blurScore(gray, w, h) {
  let sum = 0;
  let sumSq = 0;
  let n = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const l = 4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - w] - gray[i + w];
      sum += l;
      sumSq += l * l;
      n++;
    }
  }
  if (!n) return 0;
  const mean = sum / n;
  return sumSq / n - mean * mean;
}

/** Mean brightness (0-255) and the share of crushed-black / blown-white pixels. */
export function exposureStats(gray) {
  let sum = 0;
  let dark = 0;
  let bright = 0;
  for (const v of gray) {
    sum += v;
    if (v < 16) dark++;
    if (v > 240) bright++;
  }
  const n = gray.length || 1;
  return { mean: sum / n, darkFrac: dark / n, brightFrac: bright / n };
}

export const THRESHOLDS = { blur: 40, tooDark: 45, tooBright: 215, clipFrac: 0.45 };

/**
 * @returns {{ok: boolean, issues: string[], blur: number, mean: number}} issues are short,
 * user-facing sentences; `ok` is false when the photo should be retaken.
 */
export function assessFrame(rgba, w, h, t = THRESHOLDS) {
  const gray = toGray(rgba, w, h);
  const blur = blurScore(gray, w, h);
  const e = exposureStats(gray);
  const issues = [];
  if (blur < t.blur) issues.push("Too blurry. Hold still and tap again.");
  if (e.mean < t.tooDark || e.darkFrac > t.clipFrac) issues.push("Too dark. Find more light.");
  else if (e.mean > t.tooBright || e.brightFrac > t.clipFrac) issues.push("Too bright. Avoid glare.");
  return { ok: issues.length === 0, issues, blur, mean: e.mean };
}
