import type { MarkersDoc } from "@/lib/schemas/result";
import type { Detection, Vec3 } from "./model";

export type ViewMode = "sightings" | "merged";

export const MERGE_MS = 900;

export const easeInOutCubic = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

/** The counter shown at merge progress `p` (0 = every sighting, 1 = counted once). */
export const rollingCount = (sum: number, count: number, p: number) => Math.round(sum + (count - sum) * p);

/** Where each sighting starts (its own 3D position) and ends (the object it was merged into). */
export interface SightingPlan {
  from: Float32Array;
  to: Float32Array;
  n: number;
}

export function sightingPlan(markers: MarkersDoc["markers"], detections: Detection[]): SightingPlan {
  const byId = new Map(markers.map((m) => [m.id, m.xyz as Vec3]));
  const kept = detections.filter((d) => d.xyz && d.objectId !== null && byId.has(d.objectId));
  const from = new Float32Array(kept.length * 3);
  const to = new Float32Array(kept.length * 3);
  kept.forEach((d, i) => {
    const a = d.xyz as Vec3;
    const b = byId.get(d.objectId as number) as Vec3;
    for (let k = 0; k < 3; k++) {
      from[i * 3 + k] = a[k] as number;
      to[i * 3 + k] = b[k] as number;
    }
  });
  return { from, to, n: kept.length };
}

/**
 * Merge progress shared by the 3D viewer (reads `value` every frame) and the counter (subscribes).
 * Lives outside React state so a 900 ms tween never re-renders the page.
 */
export class MergeProgress {
  value: number;
  private listeners = new Set<(p: number) => void>();
  private raf = 0;

  constructor(initial: number) {
    this.value = initial;
  }

  subscribe(fn: (p: number) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private set(p: number) {
    this.value = p;
    this.listeners.forEach((fn) => fn(p));
  }

  /** Ease to `target` over `ms`; `instant` sets it at once. */
  animateTo(target: number, instant: boolean, ms = MERGE_MS) {
    cancelAnimationFrame(this.raf);
    if (instant || ms <= 0) return this.set(target);
    const from = this.value;
    const t0 = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, (now - t0) / ms);
      this.set(from + (target - from) * easeInOutCubic(t));
      if (t < 1) this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.listeners.clear();
  }
}
