/**
 * In-page smooth scrolling that animates for every visitor.
 *
 * Chromium turns native `scrollTo({ behavior: "smooth" })` into an instant jump when the OS asks for
 * reduced motion (Windows "Animation effects" off), so the site drives the glide itself: an eased
 * scroll, frame by frame, whose length grows with the distance but stays short. A visitor's wheel,
 * touch, key or pointer cancels it at once, and so does any scroll it did not make itself (a
 * scrollbar drag, a hash jump, another script), so it never fights them.
 */
const easeInOutCubic = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

/** Glide length for a distance in px: 320 ms for a nudge, up to 900 ms for a long jump. */
export function glideDuration(distance: number): number {
  return Math.round(Math.min(900, Math.max(320, 260 + Math.sqrt(Math.abs(distance)) * 6)));
}

const INTERRUPTS = ["wheel", "touchstart", "keydown", "pointerdown"] as const;

let active: { cancel: () => void } | null = null;

/** True while a glide started here is still moving the page. */
export const gliding = () => active !== null;

/** Scroll the window to `top`; resolves when the glide lands or is cut short. */
export function glideTo(top: number): Promise<void> {
  active?.cancel();
  const max = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
  const target = Math.min(max, Math.max(0, Math.round(top)));
  const from = window.scrollY;
  if (Math.abs(target - from) < 1) return Promise.resolve();
  const duration = glideDuration(target - from);
  return new Promise((resolve) => {
    let raf = 0;
    const self = {
      cancel: () => {
        cancelAnimationFrame(raf);
        for (const e of INTERRUPTS) window.removeEventListener(e, self.cancel);
        if (active === self) active = null;
        resolve();
      },
    };
    active = self;
    for (const e of INTERRUPTS) window.addEventListener(e, self.cancel, { passive: true });
    const t0 = performance.now();
    let last = from;
    const step = (now: number) => {
      // Someone else moved the page since the last frame: theirs wins.
      if (Math.abs(window.scrollY - last) > 1) return self.cancel();
      const t = Math.min(1, (now - t0) / duration);
      window.scrollTo({ top: Math.round(from + (target - from) * easeInOutCubic(t)), behavior: "instant" });
      last = window.scrollY;
      if (t < 1) raf = requestAnimationFrame(step);
      else self.cancel();
    };
    raf = requestAnimationFrame(step);
  });
}
