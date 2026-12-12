// Coverage ring: the circle around the subject split into sectors, filled as photos are taken
// from new directions. The heading comes from the device compass; without it, sectors fill in
// order so the ring still tracks progress.

export const SECTORS = 12;

export function normHeading(deg) {
  return ((deg % 360) + 360) % 360;
}

export function sectorOf(heading, sectors = SECTORS) {
  return Math.floor(normHeading(heading) / (360 / sectors)) % sectors;
}

/** Heading in degrees clockwise from north out of a deviceorientation event, or null. */
export function headingFromEvent(ev) {
  if (typeof ev.webkitCompassHeading === "number") return normHeading(ev.webkitCompassHeading);
  if (typeof ev.alpha === "number") return normHeading(360 - ev.alpha);
  return null;
}

export class Coverage {
  constructor(sectors = SECTORS) {
    this.sectors = sectors;
    this.filled = new Array(sectors).fill(false);
    this.heading = null;
  }

  setHeading(h) {
    this.heading = h == null ? null : normHeading(h);
  }

  /** Mark the sector for the current heading (or the next free one) and return its index. */
  mark() {
    let s = this.heading == null ? this.filled.findIndex((f) => !f) : sectorOf(this.heading, this.sectors);
    if (s < 0) s = 0;
    this.filled[s] = true;
    return s;
  }

  get count() {
    return this.filled.filter(Boolean).length;
  }

  get fraction() {
    return this.count / this.sectors;
  }

  /** The nearest empty sector to the current heading, or null when the ring is closed. */
  nextEmpty() {
    const from = this.heading == null ? 0 : sectorOf(this.heading, this.sectors);
    for (let d = 0; d < this.sectors; d++) {
      for (const s of [(from + d) % this.sectors, (from - d + this.sectors) % this.sectors]) {
        if (!this.filled[s]) return s;
      }
    }
    return null;
  }
}
