/**
 * The /new form's "Do not count" box: one phrase per line or comma-separated. Trimmed, blanks and
 * repeats (ignoring case) dropped, so "thermos, metal bottle\ntumbler" is three phrases. Matches
 * `clean_exclusions` in countonce/detect/prompts.py.
 */
export const MAX_EXCLUSIONS = 10; // deploy/modal_worker.py MAX_EXCLUSIONS
export const MAX_EXCLUSION_CHARS = 80;

export function parseExclusions(text: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const part of text.split(/[\n,;]/)) {
    const t = part.split(/\s+/).filter(Boolean).join(" ").replace(/^[\s.,;]+|[\s.,;]+$/g, "");
    const key = t.toLocaleLowerCase();
    if (t && !seen.has(key)) {
      seen.add(key);
      out.push(t);
    }
  }
  return out;
}

/** A problem to show before sending, or null when the list is within the worker's limits. */
export function exclusionProblem(list: string[]): string | null {
  if (list.length > MAX_EXCLUSIONS) return `List at most ${MAX_EXCLUSIONS} things not to count (you have ${list.length}).`;
  const long = list.find((x) => x.length > MAX_EXCLUSION_CHARS);
  return long ? `Keep each thing not to count under ${MAX_EXCLUSION_CHARS} characters ("${long.slice(0, 20)}…").` : null;
}

/** True when the user asked to exclude something but the result says nothing was applied. */
export function exclusionsDropped(asked: string[], applied: string[]): boolean {
  return asked.length > 0 && applied.length === 0;
}
