import { renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useLeaveGuard } from "./use-leave-guard";

function link(href: string, attrs: Record<string, string> = {}) {
  const a = document.createElement("a");
  a.href = href;
  for (const [k, v] of Object.entries(attrs)) a.setAttribute(k, v);
  a.textContent = "go";
  document.body.append(a);
  return a;
}

/** Whether the guard blocked the click. The link is then stopped either way (jsdom cannot navigate). */
function click(a: HTMLAnchorElement) {
  const e = new MouseEvent("click", { bubbles: true, cancelable: true, button: 0 });
  let reached = false;
  let blocked = false;
  a.addEventListener("click", (ev) => {
    reached = true; // the guard stops a blocked click before it gets here
    blocked = ev.defaultPrevented;
    ev.preventDefault();
  });
  a.dispatchEvent(e);
  return { defaultPrevented: !reached || blocked };
}

describe("useLeaveGuard", () => {
  afterEach(() => {
    document.body.innerHTML = "";
    vi.restoreAllMocks();
  });

  it("asks before unload only while active", () => {
    const { rerender, unmount } = renderHook(({ on }) => useLeaveGuard(on, "stay"), { initialProps: { on: true } });
    const ev = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(ev);
    expect(ev.defaultPrevented).toBe(true);

    rerender({ on: false });
    const after = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(after);
    expect(after.defaultPrevented).toBe(false);
    unmount();
  });

  it("blocks an in-app link when the visitor cancels, and lets it through when they confirm", () => {
    renderHook(() => useLeaveGuard(true, "Counting on GPU"));
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    expect(click(link("/history")).defaultPrevented).toBe(true);
    expect(confirm).toHaveBeenCalledWith("Counting on GPU");

    confirm.mockReturnValue(true);
    expect(click(link("/history")).defaultPrevented).toBe(false);
  });

  it("ignores new-tab, same-page and off-site links", () => {
    renderHook(() => useLeaveGuard(true, "stay"));
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    expect(click(link("/history", { target: "_blank" })).defaultPrevented).toBe(false);
    expect(click(link(`${window.location.pathname}#top`)).defaultPrevented).toBe(false);
    expect(click(link("https://elsewhere.example/")).defaultPrevented).toBe(false);
    expect(confirm).not.toHaveBeenCalled();
  });
});
