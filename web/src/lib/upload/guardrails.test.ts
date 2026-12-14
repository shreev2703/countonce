import { render, screen } from "@testing-library/react";
import { createElement } from "react";
import { describe, expect, it } from "vitest";

import { CaptureGuide } from "@/components/new-job/capture-guide";
import { UploadLimits } from "@/components/new-job/upload-limits";

import { canSubmit, MAX_PHOTOS, MIN_PHOTOS, runPreflight, uploadLimits, type Env, type FileInfo } from "./preflight";

const env: Env = { online: true, hasCrypto: true, hasSlice: true };
const photos = (n: number): FileInfo[] =>
  Array.from({ length: n }, (_, i) => ({ name: `p${i}.jpg`, size: 2_000_000, width: 4000, height: 3000 }));
const count = (files: FileInfo[]) => runPreflight(files, env).find((c) => c.id === "count")!;

describe("photo-count limits (3 to 20, same as the API's default COUNTONCE_MIN/MAX_PHOTOS)", () => {
  it("uses 3 and 20", () => {
    expect([MIN_PHOTOS, MAX_PHOTOS]).toEqual([3, 20]);
  });

  it("fails below 3 photos with a fix", () => {
    const c = count(photos(2));
    expect(c.level).toBe("fail");
    expect(c.title).toBe("Only 2 photo(s)");
    expect(c.detail).toMatch(/at least 3 \(up to 20\)/);
    expect(canSubmit(runPreflight(photos(2), env))).toBe(false);
  });

  it("passes 3 to 20 photos", () => {
    for (const n of [3, 10, 20]) {
      expect(count(photos(n)).level).toBe("pass");
      expect(canSubmit(runPreflight(photos(n), env))).toBe(true);
    }
    expect(count(photos(3)).detail).toBe("Within the 3 to 20 photo limit.");
  });

  it("fails above 20 photos and says how many to remove", () => {
    const c = count(photos(23));
    expect(c.level).toBe("fail");
    expect(c.title).toBe("23 photos is too many");
    expect(c.detail).toMatch(/limit is 20 per count\. Remove 3/);
    expect(canSubmit(runPreflight(photos(21), env))).toBe(false);
  });

  it("keeps video working: one video alone passes, but the photo cap still applies", () => {
    const video = { name: "walk.mp4", size: 50_000_000 };
    expect(count([video]).level).toBe("pass");
    expect(count([video, ...photos(2)]).level).toBe("pass");
    expect(count([video, ...photos(21)]).level).toBe("fail");
  });

  it("asks for 3 to 20 photos when nothing is picked", () => {
    expect(count([]).detail).toBe("Pick 3 to 20 photos, or one video that walks around the objects.");
  });
});

describe("stated limits", () => {
  it("lists static scenes, the photo range, the time and what moves", () => {
    const texts = uploadLimits({ video: true, inviteOnly: false }).map((l) => l.text);
    expect(texts).toEqual([
      "Static scenes only: nothing should move between photos.",
      "3 to 20 photos per count (or one video).",
      "A count takes about a minute, a few more if the GPU has to start up.",
      "Moving people, animals or cars are not supported.",
    ]);
  });

  it("drops the video note when video is not accepted and adds the invite line when invite-only", () => {
    const l = uploadLimits({ video: false, inviteOnly: true });
    expect(l.find((x) => x.id === "photos")!.text).toBe("3 to 20 photos per count.");
    expect(l.at(-1)!.text).toMatch(/invite-only/);
  });

  it("renders under a 'Before you start' heading", () => {
    render(createElement(UploadLimits, {}));
    expect(screen.getByRole("heading", { name: "Before you start" })).toBeInTheDocument();
    expect(screen.getByText("3 to 20 photos per count (or one video).")).toBeInTheDocument();
    expect(screen.getByText("Moving people, animals or cars are not supported.")).toBeInTheDocument();
    expect(screen.queryByText(/invite-only/)).toBeNull();
  });

  it("capture guide agrees with the limits", () => {
    render(createElement(CaptureGuide));
    expect(screen.getByTestId("capture-guide").textContent).toContain("Take 3 to 20 photos");
    expect(screen.getByTestId("capture-guide").textContent).not.toContain("about 20");
  });
});
