// Runtime settings: query string > localStorage > defaults. The API key lives only on the device.
const LS = "countonce.settings";

export function loadSettings(search = "", storage = globalThis.localStorage) {
  let saved = {};
  try {
    saved = JSON.parse(storage?.getItem(LS) ?? "{}");
  } catch {
    saved = {};
  }
  const q = new URLSearchParams(search);
  return {
    api: q.get("api") ?? saved.api ?? "/v1",
    root: q.get("root") ?? saved.root ?? "",
    web: q.get("web") ?? saved.web ?? "",
    key: q.get("key") ?? saved.key ?? "",
  };
}

export function saveSettings(s, storage = globalThis.localStorage) {
  storage?.setItem(LS, JSON.stringify(s));
}

/** Result page for a job on the CountOnce web app. */
export function resultUrl(web, jobId) {
  return `${web.replace(/\/$/, "")}/jobs/${encodeURIComponent(jobId)}`;
}
