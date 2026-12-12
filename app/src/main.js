import { SessionApi } from "./api.js";
import { Coverage, SECTORS, headingFromEvent, sectorOf } from "./coverage.js";
import { loadSettings, resultUrl, saveSettings } from "./config.js";
import { suggestNextView } from "./nbv.js";
import { assessFrame } from "./quality.js";
import { CollectionStore, newKv } from "./collections.js";
import { IdbStore, MemoryStore, UploadQueue } from "./queue.js";

const $ = (id) => document.getElementById(id);
const MAX_SIDE = 1600;
const SESSION_KEY = "countonce.session";

const settings = loadSettings(location.search);
const cov = new Coverage();
const state = {
  api: null,
  session: { id: null, prompt: "", exemplar: null },
  photos: 0,
  pending: null, // frame held for quality / exemplar review
  lastJob: null,
  hintJob: null,
  polling: false,
  stream: null,
};

// ---- screens ------------------------------------------------------------------------------
function show(name) {
  for (const id of ["start", "cam", "exemplar"]) $(id).hidden = id !== name;
}

function setHint(text, arrowDeg = null) {
  $("hint-text").textContent = text;
  $("arrow").style.transform = arrowDeg == null ? "" : `rotate(${arrowDeg}deg)`;
}

// ---- coverage ring ------------------------------------------------------------------------
function drawRing() {
  const step = 360 / SECTORS;
  const here = cov.heading == null ? -1 : sectorOf(cov.heading);
  const at = (deg, r = 50) => {
    const a = ((deg - 90) * Math.PI) / 180;
    return `${(r * Math.cos(a)).toFixed(2)} ${(r * Math.sin(a)).toFixed(2)}`;
  };
  $("ring").innerHTML = cov.filled
    .map((on, i) => {
      const a0 = i * step + 2;
      const a1 = (i + 1) * step - 2;
      const cls = `${on ? "on" : ""} ${i === here ? "here" : ""}`.trim();
      return `<path data-sector="${i}" class="${cls}" d="M ${at(a0)} A 50 50 0 0 1 ${at(a1)}"/>`;
    })
    .join("");
  $("ring").dataset.filled = String(cov.count);
}

function onOrientation(ev) {
  const h = headingFromEvent(ev);
  if (h == null) return;
  cov.setHeading(h);
  drawRing();
}

// ---- queue --------------------------------------------------------------------------------
const queue = new UploadQueue({
  store: typeof indexedDB === "undefined" ? new MemoryStore() : new IdbStore(),
  send: async (item) => {
    if (!state.session.id) {
      const s = await state.api.createSession({ prompt: state.session.prompt, exemplar: state.session.exemplar });
      state.session.id = s.id;
      localStorage.setItem(SESSION_KEY, JSON.stringify(state.session));
    }
    return state.api.addPhoto(state.session.id, item.blob);
  },
  onChange: ({ pending, failures }) => {
    const offline = failures > 0 || !navigator.onLine;
    $("net").hidden = !(offline || pending > 0);
    $("net").textContent = offline ? `Offline: ${pending} photo${pending === 1 ? "" : "s"} waiting` : `Sending ${pending}…`;
    $("net").dataset.state = offline ? "offline" : "sending";
  },
  onSent: (_item, res) => {
    if (res?.recount_job_id) {
      state.lastJob = res.recount_job_id;
      poll();
    }
  },
  onDropped: (_item, err) => setHint(`A photo was rejected: ${err.message}${err.tip ? ` ${err.tip}` : ""}`),
});
window.addEventListener("online", () => queue.kick());

// ---- live count + next-view hint ----------------------------------------------------------
async function poll() {
  if (state.polling || !state.session.id) return;
  state.polling = true;
  try {
    for (let i = 0; i < 120; i++) {
      let s;
      try {
        s = await state.api.getSession(state.session.id);
      } catch {
        await new Promise((r) => setTimeout(r, 1500));
        continue;
      }
      const latest = s.latest;
      if (latest?.status === "done" && latest.result?.count != null) {
        const r = latest.result;
        const range = r.interval?.low != null ? ` (${Math.round(r.interval.low)}-${Math.round(r.interval.high)})` : "";
        $("count-chip").textContent = `Count: ${Math.round(r.count)}${range}`;
        $("count-chip").dataset.count = String(Math.round(r.count));
        if (s.latest_job_id && s.latest_job_id !== state.hintJob) {
          state.hintJob = s.latest_job_id;
          await updateHint(s.latest_job_id);
        }
        if (s.latest_job_id === state.lastJob || !state.lastJob) break;
      } else if (latest?.status === "failed") {
        setHint(latest.error_message ?? "Counting failed. Keep shooting; we will retry.");
        break;
      } else if (latest) {
        $("count-chip").textContent = `Counting… ${latest.stage ?? ""}`.trim();
      }
      await new Promise((r) => setTimeout(r, 1500));
    }
  } finally {
    state.polling = false;
  }
}

async function updateHint(jobId) {
  let hint = null;
  try {
    hint = suggestNextView(await state.api.fullResult(jobId, settings.root));
  } catch {
    /* generic hint below */
  }
  if (hint) setHint(hint.instruction, hint.arrow);
  else genericHint();
}

function genericHint() {
  if (cov.count < 2) return setHint("Take a second photo from a different side.");
  const next = cov.nextEmpty();
  if (next == null) return setHint("You've gone all the way around. Tap Done.");
  const delta = cov.heading == null ? 0 : next * (360 / SECTORS) + 15 - cov.heading;
  setHint("Walk a few steps around it and take another photo.", delta);
}

// ---- capture ------------------------------------------------------------------------------
function grab() {
  const v = $("video");
  const scale = Math.min(1, MAX_SIDE / Math.max(v.videoWidth, v.videoHeight));
  const w = Math.max(1, Math.round(v.videoWidth * scale));
  const h = Math.max(1, Math.round(v.videoHeight * scale));
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  c.getContext("2d").drawImage(v, 0, 0, w, h);
  const small = document.createElement("canvas");
  small.width = 160;
  small.height = Math.max(1, Math.round((160 * h) / w));
  const sctx = small.getContext("2d", { willReadFrequently: true });
  sctx.drawImage(c, 0, 0, small.width, small.height);
  const px = sctx.getImageData(0, 0, small.width, small.height);
  return { canvas: c, quality: assessFrame(px.data, small.width, small.height) };
}

const toBlob = (c) => new Promise((res) => c.toBlob(res, "image/jpeg", 0.85));

async function onShutter() {
  if (!$("video").videoWidth || state.pending) return;
  const frame = grab();
  state.pending = frame;
  if (!frame.quality.ok) {
    $("quality-text").textContent = frame.quality.issues.join(" ");
    $("quality").hidden = false;
    return;
  }
  await accept();
}

async function accept() {
  $("quality").hidden = true;
  const frame = state.pending;
  if (!frame) return;
  const needsQuery = state.photos === 0 && !state.session.prompt && !state.session.exemplar;
  if (needsQuery) return openExemplar(frame.canvas);
  await commit();
}

async function commit() {
  const frame = state.pending;
  state.pending = null;
  const blob = await toBlob(frame.canvas);
  cov.mark();
  drawRing();
  state.photos++;
  $("n-photos").textContent = `${state.photos} photo${state.photos === 1 ? "" : "s"}`;
  $("done").disabled = state.photos < 2;
  if (state.photos < 2) setHint("Good. Now move to a different side and take another.");
  else genericHint();
  await queue.add({ blob });
}

// ---- first-photo exemplar -----------------------------------------------------------------
let box = null;
function openExemplar(canvas) {
  const ex = $("ex-canvas");
  ex.width = canvas.width;
  ex.height = canvas.height;
  ex.getContext("2d").drawImage(canvas, 0, 0);
  box = null;
  $("ex-text").value = "";
  $("ex-ok").disabled = true;
  show("exemplar");
}

function drawBox() {
  const ex = $("ex-canvas");
  const ctx = ex.getContext("2d");
  ctx.drawImage(state.pending.canvas, 0, 0);
  if (!box) return;
  ctx.lineWidth = Math.max(3, ex.width / 200);
  ctx.strokeStyle = "#f5b942";
  ctx.strokeRect(box.x0, box.y0, box.x1 - box.x0, box.y1 - box.y0);
}

function canvasPoint(ev) {
  const ex = $("ex-canvas");
  const r = ex.getBoundingClientRect();
  const s = Math.min(r.width / ex.width, r.height / ex.height); // object-fit: contain
  const ox = (r.width - ex.width * s) / 2;
  const oy = (r.height - ex.height * s) / 2;
  const x = Math.min(ex.width, Math.max(0, (ev.clientX - r.left - ox) / s));
  const y = Math.min(ex.height, Math.max(0, (ev.clientY - r.top - oy) / s));
  return { x, y };
}

function bindExemplar() {
  const ex = $("ex-canvas");
  let start = null;
  ex.addEventListener("pointerdown", (ev) => {
    ex.setPointerCapture(ev.pointerId);
    start = canvasPoint(ev);
    box = null;
  });
  ex.addEventListener("pointermove", (ev) => {
    if (!start) return;
    const p = canvasPoint(ev);
    box = { x0: Math.min(start.x, p.x), y0: Math.min(start.y, p.y), x1: Math.max(start.x, p.x), y1: Math.max(start.y, p.y) };
    drawBox();
  });
  ex.addEventListener("pointerup", () => {
    start = null;
    const big = box && box.x1 - box.x0 > ex.width * 0.02 && box.y1 - box.y0 > ex.height * 0.02;
    if (!big) box = null;
    $("ex-ok").disabled = !(box || $("ex-text").value.trim());
    drawBox();
  });
  $("ex-text").addEventListener("input", () => {
    $("ex-ok").disabled = !(box || $("ex-text").value.trim());
  });
  $("ex-cancel").addEventListener("click", () => {
    state.pending = null;
    show("cam");
  });
  $("ex-ok").addEventListener("click", async () => {
    state.session.prompt = $("ex-text").value.trim();
    if (box) {
      state.session.exemplar = { photo_index: 0, box: [box.x0, box.y0, box.x1, box.y1].map((v) => Math.round(v)) };
    }
    show("cam");
    await commit();
  });
}

// ---- collections: ?spot=<collectionId>:<spotId> stores this capture's result on that spot ---
const spotRef = new URLSearchParams(location.search).get("spot")?.split(":") ?? null;

async function saveSpotResult(job) {
  let r = null;
  for (let i = 0; i < 40 && !r; i++) {
    const s = await state.api.getSession(state.session.id);
    if (s.latest?.status === "done" && s.latest.result?.count != null) r = s.latest.result;
    else if (s.latest?.status === "failed") break;
    else await new Promise((res) => setTimeout(res, 1500));
  }
  if (!r) throw new Error("The count is not ready yet. Tap Done again in a moment.");
  await new CollectionStore({ kv: newKv() }).recordResult(spotRef[0], spotRef[1], { count: r.count, interval: r.interval ?? null, jobId: job });
}

// ---- done ---------------------------------------------------------------------------------
async function onDone() {
  $("done").disabled = true;
  setHint("Sending your last photos…");
  const drained = await queue.drain(30000);
  if (!drained) {
    setHint("Still offline. Your photos are saved; tap Done again when you have signal.");
    $("done").disabled = false;
    return;
  }
  try {
    const s = await state.api.finish(state.session.id);
    localStorage.removeItem(SESSION_KEY);
    const job = s.latest_job_id ?? state.lastJob;
    if (spotRef) {
      await saveSpotResult(job);
      return location.assign(`collections.html?c=${encodeURIComponent(spotRef[0])}`);
    }
    location.assign(resultUrl(settings.web, job));
  } catch (e) {
    setHint(`${e.message}${e.tip ? ` ${e.tip}` : ""}`);
    $("done").disabled = false;
  }
}

// ---- start --------------------------------------------------------------------------------
async function begin() {
  $("start-error").hidden = true;
  settings.key = $("key").value.trim();
  settings.api = $("api").value.trim() || "/v1";
  settings.web = $("web").value.trim();
  if (!settings.key) return fail("Enter your API key under Connection.");
  saveSettings({ api: settings.api, root: settings.root, web: settings.web, key: settings.key });
  state.api = new SessionApi({ base: settings.api, key: settings.key });
  state.session.prompt = $("prompt").value.trim();
  try {
    if (typeof DeviceOrientationEvent !== "undefined" && DeviceOrientationEvent.requestPermission) {
      await DeviceOrientationEvent.requestPermission().catch(() => {}); // iOS needs a user gesture
    }
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false,
    });
  } catch {
    return fail("Camera access is needed. Allow it in your browser settings and try again.");
  }
  $("video").srcObject = state.stream;
  await $("video").play().catch(() => {});
  window.addEventListener("deviceorientationabsolute", onOrientation);
  window.addEventListener("deviceorientation", onOrientation);
  drawRing();
  show("cam");
}

function fail(msg) {
  $("start-error").textContent = msg;
  $("start-error").hidden = false;
}

function init() {
  $("key").value = settings.key;
  $("conn").open = !settings.key; // first run: show the connection fields
  $("api").value = settings.api;
  $("web").value = settings.web;
  if (spotRef) {
    new CollectionStore({ kv: newKv() }).get(spotRef[0]).then((c) => { if (c && !$("prompt").value) $("prompt").value = c.label ?? ""; });
  }
  $("begin").addEventListener("click", begin);
  $("shutter").addEventListener("click", onShutter);
  $("done").addEventListener("click", onDone);
  $("retake").addEventListener("click", () => {
    state.pending = null;
    $("quality").hidden = true;
  });
  $("use-anyway").addEventListener("click", accept);
  bindExemplar();
  queue.init().then((waiting) => {
    // Photos left in the queue by a reload belong to the saved session; otherwise start fresh.
    if (!waiting) return localStorage.removeItem(SESSION_KEY);
    try {
      Object.assign(state.session, JSON.parse(localStorage.getItem(SESSION_KEY) ?? "null") ?? {});
    } catch {
      /* fresh session */
    }
  });
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
  window.__capture = { state, cov, queue }; // read by the e2e test
  document.documentElement.dataset.ready = "1";
}

init();
