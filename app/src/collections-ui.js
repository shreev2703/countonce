import { CollectionStore, calibrationCandidates, fetchTotal, newKv, toCsv, toJson, totalRequest } from "./collections.js";
import { loadSettings } from "./config.js";

const $ = (id) => document.getElementById(id);
const settings = loadSettings(location.search);
const store = new CollectionStore({ kv: newKv() });
let openId = new URLSearchParams(location.search).get("c");

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const round = (x) => Math.round(x);

function download(name, text, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function here() {
  return new Promise((resolve) => {
    if (!navigator.geolocation) return resolve(null);
    navigator.geolocation.getCurrentPosition(
      (p) => resolve({ lat: p.coords.latitude, lon: p.coords.longitude, accuracy: p.coords.accuracy }),
      () => resolve(null), // GPS is optional; a denied or failed fix just means no location
      { enableHighAccuracy: true, timeout: 8000 },
    );
  });
}

async function renderList() {
  const cs = await store.list();
  $("list").innerHTML = cs.length
    ? cs.map((c) => `<div class="card"><h3>${esc(c.name)}</h3>
        <span class="muted">${c.spots.filter((s) => s.result).length} of ${c.nSpots} spots counted</span>
        <div><button data-open="${esc(c.id)}" data-testid="open-${esc(c.name)}">Open</button></div></div>`).join("")
    : `<p class="muted" data-testid="empty">No collections yet.</p>`;
  for (const b of $("list").querySelectorAll("[data-open]")) b.addEventListener("click", () => { openId = b.dataset.open; render(); });
}

function spotRow(c, s) {
  const counted = s.result ? `${round(s.result.count)}${s.result.interval ? ` (${round(s.result.interval.low)}-${round(s.result.interval.high)})` : ""}` : "not counted";
  const role = s.hand != null ? `<span class="badge cal" data-testid="badge">hand ${s.hand}</span>` : "";
  const gps = s.gps ? `<span class="muted"> · ${s.gps.lat.toFixed(5)}, ${s.gps.lon.toFixed(5)}</span>` : "";
  const area = c.areas.find((a) => a.id === s.areaId);
  return `<div class="card spot" data-testid="spot" data-spot="${esc(s.id)}">
    <div><strong>${esc(s.name)}</strong> ${role}<br><span class="muted">${esc(area?.name ?? "No area")} · ${counted}${gps}</span></div>
    <div class="actions">
      <a class="btn" data-testid="count-spot" href="index.html?spot=${encodeURIComponent(`${c.id}:${s.id}`)}">${s.result ? "Recount" : "Count"}</a>
    </div></div>`;
}

async function renderDetail() {
  const c = openId ? await store.get(openId) : null;
  $("detail").hidden = !c;
  if (!c) return;
  const cand = calibrationCandidates(c);
  const k = c.spots.filter((s) => s.hand != null).length;
  const t = c.total;
  $("detail").innerHTML = `
    <p><button id="back" data-testid="back">All collections</button></p>
    <h2 data-testid="coll-name">${esc(c.name)}</h2>
    <div class="card" data-testid="total-card">
      ${t ? `<div class="total" data-testid="total">${round(t.total)}</div>
        <div data-testid="interval">${Math.round(t.interval.level * 100)}% interval ${round(t.interval.low)} to ${round(t.interval.high)}</div>
        <div class="muted" data-testid="basis">${t.n_sampled} sampled, ${t.n_calibration} hand-counted, ${t.n_spots} spots in all${t.n_calibration ? `, model correction x${t.ratio.toFixed(2)}` : ""}</div>
        ${t.warnings.map((w) => `<div class="error" data-testid="warning">${esc(w)}</div>`).join("")}`
      : `<div class="muted" data-testid="no-total">Count some spots, then update the total.</div>`}
      <button id="update-total" data-testid="update-total" class="primary">Update total</button>
      <p id="total-error" class="error" role="alert" hidden data-testid="total-error"></p>
    </div>
    <div class="card" data-testid="calibrate">
      <strong>Hand-count this spot</strong>
      <p class="muted">Count a few spots yourself. We compare your count with the model's and correct the total (${k} so far; 3 or more is best).</p>
      ${cand.length ? `<label for="cal-spot">Spot</label><select id="cal-spot" data-testid="cal-spot">${cand.map((s) => `<option value="${esc(s.id)}">${esc(s.name)} (model ${round(s.result.count)})</option>`).join("")}</select>
        <label for="cal-hand">Your count</label><input id="cal-hand" data-testid="cal-hand" type="number" min="0" inputmode="numeric">
        <button id="cal-save" data-testid="cal-save">Save hand count</button>` : `<p class="muted">Count a spot with the camera first.</p>`}
      <p id="cal-error" class="error" role="alert" hidden></p>
    </div>
    <h3>Spots</h3>
    <div data-testid="spots">${c.spots.map((s) => spotRow(c, s)).join("") || `<p class="muted">No spots yet.</p>`}</div>
    <div class="card">
      <strong>Add a spot</strong>
      <label for="s-name">Name</label><input id="s-name" data-testid="s-name" type="text" autocomplete="off">
      <label for="s-area">Area</label><select id="s-area" data-testid="s-area"><option value="">No area</option>${c.areas.map((a) => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("")}</select>
      <label><input id="s-gps" data-testid="s-gps" type="checkbox" style="width:auto"> Save my location (optional)</label>
      <button id="s-add" data-testid="s-add">Add spot</button>
      <p id="s-error" class="error" role="alert" hidden></p>
      <label for="a-name">New area</label><input id="a-name" data-testid="a-name" type="text" autocomplete="off">
      <button id="a-add" data-testid="a-add">Add area</button>
    </div>
    <div class="row">
      <button id="x-csv" data-testid="export-csv">Export CSV</button>
      <button id="x-json" data-testid="export-json">Export JSON</button>
    </div>`;

  const guard = (el, fn) => async () => {
    el.hidden = true;
    try { await fn(); } catch (e) { el.textContent = e.message; el.hidden = false; return; }
    await render();
  };
  $("back").addEventListener("click", () => { openId = null; render(); });
  $("a-add").addEventListener("click", guard($("s-error"), () => store.addArea(c.id, $("a-name").value)));
  $("s-add").addEventListener("click", guard($("s-error"), async () => {
    const gps = $("s-gps").checked ? await here() : null;
    await store.addSpot(c.id, { name: $("s-name").value, areaId: $("s-area").value || null, gps });
  }));
  $("cal-save")?.addEventListener("click", guard($("cal-error"), () => {
    const raw = $("cal-hand").value.trim();
    if (raw === "") throw new Error("Enter the number you counted.");
    return store.setHandCount(c.id, $("cal-spot").value, Number(raw));
  }));
  $("update-total").addEventListener("click", async () => {
    const err = $("total-error");
    err.hidden = true;
    const body = totalRequest(c);
    if (!body) return Object.assign(err, { textContent: "Count at least one spot (not hand-counted) first." }).removeAttribute("hidden");
    try {
      await store.saveTotal(c.id, await fetchTotal({ root: settings.root || "", key: settings.key, body }));
      await render();
    } catch (e) {
      err.textContent = navigator.onLine ? e.message : "You are offline. Your spots are saved; update the total when you have signal.";
      err.hidden = false;
    }
  });
  $("x-csv").addEventListener("click", () => download(`${c.name}.csv`, toCsv(c), "text/csv"));
  $("x-json").addEventListener("click", () => download(`${c.name}.json`, toJson(c), "application/json"));
}

async function render() {
  await renderList();
  await renderDetail();
  $("new-collection").hidden = !!openId;
}

$("c-create").addEventListener("click", async () => {
  $("c-error").hidden = true;
  try {
    const c = await store.create({ name: $("c-name").value, label: $("c-label").value, nSpots: Number($("c-n").value) });
    openId = c.id;
    for (const id of ["c-name", "c-label", "c-n"]) $(id).value = "";
    await render();
  } catch (e) {
    $("c-error").textContent = e.message;
    $("c-error").hidden = false;
  }
});

window.__collections = { store };
render().then(() => { document.documentElement.dataset.ready = "1"; });
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
