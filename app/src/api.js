// Thin client for the /v1 session API (see contracts/openapi.yaml).

export class ApiError extends Error {
  constructor(status, body) {
    const e = body?.error ?? {};
    super(e.message ?? `HTTP ${status}`);
    this.status = status;
    this.code = e.code ?? null;
    this.tip = e.tip ?? null;
    this.retryable = e.retryable ?? null;
  }
}

export class SessionApi {
  /** @param {{base:string, key:string, fetch?:typeof fetch}} o  base is e.g. "/v1" or "https://api.example/v1" */
  constructor({ base, key, fetch: f }) {
    this.base = base.replace(/\/$/, "");
    this.key = key;
    this.f = f ?? ((...a) => fetch(...a));
  }

  async req(path, init = {}) {
    let res;
    try {
      res = await this.f(`${this.base}${path}`, {
        ...init,
        headers: { Authorization: `Bearer ${this.key}`, ...(init.headers ?? {}) },
      });
    } catch (e) {
      throw Object.assign(new Error("offline"), { status: null, cause: e }); // network error: retryable
    }
    const body = await res.json().catch(() => null);
    if (!res.ok) throw new ApiError(res.status, body);
    return body;
  }

  createSession({ prompt = "", exemplar = null } = {}) {
    const body = { prompt };
    if (exemplar) body.exemplar = exemplar;
    return this.req("/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  addPhoto(sessionId, blob) {
    return this.req(`/sessions/${sessionId}/photos`, {
      method: "POST",
      headers: { "Content-Type": blob.type || "image/jpeg" },
      body: blob,
    });
  }

  getSession(sessionId) {
    return this.req(`/sessions/${sessionId}`);
  }

  finish(sessionId) {
    return this.req(`/sessions/${sessionId}/finish`, { method: "POST" });
  }

  /** Full result.json of a finished job (cameras + instances) for the next-view hint. */
  async fullResult(jobId, root) {
    const res = await this.f(`${root}/jobs/${jobId}/result`, { headers: { Authorization: `Bearer ${this.key}` } });
    return res.ok ? res.json() : null;
  }
}
