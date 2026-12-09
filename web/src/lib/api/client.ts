/**
 * Typed API client. Types come from the FastAPI OpenAPI schema (`npm run gen:api` ->
 * `schema.gen.ts`, input `web/openapi.json` from `scripts/export_openapi.py`).
 */
import type { components, paths } from "./schema.gen";

export type { components, paths };

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    public readonly code: string,
    message: string,
    public readonly retryable: boolean,
  ) {
    super(message);
    this.name = "ApiError";
  }
}
