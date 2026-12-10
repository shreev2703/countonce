import { workerUrl } from "@/lib/worker/client";

/** Uploads are live only with a GPU worker (NEXT_PUBLIC_WORKER_URL) or a self-hosted API (NEXT_PUBLIC_UPLOADS_ENABLED=1). */
export function countingAvailable(): boolean {
  return workerUrl() !== null || process.env.NEXT_PUBLIC_UPLOADS_ENABLED === "1";
}
