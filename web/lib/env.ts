import fs from "fs";
import path from "path";

let rootEnvLoaded = false;
const rootEnvCache: Record<string, string> = {};

function loadRootEnv(): void {
  if (rootEnvLoaded) return;
  rootEnvLoaded = true;
  try {
    const candidate = path.resolve(process.cwd(), "..", ".env");
    if (!fs.existsSync(candidate)) return;
    const raw = fs.readFileSync(candidate, "utf-8");
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const eqIdx = trimmed.indexOf("=");
      if (eqIdx === -1) continue;
      const key = trimmed.slice(0, eqIdx).trim();
      let val = trimmed.slice(eqIdx + 1).trim();
      if (
        (val.startsWith('"') && val.endsWith('"')) ||
        (val.startsWith("'") && val.endsWith("'"))
      ) {
        val = val.slice(1, -1);
      }
      if (key) {
        rootEnvCache[key] = val;
      }
    }
  } catch {
    // Ignore optional parent .env lookup failures
  }
}

export function getEnv(name: string, fallback = ""): string {
  const direct = process.env[name];
  if (direct !== undefined && direct !== "") return direct;
  loadRootEnv();
  return rootEnvCache[name] ?? fallback;
}

export function getAwsRegion(): string {
  return getEnv("AWS_REGION", "ap-south-1");
}

export function getS3Bucket(): string {
  const bucket = getEnv("S3_BUCKET", "");
  if (!bucket) {
    throw new Error("S3_BUCKET is not configured in environment or root .env");
  }
  return bucket;
}

export function getBackendUrl(): string {
  return getEnv("BACKEND_URL", "http://127.0.0.1:8000").replace(/\/+$/, "");
}

export async function fetchBackend(
  endpointPath: string,
  init?: RequestInit
): Promise<Response> {
  const base = getBackendUrl();
  const normalizedPath = endpointPath.startsWith("/")
    ? endpointPath
    : `/${endpointPath}`;

  try {
    return await fetch(`${base}${normalizedPath}`, {
      ...init,
      cache: "no-store",
    });
  } catch (err) {
    // Node may resolve `localhost` to ::1 while uvicorn defaults to 127.0.0.1
    if (base.includes("://localhost")) {
      const ipv4Base = base.replace("://localhost", "://127.0.0.1");
      return fetch(`${ipv4Base}${normalizedPath}`, {
        ...init,
        cache: "no-store",
      });
    }
    throw err;
  }
}
