"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, CheckCircle2, Film, RefreshCw, UploadCloud } from "lucide-react";
import type { SessionSummary } from "@/lib/types";

type UploadPhase = "idle" | "signing" | "uploading" | "starting" | "error";

function formatFileSize(bytes: number): string {
  if (bytes <= 0) return "0 MB";
  const mb = bytes / (1024 * 1024);
  return mb >= 1 ? `${mb.toFixed(1)} MB` : `${Math.round(bytes / 1024)} KB`;
}

function uploadFileWithProgress(
  uploadUrl: string,
  file: File,
  onProgress: (pct: number) => void
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", uploadUrl, true);
    xhr.setRequestHeader("Content-Type", "video/mp4");

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(100);
        resolve();
      } else {
        reject(
          new Error(
            `S3 upload failed (${xhr.status}). Check bucket CORS rules for PUT from this origin.`
          )
        );
      }
    };

    xhr.onerror = () => {
      reject(
        new Error(
          "Network or CORS error uploading to S3. Verify S3 bucket CORS allows PUT from this origin."
        )
      );
    };

    xhr.send(file);
  });
}

export default function HomePage() {
  const router = useRouter();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [phase, setPhase] = useState<UploadPhase>("idle");
  const [uploadPct, setUploadPct] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [sessionsWarning, setSessionsWarning] = useState<string | null>(null);
  const [loadingSessions, setLoadingSessions] = useState(true);

  const loadSessions = useCallback(async () => {
    setLoadingSessions(true);
    try {
      const resp = await fetch("/api/sessions", { cache: "no-store" });
      const data = (await resp.json()) as {
        sessions?: SessionSummary[];
        warning?: string;
      };
      setSessions(data.sessions ?? []);
      setSessionsWarning(data.warning ?? null);
    } catch {
      setSessionsWarning("Unable to reach /api/sessions.");
    } finally {
      setLoadingSessions(false);
    }
  }, []);

  useEffect(() => {
    void loadSessions();
  }, [loadSessions]);

  const handleFilePicked = (file: File | null) => {
    if (!file) return;
    const isMp4 =
      file.type === "video/mp4" || file.name.toLowerCase().endsWith(".mp4");
    if (!isMp4) {
      setSelectedFile(null);
      setErrorMsg("Please choose an MP4 video file (.mp4 / video/mp4).");
      return;
    }
    setErrorMsg(null);
    setSelectedFile(file);
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
    const file = event.dataTransfer.files?.[0] ?? null;
    handleFilePicked(file);
  };

  const handleUploadAndProcess = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!selectedFile) {
      setErrorMsg("Choose an MP4 cooking video first.");
      return;
    }

    setErrorMsg(null);
    setUploadPct(0);

    try {
      setPhase("signing");
      const urlResp = await fetch("/api/upload-url", { method: "POST" });
      const urlData = (await urlResp.json()) as {
        sid?: string;
        uploadUrl?: string;
        error?: string;
      };
      if (!urlResp.ok || !urlData.sid || !urlData.uploadUrl) {
        throw new Error(urlData.error || "Could not create presigned upload URL.");
      }

      setPhase("uploading");
      await uploadFileWithProgress(urlData.uploadUrl, selectedFile, setUploadPct);

      setPhase("starting");
      const procResp = await fetch("/api/process", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sid: urlData.sid }),
      });
      const procData = (await procResp.json().catch(() => ({}))) as {
        error?: string;
        detail?: string;
      };
      if (!procResp.ok) {
        throw new Error(
          procData.error || procData.detail || "Backend failed to start pipeline."
        );
      }

      router.push(`/recipe/${encodeURIComponent(urlData.sid)}`);
    } catch (err) {
      setPhase("error");
      setErrorMsg(err instanceof Error ? err.message : "Upload failed.");
    }
  };

  const isBusy = phase === "signing" || phase === "uploading" || phase === "starting";

  return (
    <div className="space-y-10">
      <section className="max-w-3xl space-y-3">
        <p className="inline-flex items-center rounded-full bg-orange-100 px-3 py-1 text-xs font-semibold uppercase tracking-wide text-orange-900">
          Audio gives WHEN · Video gives WHAT
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-stone-900 sm:text-4xl">
          Turn Dadi&apos;s cooking video into a beginner-ready recipe
        </h1>
        <p className="text-base text-stone-700">
          Upload a Hinglish home-cooking video to Amazon S3. Our Strands Agent uses
          Amazon Bedrock to align spoken cues with key pan moments and decode{" "}
          <span className="font-semibold">&ldquo;thoda sa&rdquo;</span>,{" "}
          <span className="font-semibold">&ldquo;bas itna&rdquo;</span>, and each visual
          checkpoint.
        </p>
      </section>

      <div className="grid gap-8 lg:grid-cols-[1.2fr_0.8fr]">
        {/* Upload Form */}
        <section
          aria-labelledby="upload-heading"
          className="rounded-2xl border border-[#e5dccf] bg-white p-6 shadow-sm"
        >
          <h2 id="upload-heading" className="text-xl font-bold text-stone-900">
            Upload a cooking video
          </h2>
          <p className="mt-1 text-sm text-stone-600">
            Direct browser upload to Amazon S3 via presigned PUT URL (MP4 recommended).
          </p>

          <form onSubmit={handleUploadAndProcess} className="mt-5 space-y-5">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              className={`rounded-2xl border-2 border-dashed p-8 text-center transition ${
                dragActive
                  ? "border-orange-600 bg-orange-50/70"
                  : "border-[#d8cbb8] bg-[#fbf8f3]"
              }`}
            >
              <UploadCloud
                className="mx-auto h-10 w-10 text-orange-700"
                aria-hidden="true"
              />
              <p className="mt-3 text-sm font-medium text-stone-900">
                Drag and drop Dadi&apos;s video here, or browse from your device
              </p>
              <p className="mt-1 text-xs text-stone-600">
                Accepts <code>video/mp4</code>
              </p>

              <div className="mt-4">
                <label
                  htmlFor="video-file-input"
                  className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-[#d6c8b4] bg-white px-4 py-2 text-sm font-semibold text-stone-900 shadow-xs hover:bg-stone-50"
                >
                  <Film className="h-4 w-4 text-orange-700" aria-hidden="true" />
                  <span>Choose MP4 file</span>
                </label>
                <input
                  ref={fileInputRef}
                  id="video-file-input"
                  type="file"
                  accept="video/mp4,.mp4"
                  disabled={isBusy}
                  onChange={(e) => handleFilePicked(e.target.files?.[0] ?? null)}
                  className="sr-only"
                />
              </div>

              {selectedFile && (
                <p className="mt-4 inline-flex items-center gap-2 rounded-lg bg-white px-3 py-1.5 text-xs font-medium text-stone-800 border border-[#e5dccf]">
                  <span>{selectedFile.name}</span>
                  <span className="text-stone-500">
                    ({formatFileSize(selectedFile.size)})
                  </span>
                </p>
              )}
            </div>

            {isBusy && (
              <div className="space-y-2 rounded-xl border border-[#e5dccf] bg-[#faf7f2] p-4">
                <div className="flex items-center justify-between text-xs font-semibold text-stone-800">
                  <label htmlFor="s3-upload-progress" aria-live="polite">
                    {phase === "signing" && "Requesting presigned S3 upload URL..."}
                    {phase === "uploading" && `Uploading video to S3 (${uploadPct}%)...`}
                    {phase === "starting" && "Starting Strands Agent pipeline..."}
                  </label>
                  {phase === "uploading" && <span>{uploadPct}%</span>}
                </div>
                <progress
                  id="s3-upload-progress"
                  className="andaaz-progress"
                  max={100}
                  value={phase === "uploading" ? uploadPct : undefined}
                />
              </div>
            )}

            {errorMsg && (
              <div
                role="alert"
                className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-900"
              >
                {errorMsg}
              </div>
            )}

            <button
              type="submit"
              disabled={!selectedFile || isBusy}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-orange-700 px-5 py-3 text-sm font-semibold text-white transition hover:bg-orange-800 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <span>{isBusy ? "Uploading & Starting..." : "Upload & Generate Recipe"}</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </form>
        </section>

        {/* Session List */}
        <section
          aria-labelledby="sessions-heading"
          className="rounded-2xl border border-[#e5dccf] bg-white p-6 shadow-sm"
        >
          <div className="flex items-center justify-between gap-2">
            <h2 id="sessions-heading" className="text-xl font-bold text-stone-900">
              Recent Kitchen Sessions
            </h2>
            <button
              type="button"
              onClick={() => void loadSessions()}
              aria-label="Refresh sessions list"
              className="inline-flex items-center gap-1 rounded-lg border border-[#e5dccf] px-2.5 py-1.5 text-xs font-medium text-stone-700 hover:bg-stone-50"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Refresh</span>
            </button>
          </div>

          {sessionsWarning && (
            <p className="mt-3 rounded-xl border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-950">
              {sessionsWarning}
            </p>
          )}

          {loadingSessions ? (
            <p className="mt-4 text-sm text-stone-600">Loading sessions from S3...</p>
          ) : sessions.length === 0 ? (
            <p className="mt-4 text-sm text-stone-600">
              No uploaded videos found in S3 yet. Upload a demo video to start.
            </p>
          ) : (
            <ul className="mt-4 divide-y divide-[#eee7db]">
              {sessions.map((item) => (
                <li key={item.sid} className="py-3 first:pt-0 last:pb-0">
                  <Link
                    href={`/recipe/${encodeURIComponent(item.sid)}`}
                    className="group flex items-center justify-between gap-3 rounded-xl p-2 -mx-2 hover:bg-[#fbf8f3]"
                  >
                    <div className="min-w-0">
                      <p className="truncate font-mono text-sm font-semibold text-stone-900 group-hover:text-orange-800">
                        {item.sid}
                      </p>
                      <p className="text-xs text-stone-600">
                        {formatFileSize(item.size_bytes)} ·{" "}
                        {item.uploaded_at
                          ? new Date(item.uploaded_at).toLocaleString()
                          : "Recently uploaded"}
                      </p>
                    </div>
                    <span
                      className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                        item.has_recipe || item.stage === "done"
                          ? "bg-emerald-100 text-emerald-900"
                          : "bg-amber-100 text-amber-900"
                      }`}
                    >
                      {(item.has_recipe || item.stage === "done") && (
                        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                      )}
                      <span>{item.stage ?? (item.has_recipe ? "done" : "uploaded")}</span>
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}
