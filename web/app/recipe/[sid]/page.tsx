"use client";

import { use, useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { ArrowLeft, ChevronDown, Clock, RefreshCw, Terminal, Utensils } from "lucide-react";
import EvalTable from "@/components/EvalTable";
import ProgressTimeline from "@/components/ProgressTimeline";
import StepCard from "@/components/StepCard";
import VideoPlayer, { type VideoPlayerHandle } from "@/components/VideoPlayer";
import { evaluateRecipeAgainstGroundTruth } from "@/lib/eval";
import type { GroundTruthEntry, JobStatus, RecipeResponse } from "@/lib/types";

export default function RecipeViewerPage({
  params,
}: {
  params: Promise<{ sid: string }>;
}) {
  const { sid } = use(params);
  const playerRef = useRef<VideoPlayerHandle | null>(null);

  const [status, setStatus] = useState<JobStatus>({
    stage: "uploaded",
    error: null,
    trace: [],
  });
  const [statusError, setStatusError] = useState<string | null>(null);
  const [recipe, setRecipe] = useState<RecipeResponse | null>(null);
  const [retrying, setRetrying] = useState(false);

  const [groundTruth, setGroundTruth] = useState<Record<string, GroundTruthEntry>>({});
  const [evalNotes, setEvalNotes] = useState<string | undefined>(undefined);

  const loadRecipe = useCallback(async () => {
    const resp = await fetch(`/api/recipe/${encodeURIComponent(sid)}`, {
      cache: "no-store",
    });
    if (!resp.ok) {
      const err = (await resp.json().catch(() => ({}))) as {
        error?: string;
        detail?: string;
      };
      throw new Error(err.error || err.detail || "Could not load recipe.");
    }
    const data = (await resp.json()) as RecipeResponse;
    setRecipe(data);
  }, [sid]);

  useEffect(() => {
    let cancelled = false;
    let timerId: ReturnType<typeof setTimeout> | null = null;

    const poll = async () => {
      try {
        const resp = await fetch(`/api/status/${encodeURIComponent(sid)}`, {
          cache: "no-store",
        });
        const data = (await resp.json().catch(() => ({}))) as Partial<JobStatus> & {
          error?: string;
          detail?: string;
        };

        if (!resp.ok || !data.stage) {
          if (!cancelled) {
            setStatusError(
              data.error || data.detail || `Status request failed (${resp.status}).`
            );
            if (resp.status !== 404) {
              timerId = setTimeout(poll, 3000);
            }
          }
          return;
        }

        if (cancelled) return;
        setStatusError(null);
        setStatus({
          stage: data.stage,
          error: data.error ?? null,
          trace: data.trace ?? [],
        });

        if (data.stage === "done") {
          await loadRecipe();
          return;
        }

        if (data.stage === "failed") {
          return;
        }

        timerId = setTimeout(poll, 3000);
      } catch (err) {
        if (!cancelled) {
          setStatusError(
            err instanceof Error ? err.message : "Failed polling job status."
          );
          timerId = setTimeout(poll, 3000);
        }
      }
    };

    void poll();

    return () => {
      cancelled = true;
      if (timerId) clearTimeout(timerId);
    };
  }, [sid, loadRecipe]);

  useEffect(() => {
    if (status.stage !== "done") return;
    let active = true;
    fetch("/api/eval", { cache: "no-store" })
      .then((res) => (res.ok ? res.json() : null))
      .then(
        (
          payload: {
            groundTruth?: Record<string, GroundTruthEntry>;
            notes?: string | null;
          } | null
        ) => {
          if (!active || !payload) return;
          setGroundTruth(payload.groundTruth ?? {});
          setEvalNotes(payload.notes ?? undefined);
        }
      )
      .catch(() => {
        // Optional eval table
      });
    return () => {
      active = false;
    };
  }, [status.stage]);

  const handleRetry = async (force = false) => {
    setRetrying(true);
    setStatusError(null);
    setRecipe(null);
    try {
      const resp = await fetch("/api/process", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sid, force }),
      });
      if (!resp.ok) {
        const err = (await resp.json().catch(() => ({}))) as {
          error?: string;
          detail?: string;
        };
        throw new Error(err.error || err.detail || "Failed to restart job.");
      }
      setStatus({ stage: "uploaded", error: null, trace: [] });
      // Trigger page reload cleanly or re-poll via window location reload
      window.location.reload();
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Retry failed.");
    } finally {
      setRetrying(false);
    }
  };

  const evalSummary = useMemo(() => {
    if (!recipe || Object.keys(groundTruth).length === 0) return null;
    return evaluateRecipeAgainstGroundTruth(recipe, groundTruth, evalNotes);
  }, [recipe, groundTruth, evalNotes]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-stone-700 hover:text-orange-800"
        >
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
          <span>Back to uploads</span>
        </Link>

        <div className="flex items-center gap-3">
          <span className="rounded-lg bg-[#f5efe6] px-2.5 py-1 font-mono text-xs text-stone-700">
            Session: {sid}
          </span>
          {status.stage === "done" && (
            <button
              type="button"
              disabled={retrying}
              onClick={() => void handleRetry(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#e5dccf] bg-white px-3 py-1.5 text-xs font-semibold text-stone-700 hover:bg-stone-50 disabled:opacity-50"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Re-run pipeline</span>
            </button>
          )}
        </div>
      </div>

      {statusError && (
        <div
          role="alert"
          className="mx-auto max-w-3xl rounded-xl border border-rose-300 bg-rose-50 p-4 text-sm text-rose-900"
        >
          <p className="font-semibold">{statusError}</p>
          <button
            type="button"
            disabled={retrying}
            onClick={() => void handleRetry(false)}
            className="mt-3 rounded-lg bg-rose-700 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-800"
          >
            Start / Retry Processing
          </button>
        </div>
      )}

      {!recipe ? (
        <>
          <h1 className="sr-only">Processing recipe session {sid}</h1>
          <ProgressTimeline
            status={status}
            retrying={retrying}
            onRetry={() => void handleRetry(false)}
          />
        </>
      ) : (
        <div className="space-y-8">
          <header className="space-y-2 border-b border-[#e5dccf] pb-5">
            <h1 className="text-3xl font-bold tracking-tight text-stone-900 sm:text-4xl">
              {recipe.dish}
            </h1>
            {recipe.total_active_time && (
              <p className="inline-flex items-center gap-1.5 text-sm font-medium text-stone-700">
                <Clock className="h-4 w-4 text-orange-700" aria-hidden="true" />
                <span>Total active time: {recipe.total_active_time}</span>
              </p>
            )}
          </header>

          {/* Two-column viewer: sticky video left, steps right */}
          <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,44%)_minmax(0,56%)]">
            <div className="space-y-4 lg:sticky lg:top-6">
              <VideoPlayer
                ref={playerRef}
                src={recipe.video_url}
                dishTitle={recipe.dish}
                posterUrl={recipe.steps[0]?.reference_frame_url ?? null}
              />

              {status.trace.length > 0 && (
                <details className="andaaz-disclosure rounded-2xl border border-[#e5dccf] bg-white p-4 shadow-sm">
                  <summary className="flex items-center gap-2 text-sm font-semibold text-stone-800">
                    <ChevronDown
                      className="disclosure-chevron h-4 w-4 shrink-0 text-stone-600"
                      aria-hidden="true"
                    />
                    <Terminal className="h-4 w-4 shrink-0 text-orange-700" aria-hidden="true" />
                    <span>Agent Tool Trace ({status.trace.length})</span>
                  </summary>
                  <ul className="mt-3 space-y-2 pl-6 text-xs text-stone-700">
                    {status.trace.map((entry, idx) => (
                      <li
                        key={`${entry.tool}-${idx}`}
                        className="rounded-lg border border-[#eee7db] bg-[#fbf8f3] px-3 py-2"
                      >
                        <span className="font-mono font-semibold text-orange-800">
                          {entry.tool}
                        </span>{" "}
                        <span>{entry.summary}</span>
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </div>

            <div className="space-y-5">
              {/* Prep & Equipment Card */}
              <section
                aria-labelledby="prep-heading"
                className="rounded-2xl border border-[#e5dccf] bg-white p-5 shadow-sm"
              >
                <div className="flex items-center gap-2">
                  <Utensils className="h-5 w-5 text-orange-700" aria-hidden="true" />
                  <h2 id="prep-heading" className="text-lg font-bold text-stone-900">
                    Prep &amp; Equipment
                  </h2>
                </div>
                {recipe.prep_equipment.length > 0 ? (
                  <ul className="mt-3 flex flex-wrap gap-2">
                    {recipe.prep_equipment.map((item) => (
                      <li
                        key={item}
                        className="rounded-full border border-[#e5dccf] bg-[#faf7f2] px-3 py-1 text-sm font-medium text-stone-800"
                      >
                        {item}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-2 text-sm text-stone-600">
                    Heavy-bottomed kadhai and a wide spatula.
                  </p>
                )}
              </section>

              {/* Step Cards */}
              <section aria-labelledby="steps-heading" className="space-y-4">
                <h2 id="steps-heading" className="text-xl font-bold text-stone-900">
                  Step-by-Step Visual Guide ({recipe.steps.length} steps)
                </h2>
                <div className="space-y-4">
                  {recipe.steps.map((step) => (
                    <StepCard
                      key={step.n}
                      step={step}
                      onSeek={(ts) => playerRef.current?.seekTo(ts)}
                    />
                  ))}
                </div>
              </section>
            </div>
          </div>

          {evalSummary && <EvalTable summary={evalSummary} />}
        </div>
      )}
    </div>
  );
}
