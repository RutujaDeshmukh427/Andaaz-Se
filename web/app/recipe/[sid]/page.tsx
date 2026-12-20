"use client";

import { use, useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { ArrowLeft, ChevronDown, Clock, RefreshCw, Terminal, Utensils } from "lucide-react";
import EvalTable from "@/components/EvalTable";
import ProgressTimeline from "@/components/ProgressTimeline";
import StepCarousel from "@/components/StepCarousel";
import VideoPlayer, { type VideoPlayerHandle } from "@/components/VideoPlayer";
import { evaluateRecipeAgainstGroundTruth } from "@/lib/eval";
import type {
  GroundTruthEntry,
  JobStatus,
  RecipeResponse,
  StepWithMedia,
} from "@/lib/types";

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
  const [pollNonce, setPollNonce] = useState(0);

  const [groundTruth, setGroundTruth] = useState<Record<string, GroundTruthEntry>>({});
  const [evalNotes, setEvalNotes] = useState<string | undefined>(undefined);
  const [activeStep, setActiveStep] = useState<StepWithMedia | null>(null);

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
            if (resp.status !== 404 && resp.status !== 400) {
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
          try {
            await loadRecipe();
          } catch (recipeErr) {
            if (!cancelled) {
              setStatusError(
                recipeErr instanceof Error
                  ? recipeErr.message
                  : "Recipe completed, but could not be loaded."
              );
            }
          }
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
  }, [sid, loadRecipe, pollNonce]);

  useEffect(() => {
    if (status.stage !== "done") return;
    let active = true;
    fetch(`/api/eval?sid=${encodeURIComponent(sid)}`, { cache: "no-store" })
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
  }, [sid, status.stage]);

  const handleRetry = async (force = false) => {
    setRetrying(true);
    setStatusError(null);
    setRecipe(null);
    setGroundTruth({});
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
      setPollNonce((n) => n + 1);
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
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-stone-700 hover:text-orange-800"
        >
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
          <span>Back to uploads</span>
        </Link>

        <div className="flex items-center gap-2.5">
          <span className="rounded-lg bg-[#f5efe6] px-2.5 py-1 font-mono text-xs text-stone-700">
            Session: {sid}
          </span>
          {status.stage === "done" && (
            <button
              type="button"
              disabled={retrying}
              onClick={() => void handleRetry(true)}
              className="step-action-btn inline-flex items-center gap-1.5 rounded-lg border border-[#d6c9b8] bg-white px-2.5 py-1 text-xs font-semibold text-stone-700 hover:bg-stone-50 disabled:opacity-50"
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
            onClick={() => void handleRetry(status.stage === "done")}
            className="mt-3 rounded-lg bg-rose-700 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-800"
          >
            {status.stage === "done" ? "Re-run Pipeline" : "Start / Retry Processing"}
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
        <div className="space-y-4">
          <header className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[#e5dccf] pb-3">
            <h1 className="text-2xl font-bold tracking-tight text-stone-900 sm:text-3xl">
              {recipe.dish}
            </h1>
            {recipe.total_active_time && (
              <p className="inline-flex items-center gap-1.5 text-xs font-semibold text-stone-700 sm:text-sm">
                <Clock className="h-4 w-4 text-orange-700" aria-hidden="true" />
                <span>Total active time: {recipe.total_active_time}</span>
              </p>
            )}
          </header>

          {/* Two-column viewer: compact adaptive video left, interactive slide guide right */}
          <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,36%)_minmax(0,64%)]">
            <div className="space-y-3 lg:sticky lg:top-4">
              <VideoPlayer
                ref={playerRef}
                src={recipe.video_url}
                dishTitle={recipe.dish}
                posterUrl={recipe.steps[0]?.reference_frame_url ?? null}
                activeStepLabel={activeStep ? `Step ${activeStep.n}` : null}
                activeStepTimestamp={activeStep?.timestamp ?? null}
              />

              {status.trace.length > 0 && (
                <details className="andaaz-disclosure rounded-2xl border border-[#e5dccf] bg-white px-3.5 py-2.5 shadow-sm">
                  <summary className="flex items-center gap-2 text-xs font-semibold text-stone-800 sm:text-sm">
                    <ChevronDown
                      className="disclosure-chevron h-4 w-4 shrink-0 text-stone-600"
                      aria-hidden="true"
                    />
                    <Terminal className="h-4 w-4 shrink-0 text-orange-700" aria-hidden="true" />
                    <span>Agent Tool Trace ({status.trace.length})</span>
                  </summary>
                  <ul className="mt-2.5 space-y-1.5 pl-6 text-xs text-stone-700">
                    {status.trace.map((entry, idx) => (
                      <li
                        key={`${entry.tool}-${idx}`}
                        className="rounded-lg border border-[#eee7db] bg-[#fbf8f3] px-3 py-1.5"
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

            <div className="min-w-0 space-y-3.5">
              {/* Compact Prep & Equipment Strip */}
              <section
                aria-labelledby="prep-heading"
                className="flex flex-wrap items-center gap-2 rounded-2xl border border-[#e5dccf] bg-white px-3.5 py-2.5 shadow-sm"
              >
                <div className="flex shrink-0 items-center gap-1.5 pr-1">
                  <Utensils className="h-4 w-4 text-orange-700" aria-hidden="true" />
                  <h2 id="prep-heading" className="text-xs font-bold uppercase tracking-wide text-stone-900">
                    Prep
                  </h2>
                </div>
                {recipe.prep_equipment.length > 0 ? (
                  <ul className="flex flex-wrap gap-1.5">
                    {recipe.prep_equipment.map((item) => (
                      <li
                        key={item}
                        className="rounded-full border border-[#e5dccf] bg-[#faf7f2] px-2.5 py-0.5 text-xs font-medium text-stone-800"
                      >
                        {item}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-xs text-stone-600">
                    Heavy-bottomed kadhai and a wide spatula.
                  </p>
                )}
              </section>

              {/* Step-by-Step Horizontal Visual Guide */}
              <StepCarousel
                sessionId={sid}
                steps={recipe.steps}
                onSeek={(ts) => playerRef.current?.seekTo(ts)}
                onActiveStepChange={setActiveStep}
              />
            </div>
          </div>

          {evalSummary && <EvalTable summary={evalSummary} />}
        </div>
      )}
    </div>
  );
}
