"use client";

import { useEffect, useId, useRef } from "react";
import {
  Check,
  ChevronDown,
  Eye,
  Play,
  Scale,
  ShieldAlert,
  X,
  ZoomIn,
} from "lucide-react";
import ConfidenceBadge from "@/components/ConfidenceBadge";
import type { StepWithMedia } from "@/lib/types";

interface StepCardProps {
  step: StepWithMedia;
  onSeek: (timestamp: number) => void;
  isDone?: boolean;
  onToggleDone?: () => void;
}

export function formatTimestamp(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export default function StepCard({
  step,
  onSeek,
  isDone = false,
  onToggleDone,
}: StepCardProps) {
  const formattedTime = formatTimestamp(step.timestamp);
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const dialogTitleId = useId();

  const showAdjustNote =
    step.quantity &&
    (step.quantity.confidence === "low" || step.quantity.confidence === "medium");

  const quantityLabel = step.quantity
    ? step.quantity.low === step.quantity.high
      ? `${step.quantity.low} ${step.quantity.unit}`
      : `${step.quantity.low} – ${step.quantity.high} ${step.quantity.unit}`
    : null;

  // Fallback light-dismiss for browsers without native <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;

    const handleClick = (event: MouseEvent) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!inside) dialog.close();
    };

    dialog.addEventListener("click", handleClick);
    return () => dialog.removeEventListener("click", handleClick);
  }, []);

  const openLightbox = () => {
    const dialog = dialogRef.current;
    if (dialog && !dialog.open) {
      dialog.showModal();
    }
  };

  return (
    <article
      className={`rounded-2xl border bg-white p-4 shadow-sm transition-colors ${
        isDone ? "border-emerald-300/90" : "border-[#e5dccf]"
      }`}
    >
      {/* Header row */}
      <div className="flex items-start justify-between gap-2.5">
        <div className="flex min-w-0 items-start gap-2.5">
          <span
            className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-xs font-bold text-white transition-colors ${
              isDone ? "bg-emerald-700" : "bg-orange-700"
            }`}
            aria-hidden="true"
          >
            {isDone ? <Check className="h-4 w-4" strokeWidth={2.5} /> : step.n}
          </span>
          <h3 className="text-base font-semibold leading-snug text-stone-900 sm:text-[1.0625rem]">
            {step.action}
          </h3>
        </div>

        <button
          type="button"
          onClick={() => onSeek(step.timestamp)}
          aria-label={`Seek video to ${formattedTime} for step ${step.n}`}
          className="step-action-btn inline-flex min-h-8 shrink-0 items-center gap-1 rounded-full border border-orange-300 bg-orange-50 px-2.5 py-1 text-xs font-semibold text-orange-900 hover:border-orange-500 hover:bg-orange-100"
        >
          <Play className="h-3 w-3 fill-current" aria-hidden="true" />
          <span className="font-mono">{formattedTime}</span>
        </button>
      </div>

      {/* Balanced 2-column body so the full step fits comfortably in one screen */}
      <div className="mt-3 grid items-start gap-3 sm:grid-cols-[minmax(0,1fr)_200px] lg:grid-cols-[minmax(0,1fr)_215px]">
        <div className="min-w-0 space-y-2.5">
          {/* Dadi's quote */}
          <figure className="rounded-xl border-l-4 border-amber-500 bg-[#fbf6ee] px-3 py-2">
            <blockquote className="font-serif text-[0.95rem] italic leading-snug text-stone-800">
              &ldquo;{step.dadi_quote}&rdquo;
            </blockquote>
            <figcaption className="mt-1 text-[11px] font-medium text-stone-600">
              Dadi at <span className="font-mono">{formattedTime}</span>
            </figcaption>
          </figure>

          {/* Quantity range & confidence */}
          {step.quantity && quantityLabel && (
            <div className="rounded-xl border border-[#e5dccf] bg-[#faf7f2] px-3 py-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <Scale className="h-4 w-4 shrink-0 text-orange-800" aria-hidden="true" />
                  <span className="text-sm font-bold text-stone-900 sm:text-[0.95rem]">
                    {quantityLabel}
                  </span>
                </div>
                <ConfidenceBadge confidence={step.quantity.confidence} />
              </div>
              <p className="mt-1 text-xs leading-relaxed text-stone-700">
                <span className="font-semibold text-stone-900">Visual basis:</span>{" "}
                {step.quantity.basis}
              </p>
              {showAdjustNote && (
                <p className="mt-1.5 rounded-md bg-amber-100/80 px-2 py-1 text-[11px] font-semibold text-amber-950">
                  Add less, taste, then adjust.
                </p>
              )}
            </div>
          )}

          {/* Visual checkpoint */}
          <div className="rounded-xl border border-orange-200 bg-orange-50/70 px-3 py-2">
            <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wide text-orange-900">
              <Eye className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Don&apos;t move on until…</span>
            </div>
            <p className="mt-1 text-sm font-medium leading-snug text-stone-900">
              {step.dont_move_on_until}
            </p>
            {step.taste_check && (
              <p className="mt-1.5 border-t border-orange-200/80 pt-1.5 text-xs text-stone-700">
                <span className="font-semibold text-stone-900">Taste check:</span>{" "}
                {step.taste_check}
              </p>
            )}
          </div>
        </div>

        {/* Capped-height interactive pan reference photo */}
        <div className="w-full overflow-hidden rounded-xl border border-[#e5dccf] bg-stone-100">
          {step.reference_frame_url ? (
            <>
              <button
                type="button"
                onClick={openLightbox}
                aria-label={`Inspect full reference frame for step ${step.n}`}
                className="step-frame-trigger group relative block w-full cursor-zoom-in overflow-hidden bg-stone-900"
              >
                {/* eslint-disable-next-line @next/next/no-img-element -- Dynamic presigned S3 URLs across arbitrary user buckets */}
                <img
                  src={step.reference_frame_url}
                  alt={`Reference pan frame for step ${step.n}: ${step.dont_move_on_until}`}
                  width={480}
                  height={360}
                  loading="lazy"
                  className="aspect-[4/3] max-h-[250px] w-full object-cover transition-transform duration-200 group-hover:scale-[1.03] sm:aspect-[4/5]"
                />
                <span className="step-frame-cue pointer-events-none absolute inset-x-0 bottom-0 flex items-center justify-center gap-1.5 bg-gradient-to-t from-stone-950/85 via-stone-950/45 to-transparent px-2.5 pb-2 pt-6 text-xs font-semibold text-white">
                  <ZoomIn className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Inspect frame</span>
                </span>
              </button>

              <dialog
                ref={dialogRef}
                {...({ closedby: "any" } as Record<string, string>)}
                aria-labelledby={dialogTitleId}
                className="frame-lightbox"
              >
                <div className="flex flex-col">
                  <div className="flex items-start justify-between gap-3 border-b border-[#e5dccf] px-4 py-3">
                    <div className="min-w-0">
                      <p className="text-[11px] font-bold uppercase tracking-wide text-orange-800">
                        Step {step.n} Pan Checkpoint ·{" "}
                        <span className="font-mono">{formattedTime}</span>
                      </p>
                      <h4
                        id={dialogTitleId}
                        className="mt-0.5 text-sm font-semibold text-stone-900"
                      >
                        {step.action}
                      </h4>
                    </div>
                    <form method="dialog">
                      <button
                        type="submit"
                        aria-label="Close reference frame preview"
                        className="step-action-btn inline-flex h-8 w-8 items-center justify-center rounded-full border border-stone-400 bg-white text-stone-800 hover:bg-stone-100"
                      >
                        <X className="h-4 w-4" aria-hidden="true" />
                      </button>
                    </form>
                  </div>

                  <div className="flex items-center justify-center bg-stone-950 p-2">
                    {/* eslint-disable-next-line @next/next/no-img-element -- Dynamic presigned S3 URLs across arbitrary user buckets */}
                    <img
                      src={step.reference_frame_url}
                      alt={`Full reference pan frame for step ${step.n}: ${step.dont_move_on_until}`}
                      className="max-h-[65dvh] w-auto max-w-full rounded-md object-contain"
                    />
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3 bg-[#fbf8f3] px-4 py-3 text-xs">
                    <p className="min-w-0 flex-1 text-stone-800">
                      <span className="font-bold text-orange-900">
                        Don&apos;t move on until:
                      </span>{" "}
                      {step.dont_move_on_until}
                    </p>
                    <button
                      type="button"
                      onClick={() => {
                        dialogRef.current?.close();
                        onSeek(step.timestamp);
                      }}
                      className="step-action-btn inline-flex min-h-8 shrink-0 items-center gap-1.5 rounded-full bg-orange-700 px-3 py-1 font-semibold text-white hover:bg-orange-800"
                    >
                      <Play className="h-3 w-3 fill-current" aria-hidden="true" />
                      <span>Play {formattedTime}</span>
                    </button>
                  </div>
                </div>
              </dialog>
            </>
          ) : (
            <div className="flex aspect-[4/3] w-full items-center justify-center p-3 text-center text-xs text-stone-500">
              Frame key: {step.reference_frame}
            </div>
          )}
        </div>
      </div>

      {/* Footer row: What can go wrong + interactive cook-along toggle */}
      <div className="mt-3 flex flex-wrap items-start justify-between gap-2">
        <details className="andaaz-disclosure min-w-0 flex-1 rounded-xl border border-[#e5dccf] bg-stone-50/80 px-3 py-2">
          <summary className="flex items-center gap-1.5 text-xs font-semibold text-stone-800">
            <ChevronDown
              className="disclosure-chevron h-3.5 w-3.5 shrink-0 text-stone-600"
              aria-hidden="true"
            />
            <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-rose-700" aria-hidden="true" />
            <span>What can go wrong</span>
          </summary>
          <p className="mt-1.5 pl-5 text-xs leading-relaxed text-stone-700">
            {step.what_can_go_wrong}
          </p>
        </details>

        {onToggleDone && (
          <button
            type="button"
            aria-pressed={isDone}
            onClick={onToggleDone}
            className={`step-action-btn inline-flex min-h-[34px] shrink-0 items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-semibold ${
              isDone
                ? "border-emerald-700 bg-emerald-700 text-white hover:bg-emerald-800"
                : "border-stone-500 bg-white text-stone-800 hover:border-emerald-700 hover:bg-emerald-50 hover:text-emerald-900"
            }`}
          >
            <Check className="h-3.5 w-3.5" strokeWidth={2.5} aria-hidden="true" />
            <span>{isDone ? "Done" : "Mark done"}</span>
          </button>
        )}
      </div>
    </article>
  );
}
