import { ChevronDown, Eye, Play, Scale, ShieldAlert } from "lucide-react";
import ConfidenceBadge from "@/components/ConfidenceBadge";
import type { StepWithMedia } from "@/lib/types";

interface StepCardProps {
  step: StepWithMedia;
  onSeek: (timestamp: number) => void;
}

export function formatTimestamp(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export default function StepCard({ step, onSeek }: StepCardProps) {
  const formattedTime = formatTimestamp(step.timestamp);
  const showAdjustNote =
    step.quantity &&
    (step.quantity.confidence === "low" || step.quantity.confidence === "medium");

  return (
    <article className="rounded-2xl border border-[#e5dccf] bg-white p-5 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          <span className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-orange-700 text-sm font-bold text-white">
            {step.n}
          </span>
          <h3 className="text-lg font-semibold leading-snug text-stone-900">
            {step.action}
          </h3>
        </div>

        <button
          type="button"
          onClick={() => onSeek(step.timestamp)}
          aria-label={`Seek video to ${formattedTime} for step ${step.n}`}
          className="inline-flex min-h-9 items-center gap-1.5 rounded-full border border-orange-300 bg-orange-50 px-3 py-1 text-xs font-semibold text-orange-900 transition hover:bg-orange-100"
        >
          <Play className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
          <span className="font-mono">{formattedTime}</span>
        </button>
      </div>

      {/* Dadi's quote */}
      <figure className="mt-3.5 rounded-xl border-l-4 border-amber-500 bg-[#fbf6ee] px-4 py-3">
        <blockquote className="font-serif text-base italic text-stone-800">
          &ldquo;{step.dadi_quote}&rdquo;
        </blockquote>
        <figcaption className="mt-1 text-xs text-stone-600">
          Dadi at <span className="font-mono">{formattedTime}</span>
        </figcaption>
      </figure>

      {/* Quantity range & confidence */}
      {step.quantity && (
        <div className="mt-4 rounded-xl border border-[#e5dccf] bg-[#faf7f2] p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Scale className="h-4 w-4 text-orange-800" aria-hidden="true" />
              <span className="text-base font-bold text-stone-900">
                {step.quantity.low} – {step.quantity.high} {step.quantity.unit}
              </span>
            </div>
            <ConfidenceBadge confidence={step.quantity.confidence} />
          </div>
          <p className="mt-1.5 text-sm text-stone-700">
            <span className="font-medium text-stone-900">Visual basis:</span>{" "}
            {step.quantity.basis}
          </p>
          {showAdjustNote && (
            <p className="mt-2 rounded-lg bg-amber-100/80 px-2.5 py-1.5 text-xs font-semibold text-amber-950">
              Add less, taste, then adjust.
            </p>
          )}
        </div>
      )}

      {/* Visual checkpoint + reference frame */}
      <div className="mt-4 grid gap-4 sm:grid-cols-[1fr_200px]">
        <div className="rounded-xl border border-orange-200 bg-orange-50/70 p-3.5">
          <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-orange-900">
            <Eye className="h-4 w-4" aria-hidden="true" />
            <span>Don&apos;t move on until…</span>
          </div>
          <p className="mt-1.5 text-sm font-medium text-stone-900">
            {step.dont_move_on_until}
          </p>
          {step.taste_check && (
            <p className="mt-2 border-t border-orange-200/80 pt-2 text-xs text-stone-700">
              <span className="font-semibold text-stone-900">Taste check:</span>{" "}
              {step.taste_check}
            </p>
          )}
        </div>

        <div className="overflow-hidden rounded-xl border border-[#e5dccf] bg-stone-100">
          {step.reference_frame_url ? (
            // eslint-disable-next-line @next/next/no-img-element -- Dynamic presigned S3 URLs across arbitrary user buckets
            <img
              src={step.reference_frame_url}
              alt={`Reference pan frame for step ${step.n}: ${step.dont_move_on_until}`}
              width={480}
              height={270}
              loading="lazy"
              className="h-full w-full object-cover"
            />
          ) : (
            <div className="flex h-full min-h-28 items-center justify-center p-3 text-center text-xs text-stone-500">
              Frame key: {step.reference_frame}
            </div>
          )}
        </div>
      </div>

      {/* Collapsible What can go wrong */}
      <details className="andaaz-disclosure mt-4 rounded-xl border border-[#e5dccf] bg-stone-50/80 px-3.5 py-2.5">
        <summary className="flex items-center gap-2 text-sm font-semibold text-stone-800">
          <ChevronDown
            className="disclosure-chevron h-4 w-4 shrink-0 text-stone-600"
            aria-hidden="true"
          />
          <ShieldAlert className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
          <span>What can go wrong</span>
        </summary>
        <p className="mt-2 pl-6 text-sm text-stone-700">
          {step.what_can_go_wrong}
        </p>
      </details>
    </article>
  );
}
