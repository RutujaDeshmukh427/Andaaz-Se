import { AlertCircle, CheckCircle2, ChevronDown, Loader2, Terminal } from "lucide-react";
import type { JobStage, JobStatus } from "@/lib/types";

interface ProgressTimelineProps {
  status: JobStatus;
  onRetry: () => void;
  retrying?: boolean;
}

const STAGES: { key: JobStage; label: string; detail: string }[] = [
  {
    key: "uploaded",
    label: "Uploaded",
    detail: "Video stored securely in Amazon S3",
  },
  {
    key: "transcribing",
    label: "Transcribing",
    detail: "Amazon Transcribe extracting Hinglish speech & word timestamps",
  },
  {
    key: "analyzing",
    label: "Analyzing",
    detail: "Strands Agent inspecting sharp pan frames via Amazon Bedrock Nova Pro",
  },
  {
    key: "writing",
    label: "Writing",
    detail: "Validating beginner-ready recipe schema & saving to S3",
  },
  {
    key: "done",
    label: "Done",
    detail: "Recipe ready with aligned timestamps and visual checkpoints",
  },
];

export default function ProgressTimeline({
  status,
  onRetry,
  retrying = false,
}: ProgressTimelineProps) {
  const currentIdx = Math.max(
    0,
    STAGES.findIndex((s) => s.key === status.stage)
  );
  const progressValue =
    status.stage === "done"
      ? 4
      : status.stage === "failed"
        ? undefined
        : currentIdx;

  return (
    <section
      aria-label="Recipe generation progress"
      className="mx-auto max-w-3xl rounded-2xl border border-[#e5dccf] bg-white p-6 shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-stone-900">
            Turning Dadi&apos;s video into a recipe
          </h2>
          <p className="mt-1 text-sm text-stone-600" aria-live="polite">
            {status.stage === "failed"
              ? "Processing stopped due to an error."
              : STAGES[currentIdx]?.detail}
          </p>
        </div>
        <span className="rounded-full bg-[#f5efe6] px-3 py-1 font-mono text-xs font-semibold uppercase tracking-wide text-stone-800">
          {status.stage}
        </span>
      </div>

      <div className="mt-5">
        <label htmlFor="pipeline-progress" className="sr-only">
          Pipeline completion progress
        </label>
        <progress
          id="pipeline-progress"
          className="andaaz-progress"
          max={4}
          value={progressValue}
        />
      </div>

      <ol className="mt-6 grid gap-3 sm:grid-cols-5">
        {STAGES.map((stage, idx) => {
          const isDone =
            status.stage === "done" ||
            (status.stage !== "failed" && idx < currentIdx);
          const isCurrent =
            status.stage !== "failed" &&
            status.stage !== "done" &&
            idx === currentIdx;

          return (
            <li
              key={stage.key}
              aria-current={isCurrent ? "step" : undefined}
              className={`rounded-xl border p-3 text-left ${
                isDone
                  ? "border-emerald-300 bg-emerald-50/80 text-emerald-950"
                  : isCurrent
                    ? "border-orange-400 bg-orange-50 text-orange-950"
                    : "border-[#e5dccf] bg-[#faf7f2] text-stone-600"
              }`}
            >
              <div className="flex items-center gap-2 text-sm font-semibold">
                {isDone ? (
                  <CheckCircle2
                    className="h-4 w-4 shrink-0 text-emerald-700"
                    aria-hidden="true"
                  />
                ) : isCurrent ? (
                  <Loader2
                    className="h-4 w-4 shrink-0 animate-spin text-orange-700"
                    aria-hidden="true"
                  />
                ) : (
                  <span className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full border border-stone-400 text-[10px]">
                    {idx + 1}
                  </span>
                )}
                <span>{stage.label}</span>
              </div>
            </li>
          );
        })}
      </ol>

      {status.stage === "failed" && (
        <div
          role="alert"
          className="mt-6 rounded-xl border border-rose-300 bg-rose-50 p-4 text-rose-950"
        >
          <div className="flex items-start gap-2.5">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" aria-hidden="true" />
            <div className="flex-1">
              <h3 className="text-sm font-bold">Pipeline failed</h3>
              <p className="mt-1 text-sm text-rose-900">
                {status.error || "An unexpected error occurred while processing the video."}
              </p>
              <button
                type="button"
                disabled={retrying}
                onClick={onRetry}
                className="mt-3 inline-flex items-center rounded-lg bg-rose-700 px-4 py-2 text-sm font-semibold text-white transition hover:bg-rose-800 disabled:opacity-60"
              >
                {retrying ? "Restarting..." : "Retry processing"}
              </button>
            </div>
          </div>
        </div>
      )}

      {status.trace.length > 0 && (
        <details className="andaaz-disclosure mt-6 rounded-xl border border-[#e5dccf] bg-stone-50 px-4 py-3" open>
          <summary className="flex items-center gap-2 text-sm font-semibold text-stone-800">
            <ChevronDown
              className="disclosure-chevron h-4 w-4 shrink-0 text-stone-600"
              aria-hidden="true"
            />
            <Terminal className="h-4 w-4 shrink-0 text-stone-600" aria-hidden="true" />
            <span>Agent Tool Trace ({status.trace.length})</span>
          </summary>
          <ul className="mt-3 space-y-2 pl-6 text-xs text-stone-700">
            {status.trace.map((entry, idx) => (
              <li
                key={`${entry.tool}-${idx}`}
                className="flex flex-wrap items-baseline gap-2 rounded-lg bg-white px-3 py-2 border border-[#eee7db]"
              >
                <span className="font-mono font-semibold text-orange-800">
                  {entry.tool}
                </span>
                <span>{entry.summary}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
