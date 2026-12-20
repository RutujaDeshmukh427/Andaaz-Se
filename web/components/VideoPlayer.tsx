"use client";

import { forwardRef, useImperativeHandle, useRef, useState } from "react";
import { Play } from "lucide-react";

export interface VideoPlayerHandle {
  seekTo: (seconds: number) => void;
}

interface VideoPlayerProps {
  src: string;
  dishTitle: string;
  posterUrl?: string | null;
  activeStepLabel?: string | null;
  activeStepTimestamp?: number | null;
}

function formatShortTime(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

const VideoPlayer = forwardRef<VideoPlayerHandle, VideoPlayerProps>(
  function VideoPlayer(
    { src, dishTitle, posterUrl, activeStepLabel, activeStepTimestamp },
    ref
  ) {
    const videoRef = useRef<HTMLVideoElement | null>(null);
    const [dimensions, setDimensions] = useState<{ w: number; h: number } | null>(
      null
    );

    const seekTo = (seconds: number) => {
      const el = videoRef.current;
      if (!el) return;
      const target = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
      el.currentTime = target;
      void el.play().catch(() => {
        // Ignore autoplay restrictions when seeking programmatically
      });
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    };

    useImperativeHandle(ref, () => ({ seekTo }));

    const isPortrait =
      dimensions !== null && dimensions.h > dimensions.w;

    return (
      <section
        aria-label="Dadi cooking video player"
        className="rounded-2xl border border-[#e5dccf] bg-white p-2.5 shadow-sm"
      >
        <div
          className={`flex items-center justify-center overflow-hidden rounded-xl bg-stone-950 ${
            isPortrait ? "h-[min(56dvh,430px)]" : "aspect-video max-h-[380px]"
          }`}
        >
          <video
            ref={videoRef}
            src={src}
            controls
            preload="metadata"
            width={dimensions?.w ?? 1280}
            height={dimensions?.h ?? 720}
            poster={posterUrl ?? undefined}
            aria-label={`Cooking video for ${dishTitle}`}
            onLoadedMetadata={(event) => {
              const el = event.currentTarget;
              if (el.videoWidth > 0 && el.videoHeight > 0) {
                setDimensions({ w: el.videoWidth, h: el.videoHeight });
              }
            }}
            className="h-full w-full object-contain"
          />
        </div>

        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 px-1 text-xs text-stone-600">
          <p className="leading-snug">
            Tap any <span className="font-mono font-semibold text-orange-800">MM:SS</span>{" "}
            timestamp to jump straight to that moment.
          </p>

          {activeStepLabel && typeof activeStepTimestamp === "number" && (
            <button
              type="button"
              onClick={() => seekTo(activeStepTimestamp)}
              className="step-action-btn inline-flex min-h-7 shrink-0 items-center gap-1 rounded-full border border-orange-300 bg-orange-50 px-2.5 py-1 font-semibold text-orange-900 hover:border-orange-500 hover:bg-orange-100"
            >
              <Play className="h-3 w-3 fill-current" aria-hidden="true" />
              <span>
                {activeStepLabel} ·{" "}
                <span className="font-mono">
                  {formatShortTime(activeStepTimestamp)}
                </span>
              </span>
            </button>
          )}
        </div>
      </section>
    );
  }
);

export default VideoPlayer;
