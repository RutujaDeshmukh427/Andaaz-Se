"use client";

import { forwardRef, useImperativeHandle, useRef } from "react";

export interface VideoPlayerHandle {
  seekTo: (seconds: number) => void;
}

interface VideoPlayerProps {
  src: string;
  dishTitle: string;
  posterUrl?: string | null;
}

const VideoPlayer = forwardRef<VideoPlayerHandle, VideoPlayerProps>(
  function VideoPlayer({ src, dishTitle, posterUrl }, ref) {
    const videoRef = useRef<HTMLVideoElement | null>(null);

    useImperativeHandle(ref, () => ({
      seekTo(seconds: number) {
        const el = videoRef.current;
        if (!el) return;
        const target = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
        el.currentTime = target;
        void el.play().catch(() => {
          // Ignore autoplay restrictions when seeking programmatically
        });
        el.scrollIntoView({ behavior: "smooth", block: "nearest" });
      },
    }));

    return (
      <section aria-label="Dadi cooking video player" className="rounded-2xl border border-[#e5dccf] bg-white p-3 shadow-sm">
        <div className="overflow-hidden rounded-xl bg-stone-950 aspect-video">
          <video
            ref={videoRef}
            src={src}
            controls
            preload="metadata"
            width={1280}
            height={720}
            poster={posterUrl ?? undefined}
            aria-label={`Cooking video for ${dishTitle}`}
            className="h-full w-full object-contain"
          />
        </div>
        <p className="mt-2.5 px-1 text-xs text-stone-600">
          Click any step timestamp (<span className="font-mono font-medium text-orange-800">MM:SS</span>) to jump directly to Dadi&apos;s gesture or pan checkpoint.
        </p>
      </section>
    );
  }
);

export default VideoPlayer;
