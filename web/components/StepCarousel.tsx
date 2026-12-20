"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Check, ChevronLeft, ChevronRight } from "lucide-react";
import StepCard from "@/components/StepCard";
import type { StepWithMedia } from "@/lib/types";

interface StepCarouselProps {
  sessionId: string;
  steps: StepWithMedia[];
  onSeek: (timestamp: number) => void;
  onActiveStepChange?: (step: StepWithMedia) => void;
}

interface PendingNavigation {
  targetIndex: number;
  originScrollLeft: number;
}

function getSlideSnapOffset(track: HTMLElement, slide: HTMLElement): number {
  const trackRect = track.getBoundingClientRect();
  const slideRect = slide.getBoundingClientRect();
  const desiredDelta = slideRect.left - trackRect.left;
  const maxScroll = Math.max(0, track.scrollWidth - track.clientWidth);
  const clampedTarget = Math.max(0, Math.min(maxScroll, track.scrollLeft + desiredDelta));
  return clampedTarget - track.scrollLeft;
}

function getNearestSlideIndex(track: HTMLElement): number {
  const slides = track.children;
  if (slides.length === 0) return 0;

  const maxScroll = Math.max(0, track.scrollWidth - track.clientWidth);
  if (maxScroll > 0 && track.scrollLeft >= maxScroll - 2) {
    return slides.length - 1;
  }

  const trackLeft = track.getBoundingClientRect().left;
  let nearestIdx = 0;
  let minDist = Infinity;
  for (let i = 0; i < slides.length; i++) {
    const slide = slides[i] as HTMLElement;
    const dist = Math.abs(slide.getBoundingClientRect().left - trackLeft);
    if (dist < minDist) {
      minDist = dist;
      nearestIdx = i;
    }
  }
  return nearestIdx;
}

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

export default function StepCarousel({
  sessionId,
  steps,
  onSeek,
  onActiveStepChange,
}: StepCarouselProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const progressBarRef = useRef<HTMLDivElement | null>(null);
  const prevBtnRef = useRef<HTMLButtonElement | null>(null);
  const nextBtnRef = useRef<HTMLButtonElement | null>(null);

  const pendingRef = useRef<PendingNavigation | null>(null);
  const settledIndexRef = useRef<number | null>(null);
  const rafIdRef = useRef<number | null>(null);
  const settleTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const [activeIndex, setActiveIndex] = useState(0);
  const [settledIndex, setSettledIndex] = useState(0);
  const [announcement, setAnnouncement] = useState("");
  const [doneSteps, setDoneSteps] = useState<number[]>([]);

  const totalSteps = steps.length;
  const hasMultipleSteps = totalSteps > 1;
  const storageKey = `andaaz-done-steps:${sessionId}`;

  // Hydrate cook-along progress from localStorage (safe in SSR / private browsing)
  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(storageKey);
      if (!saved) return;
      const parsed = JSON.parse(saved);
      if (Array.isArray(parsed)) {
        setDoneSteps(parsed.filter((item): item is number => typeof item === "number"));
      }
    } catch {
      // Ignore storage access errors
    }
  }, [storageKey]);

  const toggleDone = useCallback(
    (stepNumber: number) => {
      setDoneSteps((prev) => {
        const next = prev.includes(stepNumber)
          ? prev.filter((n) => n !== stepNumber)
          : [...prev, stepNumber];
        try {
          window.localStorage.setItem(storageKey, JSON.stringify(next));
        } catch {
          // Ignore storage quota / privacy mode errors
        }
        return next;
      });
    },
    [storageKey]
  );

  // Sync active step metadata with the video player
  useEffect(() => {
    const active = steps[activeIndex];
    if (active && onActiveStepChange) {
      onActiveStepChange(active);
    }
  }, [activeIndex, steps, onActiveStepChange]);

  const applySettledState = useCallback(
    (index: number, announceChange: boolean) => {
      const clamped = Math.max(0, Math.min(Math.max(0, totalSteps - 1), index));

      // Redirect focus before React disables a focused boundary button
      if (hasMultipleSteps) {
        if (clamped <= 0 && document.activeElement === prevBtnRef.current) {
          nextBtnRef.current?.focus();
        } else if (
          clamped >= totalSteps - 1 &&
          document.activeElement === nextBtnRef.current
        ) {
          prevBtnRef.current?.focus();
        }
      }

      const prevSettled = settledIndexRef.current;
      settledIndexRef.current = clamped;
      setSettledIndex(clamped);
      setActiveIndex((prev) => (prev === clamped ? prev : clamped));

      if (announceChange && prevSettled !== null && prevSettled !== clamped) {
        setAnnouncement(`Step ${clamped + 1} of ${totalSteps}`);
      }
    },
    [hasMultipleSteps, totalSteps]
  );

  useEffect(() => {
    const track = trackRef.current;
    if (!track || totalSteps === 0) return;

    // Initial silent sync (never announce on load)
    const initialIdx = getNearestSlideIndex(track);
    pendingRef.current = null;
    applySettledState(initialIdx, false);

    const supportsNativeProgress =
      CSS.supports("(animation-timeline: scroll()) and (timeline-scope: --x)") &&
      window.matchMedia("(prefers-reduced-motion: no-preference)").matches;

    const updateFallbackProgress = () => {
      if (supportsNativeProgress || !progressBarRef.current) return;
      const start = 1 / Math.max(1, totalSteps);
      const maxScroll = Math.max(0, track.scrollWidth - track.clientWidth);
      const ratio = maxScroll > 0 ? Math.min(1, Math.max(0, track.scrollLeft / maxScroll)) : 1;
      const scale = start + (1 - start) * ratio;
      progressBarRef.current.style.transform = `scaleX(${scale})`;
    };

    updateFallbackProgress();

    const handleSettle = () => {
      const nearest = getNearestSlideIndex(track);
      const pending = pendingRef.current;

      // Ignore a stale settle at the exact origin position before a requested scroll moves
      if (
        pending !== null &&
        Math.abs(track.scrollLeft - pending.originScrollLeft) < 1 &&
        nearest !== pending.targetIndex
      ) {
        return;
      }

      pendingRef.current = null;
      applySettledState(nearest, true);
      updateFallbackProgress();
    };

    const supportsScrollEnd = "onscrollend" in window;

    const handleScroll = () => {
      updateFallbackProgress();

      // Skip live index recomputation during scripted scrolls to avoid stuttering
      if (pendingRef.current === null && rafIdRef.current === null) {
        rafIdRef.current = window.requestAnimationFrame(() => {
          rafIdRef.current = null;
          if (pendingRef.current !== null) return;
          const nearest = getNearestSlideIndex(track);
          setActiveIndex((prev) => (prev === nearest ? prev : nearest));
        });
      }

      if (!supportsScrollEnd) {
        if (settleTimerRef.current !== null) {
          clearTimeout(settleTimerRef.current);
        }
        settleTimerRef.current = setTimeout(() => {
          settleTimerRef.current = null;
          handleSettle();
        }, 150);
      }
    };

    track.addEventListener("scroll", handleScroll, { passive: true });
    if (supportsScrollEnd) {
      track.addEventListener("scrollend", handleSettle);
    }

    return () => {
      track.removeEventListener("scroll", handleScroll);
      if (supportsScrollEnd) {
        track.removeEventListener("scrollend", handleSettle);
      }
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
      if (settleTimerRef.current !== null) {
        clearTimeout(settleTimerRef.current);
        settleTimerRef.current = null;
      }
    };
  }, [applySettledState, totalSteps]);

  const scrollToIndex = (targetIdx: number) => {
    const track = trackRef.current;
    if (!track || totalSteps === 0) return;

    const clamped = Math.max(0, Math.min(totalSteps - 1, targetIdx));
    const slide = track.children[clamped] as HTMLElement | undefined;
    if (!slide) return;

    const delta = getSlideSnapOffset(track, slide);
    if (Math.abs(delta) < 1) {
      pendingRef.current = null;
      applySettledState(clamped, true);
      return;
    }

    pendingRef.current = {
      targetIndex: clamped,
      originScrollLeft: track.scrollLeft,
    };
    setActiveIndex(clamped);
    track.scrollBy({
      left: delta,
      behavior: prefersReducedMotion() ? "auto" : "smooth",
    });
  };

  const handleStepDelta = (offset: -1 | 1) => {
    const track = trackRef.current;
    if (!track) return;
    const baseIndex =
      pendingRef.current?.targetIndex ?? getNearestSlideIndex(track);
    scrollToIndex(baseIndex + offset);
  };

  const doneCount = steps.filter((s) => doneSteps.includes(s.n)).length;

  return (
    <section
      aria-labelledby="steps-heading"
      aria-roledescription={hasMultipleSteps ? "carousel" : undefined}
      className="step-carousel-section min-w-0 space-y-2.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h2 id="steps-heading" className="text-lg font-bold text-stone-900">
            Step-by-Step Visual Guide ({totalSteps})
          </h2>
          {doneCount > 0 && (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-700/30 bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-900">
              <Check className="h-3 w-3" strokeWidth={2.5} aria-hidden="true" />
              {doneCount} / {totalSteps} done
            </span>
          )}
        </div>

        {hasMultipleSteps && (
          <div className="flex items-center gap-1.5">
            <span
              aria-hidden="true"
              className="mr-1 font-mono text-xs font-semibold text-stone-700"
            >
              {activeIndex + 1} / {totalSteps}
            </span>
            <button
              ref={prevBtnRef}
              type="button"
              data-direction="previous"
              aria-label="Previous step"
              disabled={settledIndex <= 0}
              onClick={() => handleStepDelta(-1)}
              className="step-carousel-btn inline-flex min-h-8 min-w-8 items-center justify-center gap-1 rounded-full border border-stone-500 bg-white px-2 text-xs font-semibold text-stone-900 hover:border-orange-800 hover:bg-orange-50 hover:text-orange-950 disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:border-stone-500 disabled:hover:bg-white disabled:hover:text-stone-900 sm:px-2.5"
            >
              <ChevronLeft className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span className="hidden sm:inline">Prev</span>
            </button>
            <button
              ref={nextBtnRef}
              type="button"
              data-direction="next"
              aria-label="Next step"
              disabled={settledIndex >= totalSteps - 1}
              onClick={() => handleStepDelta(1)}
              className="step-carousel-btn inline-flex min-h-8 min-w-8 items-center justify-center gap-1 rounded-full border border-stone-500 bg-white px-2 text-xs font-semibold text-stone-900 hover:border-orange-800 hover:bg-orange-50 hover:text-orange-950 disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:border-stone-500 disabled:hover:bg-white disabled:hover:text-stone-900 sm:px-2.5"
            >
              <span className="hidden sm:inline">Next</span>
              <ChevronRight className="h-4 w-4 shrink-0" aria-hidden="true" />
            </button>
          </div>
        )}
      </div>

      {/* Continuous scroll-linked progress indicator */}
      {hasMultipleSteps && (
        <div className="step-carousel-progress" aria-hidden="true">
          <div
            ref={progressBarRef}
            className="step-carousel-progress-bar"
            style={{
              ["--progress-start" as string]: String(1 / Math.max(1, totalSteps)),
            }}
          />
        </div>
      )}

      <div
        ref={trackRef}
        tabIndex={hasMultipleSteps ? 0 : undefined}
        role="group"
        aria-label="Recipe steps"
        className="step-carousel-track"
      >
        {steps.map((step, idx) => (
          <div
            key={step.n}
            role="group"
            aria-roledescription="slide"
            aria-label={`${idx + 1} of ${totalSteps}`}
            data-marker-name={`Go to step ${step.n}`}
            data-has-siblings={hasMultipleSteps ? "true" : "false"}
            className="step-carousel-slide"
          >
            <StepCard
              step={step}
              isDone={doneSteps.includes(step.n)}
              onToggleDone={() => toggleDone(step.n)}
              onSeek={onSeek}
            />
          </div>
        ))}
      </div>

      {hasMultipleSteps && (
        <>
          <p className="sr-only" role="status" aria-live="polite">
            {announcement}
          </p>

          <nav
            aria-label="Choose a step"
            className="flex flex-wrap items-center justify-center gap-1.5"
          >
            {steps.map((step, idx) => {
              const isDone = doneSteps.includes(step.n);
              return (
                <button
                  key={step.n}
                  type="button"
                  data-done={isDone ? "true" : "false"}
                  aria-current={idx === activeIndex ? "true" : undefined}
                  aria-label={`Go to step ${step.n}: ${step.action}${
                    isDone ? " (done)" : ""
                  }`}
                  title={`Step ${step.n}: ${step.action}`}
                  onClick={() => scrollToIndex(idx)}
                  className="step-carousel-marker inline-flex h-8 min-w-8 cursor-pointer items-center justify-center gap-0.5 rounded-full border border-stone-500 bg-white px-2 text-xs font-medium text-stone-800 hover:border-orange-800 hover:bg-orange-50 hover:text-orange-950"
                >
                  {isDone && (
                    <Check className="h-3 w-3 shrink-0" strokeWidth={2.5} aria-hidden="true" />
                  )}
                  <span>{step.n}</span>
                </button>
              );
            })}
          </nav>
        </>
      )}
    </section>
  );
}
