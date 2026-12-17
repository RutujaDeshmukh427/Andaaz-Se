import { AlertCircle, AlertTriangle, CheckCircle2 } from "lucide-react";
import type { Confidence } from "@/lib/types";

interface ConfidenceBadgeProps {
  confidence: Confidence;
}

const STYLES: Record<
  Confidence,
  {
    wrapper: string;
    label: string;
    Icon: typeof CheckCircle2;
  }
> = {
  high: {
    wrapper: "border-emerald-300 bg-emerald-50 text-emerald-900",
    label: "High confidence",
    Icon: CheckCircle2,
  },
  medium: {
    wrapper: "border-amber-300 bg-amber-50 text-amber-900",
    label: "Medium confidence",
    Icon: AlertTriangle,
  },
  low: {
    wrapper: "border-rose-300 bg-rose-50 text-rose-900",
    label: "Low confidence",
    Icon: AlertCircle,
  },
};

export default function ConfidenceBadge({ confidence }: ConfidenceBadgeProps) {
  const cfg = STYLES[confidence] ?? STYLES.low;
  const Icon = cfg.Icon;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${cfg.wrapper}`}
    >
      <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      <span>{cfg.label}</span>
    </span>
  );
}
