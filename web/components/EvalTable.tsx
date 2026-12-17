import { Check, X } from "lucide-react";
import type { EvalSummary } from "@/lib/types";

interface EvalTableProps {
  summary: EvalSummary;
}

export default function EvalTable({ summary }: EvalTableProps) {
  if (summary.rows.length === 0) return null;

  return (
    <section className="rounded-2xl border border-[#e5dccf] bg-white p-5 shadow-sm">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 id="eval-table-heading" className="text-lg font-bold text-stone-900">
            Quantity Calibration vs. Weighed Bowls
          </h2>
          {summary.notes && (
            <p className="mt-0.5 text-xs text-stone-600">{summary.notes}</p>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-3 text-xs font-semibold">
          <span className="rounded-full bg-emerald-100 px-3 py-1 text-emerald-900">
            {summary.insideRangeCount}/{summary.matchedCount} inside range
          </span>
          {summary.meanMidpointErrorG !== null && (
            <span className="rounded-full bg-[#f5efe6] px-3 py-1 text-stone-800">
              Mean midpoint error: {summary.meanMidpointErrorG} g
            </span>
          )}
        </div>
      </div>

      <div
        tabIndex={0}
        role="region"
        aria-labelledby="eval-table-heading"
        className="eval-table-wrapper mt-4 rounded-xl border border-[#e5dccf]"
      >
        <table className="eval-table text-left text-sm">
          <caption className="sr-only">
            Comparison of estimated quantity ranges converted to grams against ground truth weighed ingredients
          </caption>
          <thead className="bg-[#f5efe6] text-xs font-semibold uppercase tracking-wide text-stone-700">
            <tr>
              <th scope="col" className="px-4 py-2.5">
                Step &amp; Ingredient
              </th>
              <th scope="col" className="px-4 py-2.5">
                Estimated Range
              </th>
              <th scope="col" className="px-4 py-2.5">
                Converted (g)
              </th>
              <th scope="col" className="px-4 py-2.5">
                Actual (g)
              </th>
              <th scope="col" className="px-4 py-2.5">
                Inside Range
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#eee7db]">
            {summary.rows.map((row) => (
              <tr key={row.stepKey} className="bg-white">
                <th scope="row" className="px-4 py-3 font-semibold text-stone-900">
                  Step {row.stepN}: {row.ingredient}
                </th>
                <td data-label="Estimated Range" className="px-4 py-3 text-stone-700">
                  {row.estimatedRangeDisplay}
                </td>
                <td data-label="Converted (g)" className="px-4 py-3 font-mono text-xs text-stone-700">
                  {row.estimatedLowG !== null && row.estimatedHighG !== null
                    ? `${row.estimatedLowG} - ${row.estimatedHighG} g`
                    : "N/A"}
                </td>
                <td data-label="Actual (g)" className="px-4 py-3 font-mono text-xs font-semibold text-stone-900">
                  {row.actualG} g
                </td>
                <td data-label="Inside Range" className="px-4 py-3">
                  {row.insideRange === true ? (
                    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-800">
                      <Check className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Yes</span>
                    </span>
                  ) : row.insideRange === false ? (
                    <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 text-xs font-semibold text-rose-800">
                      <X className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>No ({row.midpointErrorG} g err)</span>
                    </span>
                  ) : (
                    <span className="text-xs text-stone-500">Unmatched</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
