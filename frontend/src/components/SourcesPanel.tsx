"use client";

import { useState } from "react";
import { ChevronDown, ChevronUp, Pill } from "lucide-react";
import type { DrugSource } from "@/lib/types";

interface Props {
  sources: DrugSource[];
}

export default function SourcesPanel({ sources }: Props) {
  const [open, setOpen] = useState(false);

  if (!sources.length) return null;

  return (
    <div className="mt-3 border-t border-slate-600 pt-3">
      <button
        onClick={() => setOpen((v) => !v)}
        className="flex items-center gap-2 text-xs text-slate-400 hover:text-slate-200 transition-colors"
      >
        <Pill size={12} />
        <span>
          {sources.length} source{sources.length > 1 ? "s" : ""} retrieved
        </span>
        {open ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
      </button>

      {open && (
        <div className="mt-2 flex flex-col gap-2">
          {sources.map((s, idx) => (
            <div
              key={idx}
              className="bg-slate-800 rounded-lg p-3 text-xs border border-slate-600"
            >
              <div className="flex items-center justify-between mb-1">
                <span className="font-semibold text-blue-300">
                  {s.brand_name}
                </span>
                <span className="text-slate-500 font-mono">
                  score {s.score.toFixed(3)}
                </span>
              </div>

              {s.generic_name && (
                <p className="text-slate-400 mb-1">Generic: {s.generic_name}</p>
              )}
              {s.drug_class && (
                <p className="text-slate-400 mb-1">Class: {s.drug_class}</p>
              )}

              {s.diseases.length > 0 && (
                <div className="mt-1">
                  <span className="text-slate-500">Treats: </span>
                  <span className="text-green-400">
                    {s.diseases.slice(0, 4).join(", ")}
                  </span>
                </div>
              )}

              {s.side_effects.length > 0 && (
                <div className="mt-1">
                  <span className="text-slate-500">Side effects: </span>
                  <span className="text-amber-400">
                    {s.side_effects.slice(0, 5).join(", ")}
                  </span>
                </div>
              )}

              {s.interactions.length > 0 && (
                <div className="mt-1">
                  <span className="text-slate-500">Interacts with: </span>
                  <span className="text-red-400">
                    {s.interactions.join(", ")}
                  </span>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
