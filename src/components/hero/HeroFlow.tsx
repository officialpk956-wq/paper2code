"use client";
import { useState } from "react";
const stages = [
  {
    title: "Input tokens",
    shape: "[batch, sequence]",
    description: "Convert the input sequence into token IDs.",
  },
  {
    title: "Embeddings",
    shape: "[batch, sequence, d_model]",
    description: "Represent tokens as learned vectors.",
  },
  {
    title: "Self-attention",
    shape: "Q · K · V",
    description: "Identify which tokens are relevant to each other.",
  },
  {
    title: "Feed-forward",
    shape: "[batch, sequence, d_ff]",
    description: "Transform each contextual representation.",
  },
  {
    title: "Output",
    shape: "[batch, sequence, d_model]",
    description: "Pass contextual features to the next layer.",
  },
];
export default function HeroFlow() {
  const [active, setActive] = useState(0);
  return (
    <section
      aria-label="Interactive transformer walkthrough"
      className="rounded-xl border border-border bg-surface p-5 sm:p-6"
    >
      <div className="flex items-center justify-between gap-3">
        <h2 className="font-semibold text-white">Inside a Transformer</h2>
        <span className="text-xs text-subtle">
          {active + 1} / {stages.length}
        </span>
      </div>
      <div className="my-5 flex flex-col items-center gap-2">
        {stages.map((stage, i) => (
          <div
            key={stage.title}
            className="flex w-full max-w-[280px] flex-col items-center gap-2"
          >
            {i > 0 && (
              <span aria-hidden className="h-3 w-px bg-border-strong" />
            )}
            <button
              type="button"
              aria-pressed={active === i}
              onClick={() => setActive(i)}
              className={`w-full rounded-lg border px-4 py-2 text-left text-sm ${active === i ? "border-brand bg-brand/10 text-brand" : "border-border bg-bg text-white"}`}
            >
              <span className="block font-medium">{stage.title}</span>
              <span className="block font-mono text-xs text-subtle">
                {stage.shape}
              </span>
            </button>
          </div>
        ))}
      </div>
      <p aria-live="polite" className="min-h-12 text-sm text-subtle">
        {stages[active].description}
      </p>
      <button
        type="button"
        className="p2c-button p2c-button-secondary w-full"
        onClick={() => setActive((active + 1) % stages.length)}
      >
        {active === stages.length - 1 ? "Restart walkthrough" : "Next layer →"}
      </button>
    </section>
  );
}
