"use client";

import { useState } from "react";

import { cn } from "@/lib/utils";
import { jumpToPosition, stepObject } from "@/lib/result-view/model";

/** "‹ Object N of M ›" with a number input, used when there are too many objects for chips. */
export function ObjectNavigator({
  ids,
  selected,
  onSelect,
  className,
  testId = "object-nav",
}: {
  ids: number[];
  selected: number | null;
  onSelect: (id: number | null) => void;
  /** Replaces the default overlay positioning (bottom centre of the viewer). */
  className?: string;
  testId?: string;
}) {
  const pos = selected === null ? -1 : ids.indexOf(selected);
  const [draft, setDraft] = useState<string | null>(null); // null = show the current position
  const current = pos >= 0 ? String(pos + 1) : "";
  const text = draft ?? current;

  const step = (dir: 1 | -1) => onSelect(stepObject(ids, selected, dir));
  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") {
      e.preventDefault();
      const id = jumpToPosition(ids, text);
      setDraft(null);
      if (id !== null) onSelect(id);
    } else if (e.key === "ArrowRight" || e.key === "ArrowUp") {
      e.preventDefault();
      e.stopPropagation();
      setDraft(null);
      step(1);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
      e.preventDefault();
      e.stopPropagation();
      setDraft(null);
      step(-1);
    }
  };

  return (
    <div
      role="group"
      aria-label="Object navigator"
      data-testid={testId}
      className={cn("glass flex items-center gap-1 rounded-full p-1 text-sm", className ?? "absolute bottom-3 left-1/2 w-max max-w-[calc(100%-24px)] -translate-x-1/2")}
    >
      <button type="button" data-testid={`${testId}-prev`} aria-label="Previous object" className="h-8 w-8 rounded-full hover:bg-muted" onClick={() => step(-1)}>
        ‹
      </button>
      <span data-testid={`${testId}-label`} aria-live="polite" className="px-1 tabular-nums">
        {pos >= 0 ? `Object ${pos + 1} of ${ids.length}` : `Pick one of ${ids.length}`}
      </span>
      <input
        data-testid={`${testId}-input`}
        aria-label={`Go to object number (1 to ${ids.length})`}
        inputMode="numeric"
        value={text}
        placeholder="#"
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={onKeyDown}
        onBlur={() => setDraft(null)}
        className="h-8 w-14 rounded-full border border-border bg-background px-2 text-center tabular-nums"
      />
      <button type="button" data-testid={`${testId}-next`} aria-label="Next object" className="h-8 w-8 rounded-full hover:bg-muted" onClick={() => step(1)}>
        ›
      </button>
    </div>
  );
}
