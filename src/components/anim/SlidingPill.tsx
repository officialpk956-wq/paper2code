/**
 * Active-tab indicator for an equal-width segmented control. Render it first inside a
 * `relative grid grid-cols-N` container whose buttons are `relative z-10`; it slides to
 * `index` with a transform. Deliberately not a framer `layoutId`: shared-layout projection
 * inside an AnimatePresence modal keeps the modal from ever unmounting.
 */
export function SlidingPill({ index, count, className = '' }: { index: number; count: number; className?: string }) {
  return (
    <span
      aria-hidden
      data-sliding-pill
      className={`absolute inset-y-0 left-0 transition-transform duration-300 ease-[cubic-bezier(0.16,1,0.3,1)] motion-reduce:transition-none ${className}`}
      style={{ width: `${100 / count}%`, transform: `translateX(${index * 100}%)` }}
    />
  );
}
