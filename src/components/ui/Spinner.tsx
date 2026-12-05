import type { CSSProperties } from 'react';

/** Border spinner. Inherits the text color; no icon library involved. */
export function Spinner({ size = 14, className = '', style }: { size?: number; className?: string; style?: CSSProperties }) {
  return (
    <span
      role="presentation"
      className={`inline-block shrink-0 animate-spin rounded-full border-2 border-current border-r-transparent ${className}`}
      style={{ width: size, height: size, ...style }}
    />
  );
}
