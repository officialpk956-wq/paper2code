import type { CSSProperties } from 'react';

// Small hand-drawn set for the handful of functional glyphs the UI needs (navigation, close,
// status). Square caps and miter joins on a 24px grid; no decorative icons.
const PATHS = {
  home: 'M3 11l9-8 9 8v10h-6v-7H9v7H3z',
  layers: 'M3 8l9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5',
  book: 'M3 5h6l3 2 3-2h6v14h-6l-3 2-3-2H3zM12 7v14',
  code: 'M8 6l-6 6 6 6M16 6l6 6-6 6M14 4l-4 16',
  network: 'M9 3h6v6H9zM3 15h6v6H3zM15 15h6v6h-6zM12 9v3M6 15v-3h12v3',
  lab: 'M9 3h6M10 3v7l-6 10h16l-6-10V3M7 15h10',
  folder: 'M3 5h7l2 3h9v12H3z',
  'arrow-left': 'M20 12H4M10 6l-6 6 6 6',
  'arrow-right': 'M4 12h16M14 6l6 6-6 6',
  'arrow-up': 'M12 20V4M6 10l6-6 6 6',
  'arrow-down': 'M12 4v16M6 14l6 6 6-6',
  'chevron-left': 'M15 5l-7 7 7 7',
  'chevron-right': 'M9 5l7 7-7 7',
  'chevron-down': 'M5 9l7 7 7-7',
  x: 'M5 5l14 14M19 5L5 19',
  menu: 'M4 7h16M4 12h16M4 17h16',
  check: 'M4 12.5l5 5L20 6.5',
  play: 'M7 5l12 7-12 7z',
  rotate: 'M20 12a8 8 0 1 1-2.6-5.9M20 4v5h-5',
  copy: 'M9 9h11v11H9zM5 15V5h10',
  upload: 'M12 16V4M6 10l6-6 6 6M4 20h16',
  search: 'M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zM15.5 15.5L20 20',
  doc: 'M6 3h8l4 4v14H6zM14 3v4h4M10 12l-2 2 2 2M14 12l2 2-2 2',
} as const;

export type IconName = keyof typeof PATHS;

export function Icon({ name, size = 16, className, style }: { name: IconName; size?: number; className?: string; style?: CSSProperties }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill={name === 'play' ? 'currentColor' : 'none'}
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="butt"
      strokeLinejoin="miter"
      aria-hidden="true"
      className={className}
      style={style}
    >
      <path d={PATHS[name]} />
    </svg>
  );
}
