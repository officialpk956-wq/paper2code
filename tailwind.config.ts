import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./src/**/*.{js,ts,jsx,tsx,mdx}'],
  theme: {
    extend: {
      colors: {
        // Canonical theme tokens live in globals.css (:root). These names
        // resolve to the CSS variables so a future re-theme is a one-file edit.
        white:        '#F2EEEA', // warm off-white instead of pure #fff
        brand:        'var(--brand)',
        'brand-hover': 'var(--brand-hover)',
        'brand-2':    'var(--brand-2)',
        bg:           'var(--bg)',
        'bg-elevated': 'var(--bg-elevated)',
        surface:      'var(--surface)',
        'surface-2':  'var(--surface-2)',
        'surface-3':  'var(--surface-3)',
        border:       'var(--border-2)',
        'border-strong': 'var(--border-3)',
        muted:        '#B3AEA8',
        subtle:       'var(--subtle)',
        text:         'var(--text)',
        papers:       'var(--papers)',
        dojo:         'var(--dojo)',
        learn:        'var(--learn)',
        labs:         'var(--labs)',
        arch:         'var(--arch)',
        easy:         'var(--easy)',
        medium:       'var(--medium)',
        hard:         'var(--hard)',
      },
      // Sharper corners than Tailwind's defaults; rounded-full stays for dots and avatars.
      borderRadius: {
        sm: '2px', DEFAULT: '3px', md: '3px', lg: '4px', xl: '4px', '2xl': '6px', '3xl': '6px',
      },
      fontFamily: {
        sans: ['var(--font-sans)', 'IBM Plex Sans', 'system-ui', 'sans-serif'],
        display: ['var(--font-display)', 'Georgia', 'serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
    },
  },
  plugins: [],
};

export default config;
