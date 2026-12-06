import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./src/**/*.{js,ts,jsx,tsx,mdx}'],
  theme: {
    extend: {
      colors: {
        // Canonical theme tokens live in globals.css (:root). These names
        // resolve to the CSS variables so a future re-theme is a one-file edit.
        white:        '#F0EDE6', // warm off-white instead of pure #fff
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
        muted:        '#BDB7AE',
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
        sm: '4px', DEFAULT: '6px', md: '7px', lg: '8px', xl: '10px', '2xl': '12px', '3xl': '14px',
      },
      fontFamily: {
        sans: ['var(--font-sans)', 'IBM Plex Sans', 'system-ui', 'sans-serif'],
        display: ['var(--font-display)', 'Georgia', 'serif'],
        mono: ['var(--font-mono)', 'JetBrains Mono', 'Fira Code', 'monospace'],
      },
    },
  },
  plugins: [],
};

export default config;
