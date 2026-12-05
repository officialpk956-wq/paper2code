import type { Metadata } from 'next';

// Origin for canonical/Open Graph URLs, sitemap.xml and robots.txt. Set
// NEXT_PUBLIC_SITE_URL in production; the localhost default only suits dev.
export const SITE_URL = (process.env.NEXT_PUBLIC_SITE_URL || 'http://localhost:3000').replace(/\/+$/, '');

/** Page metadata plus canonical, Open Graph and Twitter tags derived from its own title/description. */
export function withSeo(path: string, meta: { title: string; description: string }): Metadata {
  const { title, description } = meta;
  return {
    title,
    description,
    alternates: { canonical: path },
    openGraph: { title, description, url: path, type: 'website', siteName: 'paper2code' },
    twitter: { card: 'summary', title, description },
  };
}

/** For unknown slugs: the page answers 200 with a "not found" body, so keep it out of the index. */
export const NOINDEX: Metadata = { robots: { index: false, follow: true } };
