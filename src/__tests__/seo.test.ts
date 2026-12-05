import { describe, expect, test } from 'vitest';
import sitemap from '@/app/sitemap';
import robots from '@/app/robots';
import { NOINDEX, SITE_URL, withSeo } from '@/lib/seo';
import { getMdxContent } from '@/lib/mdx';
import { PROBLEMS } from '@/data/problems';
import { PAPERS } from '@/data/content/papers';

const urls = sitemap().map(entry => entry.url);

describe('sitemap', () => {
  test('lists the public catalog pages and every Dojo problem', () => {
    for (const path of ['/dojo', '/papers', '/architectures', '/learn', '/system-design']) {
      expect(urls).toContain(`${SITE_URL}${path}`);
    }
    for (const problem of PROBLEMS) expect(urls).toContain(`${SITE_URL}/dojo/${problem.slug}`);
  });

  test('omits the tools that sit behind a sign-in wall', () => {
    for (const path of ['/labs', '/extract-code', '/model-viz', '/architectures/compare']) {
      expect(urls).not.toContain(`${SITE_URL}${path}`);
    }
  });

  test('lists only papers with readable content, once each', () => {
    const readable = PAPERS.filter(paper => getMdxContent('papers', paper.slug));
    expect(urls.filter(url => url.startsWith(`${SITE_URL}/papers/`))).toHaveLength(readable.length);
    expect(new Set(urls).size).toBe(urls.length);
  });
});

describe('robots', () => {
  test('points at the sitemap and keeps tools and the API out', () => {
    const { rules, sitemap: sitemapUrl } = robots();
    expect(sitemapUrl).toBe(`${SITE_URL}/sitemap.xml`);
    expect(rules).toMatchObject({ allow: '/', disallow: expect.arrayContaining(['/api/', '/labs', '/extract-code']) });
  });
});

describe('withSeo', () => {
  test('derives canonical and social tags from the page title and description', () => {
    const meta = withSeo('/dojo/softmax', { title: 'Softmax | paper2code', description: 'Implement softmax.' });
    expect(meta.alternates?.canonical).toBe('/dojo/softmax');
    expect(meta.openGraph).toMatchObject({ title: 'Softmax | paper2code', url: '/dojo/softmax' });
    expect(meta.twitter).toMatchObject({ description: 'Implement softmax.' });
  });

  test('NOINDEX keeps a page out of the index but lets links be followed', () => {
    expect(NOINDEX.robots).toEqual({ index: false, follow: true });
  });
});
