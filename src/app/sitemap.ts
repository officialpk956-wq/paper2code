import type { MetadataRoute } from 'next';
import { SITE_URL } from '@/lib/seo';
import { getMdxContent } from '@/lib/mdx';
import { PROBLEMS } from '@/data/problems';
import { PAPERS } from '@/data/content/papers';
import { ARCHITECTURES } from '@/data/content/architectures';
import { CURRICULUM } from '@/data/content/curriculum';
import { SD_SYSTEMS } from '@/data/content/systemDesign';

// Built from the same registries the pages resolve slugs from, so the sitemap
// cannot list a page that does not exist. Tools behind a sign-in wall (compare,
// labs, extract-code, model-viz, the paper workspace) are left out.
export default function sitemap(): MetadataRoute.Sitemap {
  const paths = [
    '/',
    '/about',
    '/dojo',
    '/papers',
    '/architectures',
    '/learn',
    '/system-design',
    ...PROBLEMS.map(p => `/dojo/${p.slug}`),
    // A paper without MDX falls through to the gated workspace, so list only the readable ones.
    ...PAPERS.filter(p => getMdxContent('papers', p.slug)).map(p => `/papers/${p.slug}`),
    ...ARCHITECTURES.map(a => `/architectures/${a.slug}`),
    ...CURRICULUM.flatMap(d => [`/learn/${d.slug}`, ...d.topics.map(t => `/learn/${d.slug}/${t.slug}`)]),
    ...SD_SYSTEMS.map(s => `/system-design/${s.slug}`),
  ];
  return paths.map(path => ({ url: `${SITE_URL}${path}` }));
}
