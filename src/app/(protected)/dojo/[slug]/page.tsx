import type { Metadata } from 'next';
import { withSeo, NOINDEX } from '@/lib/seo';
import { getMdxContent } from '@/lib/mdx';
import MdxRenderer from '@/components/MdxRenderer';
import DojoEditor from './DojoEditor';
import { getProblemBySlug } from '@/data/problems';

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params;
  const problem = getProblemBySlug(slug);
  if (!problem) return { title: 'Problem Not Found | paper2code Dojo', ...NOINDEX };
  return withSeo(`/dojo/${slug}`, {
    title: `${problem.title} (${problem.difficulty}) | Dojo | paper2code`,
    description: problem.description.slice(0, 155),
  });
}

export default async function Page({
  params,
}: {
  params: Promise<{ slug: string }>;
}) {
  const { slug } = await params;
  const mdxSource = getMdxContent('problems', slug);

  return (
    <>
      <DojoEditor>
        {mdxSource ? <MdxRenderer source={mdxSource} /> : null}
      </DojoEditor>
    </>
  );
}
