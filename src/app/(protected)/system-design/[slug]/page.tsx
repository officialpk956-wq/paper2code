import type { Metadata } from 'next';
import { withSeo, NOINDEX } from '@/lib/seo';
import Link from 'next/link';
import { redirect } from 'next/navigation';
import { SD_SYSTEMS } from '@/data/content/systemDesign';
import { getMdxContent } from '@/lib/mdx';
import MdxRenderer from '@/components/MdxRenderer';
import ArchDiagramView from '@/components/arch/ArchDiagramView';
import { systemToFlowSlug } from '@/components/arch/archFlows';
import { Reveal } from '@/components/anim';
import { SYSTEM_DESIGN_ROUTE_ALIASES } from '@/data/content/routeAliases';
import { Icon } from '@/components/ui/Icon';

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params;
  const canonicalSlug = SYSTEM_DESIGN_ROUTE_ALIASES[slug] ?? slug;
  const sys = SD_SYSTEMS.find(s => s.slug === canonicalSlug);
  if (!sys) return { title: 'System Not Found | paper2code', ...NOINDEX };
  const projectCount = sys.modules.reduce((acc, mod) => acc + mod.handsOnProjects.length, 0);
  return withSeo(`/system-design/${canonicalSlug}`, {
    title: `${sys.name}: System Design | paper2code`,
    description: `Design ${sys.name} from first principles: ${sys.modules.length} levels from Beginner to Research, with ${projectCount} hands-on projects.`,
  });
}

export default async function SystemDesignSlugPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const canonicalSlug = SYSTEM_DESIGN_ROUTE_ALIASES[slug];
  if (canonicalSlug) redirect(`/system-design/${canonicalSlug}`);

  const sys = SD_SYSTEMS.find(s => s.slug === slug);

  if (!sys) {
    return (
      <div className="min-h-screen bg-transparent text-white flex flex-col items-center justify-center">
        <h1 className="text-2xl font-bold mb-4">System not found</h1>
        <Link href="/system-design" className="text-[#DC9674] hover:underline flex items-center gap-2">
          <Icon name="arrow-left" size={16} /> Back to System Design
        </Link>
      </div>
    );
  }

  const mdxContent = getMdxContent('system-design', slug);

  return (
    <>
    <div className="min-h-screen bg-transparent text-white flex flex-col">
      {/* HEADER */}
      <div className="border-b border-[#45413A] bg-[#211F1C]">
        <div className="max-w-4xl mx-auto px-4 sm:px-8 py-8">
          <Link href="/system-design" className="text-[#BDB7AE] hover:text-white text-sm flex items-center gap-1.5 mb-6 transition-colors inline-flex">
            <Icon name="arrow-left" size={16} /> Back to Systems
          </Link>
          <div className="text-[12px] font-bold text-[#DC9674] uppercase tracking-wider mb-3">
            System {sys.number}
          </div>
          <h1 className="text-[28px] md:text-[36px] font-bold text-white mb-4 leading-tight">{sys.name}</h1>
        </div>
      </div>

      {/* CONTENT */}
      <div className="flex-1 max-w-4xl mx-auto w-full px-4 sm:px-8 py-6 sm:py-8">
        <Reveal className="mb-10">
          <div className="text-xs font-bold text-[#BDB7AE] uppercase tracking-wider mb-4">
            System Architecture
          </div>
          <ArchDiagramView slug={systemToFlowSlug(sys.slug + ' ' + sys.name)} familyFallback />
        </Reveal>
        {mdxContent ? (
          <MdxRenderer source={mdxContent} />
        ) : (
          <div className="text-center py-20 text-[#BDB7AE] border border-[#45413A] border-dashed rounded-xl bg-[#211F1C]">
            <p className="text-[16px] font-semibold text-white mb-2">Deep system content coming soon</p>
            <p className="text-sm">We are actively implementing the deep template for {sys.name}.</p>
          </div>
        )}
      </div>

      {/* FOOTER CTAs */}
      <div className="border-t border-[#45413A] bg-[#211F1C] py-12 mt-auto">
        <div className="max-w-4xl mx-auto px-4 sm:px-8 grid grid-cols-1 md:grid-cols-2 gap-6">
          <Link href="/architectures" className="bg-[#282622] border border-[#45413A] p-6 rounded-xl hover:border-[#DC9674]/50 transition-colors group flex items-center justify-between">
            <div>
              <div className="text-[16px] font-bold text-white group-hover:text-[#DC9674] transition-colors mb-1">Browse Architectures</div>
              <div className="text-sm text-[#BDB7AE]">Explore ML models behind the systems.</div>
            </div>
            <Icon name="arrow-right" size={20} className="text-[#BDB7AE] group-hover:text-[#DC9674] transition-colors" />
          </Link>

          <Link href="/dojo" className="bg-[#282622] border border-[#45413A] p-6 rounded-xl hover:border-[#DC9674]/50 transition-colors group flex items-center justify-between">
            <div>
              <div className="text-[16px] font-bold text-white group-hover:text-[#DC9674] transition-colors mb-1">Practice in Dojo</div>
              <div className="text-sm text-[#BDB7AE]">Implement core components from scratch.</div>
            </div>
            <Icon name="arrow-right" size={20} className="text-[#BDB7AE] group-hover:text-[#DC9674] transition-colors" />
          </Link>
        </div>
      </div>
    </div>
    </>
  );
}
