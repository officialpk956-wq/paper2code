import type { Metadata } from 'next';
import { withSeo, NOINDEX } from '@/lib/seo';
import Link from 'next/link';
import { redirect } from 'next/navigation';
import { ARCHITECTURES } from '@/data/content/architectures';
import { findTopic, dojoSlugFor, papersForArch, LIBRARY_TO_WORKSPACE_ID } from '@/lib/crosslinks';
import { getMdxContent } from '@/lib/mdx';
import MdxRenderer from '@/components/MdxRenderer';
import ArchSidebar from '@/components/arch/ArchSidebar';
import ArchDiagramView from '@/components/arch/ArchDiagramView';
import { toDiagramSlug } from '@/components/arch/archFlows';
import SectionGrid from '@/components/arch/SectionGrid';
import ArchHeroBackground from '@/components/arch/ArchHeroBackground';
import { ARCHITECTURE_ROUTE_ALIASES } from '@/data/content/routeAliases';
import { PageSummary } from '@/components/PageSummary';
import { Icon } from '@/components/ui/Icon';

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params;
  const canonicalSlug = ARCHITECTURE_ROUTE_ALIASES[slug] ?? slug;
  const arch = ARCHITECTURES.find(a => a.slug === canonicalSlug);
  if (!arch) return { title: 'Architecture Not Found | paper2code', ...NOINDEX };
  return withSeo(`/architectures/${canonicalSlug}`, {
    title: `${arch.name} (${arch.year}): Architecture Deep Dive | paper2code`,
    description: (arch.keyInnovation || `A deep dive into ${arch.name}, its lineage, and how it's used in production.`).slice(0, 155),
  });
}

const ARCH_SECTIONS = [
  "Motivation",
  "Historical Context",
  "Problem Statement",
  "Intuition",
  "Mathematical Foundations",
  "Architecture Diagram",
  "Tensor Flow Walkthrough",
  "Layer-by-Layer Analysis",
  "Complexity Analysis",
  "Training Procedure",
  "PyTorch Implementation",
  "Inference Pipeline",
  "Production Deployment",
  "Strengths",
  "Weaknesses",
  "Research Evolution",
  "Interview Questions",
  "Practice Problems",
  "Related Papers",
  "Further Reading"
];


const getDifficultyColor = (diff: string) => {
  switch(diff) {
    case 'Beginner': return '#7DB37D';
    case 'Intermediate': return '#D2A64A';
    case 'Advanced': return '#CF6F66';
    case 'Expert': return '#D4825E';
    default: return '#787269';
  }
};

const ARCH_MAP = new Map(ARCHITECTURES.map(a => [a.name.toLowerCase().trim(), a]));

function extractHeadings(mdxSource: string): string[] {
  const lines = mdxSource.split('\n');
  const headings: string[] = [];
  let inCodeBlock = false;

  for (const line of lines) {
    if (line.trim().startsWith('```')) {
      inCodeBlock = !inCodeBlock;
    }
    if (!inCodeBlock && line.startsWith('## ')) {
      headings.push(line.slice(3).trim());
    }
  }

  return headings;
}

export default async function ArchitectureSlugPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;

  const canonicalSlug = ARCHITECTURE_ROUTE_ALIASES[slug];
  if (canonicalSlug) redirect(`/architectures/${canonicalSlug}`);

  const arch = ARCHITECTURES.find(a => a.slug === slug);

  if (!arch) {
    return (
      <div className="min-h-screen bg-transparent text-white flex flex-col items-center justify-center">
        <h1 className="text-2xl font-bold mb-4">Architecture not found</h1>
        <Link href="/architectures" className="text-[#D4825E] hover:underline flex items-center gap-2">
          <Icon name="arrow-left" size={16} /> Back to Library
        </Link>
      </div>
    );
  }

  const renderLineageToken = (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || trimmed === 'n/a') return null;
    const match = ARCH_MAP.get(trimmed.toLowerCase());
    if (match) {
      return (
        <Link 
          key={trimmed}
          href={`/architectures/${match.slug}`}
          className="px-2.5 py-1 bg-[#262421] border border-[#383530] rounded-md text-[12px] text-white hover:border-[#D4825E]/50 hover:bg-[#D4825E]/10 transition-colors inline-block mr-2 mb-2"
        >
          {trimmed}
        </Link>
      );
    }
    return (
      <span key={trimmed} className="px-2.5 py-1 bg-[#262421] border border-[#383530] rounded-md text-[12px] text-[#B3AEA8] inline-block mr-2 mb-2 cursor-default">
        {trimmed}
      </span>
    );
  };

  const parents = arch.parent ? arch.parent.split(',').map(s => s.trim()).filter(Boolean) : [];
  const derived = arch.derivedInto ? arch.derivedInto.split(',').map(s => s.trim()).filter(Boolean) : [];

  const relatedPapers = papersForArch(arch.name);
  const categorySiblings = ARCHITECTURES.filter(a => a.category === arch.category && a.slug !== arch.slug).slice(0, 4);
  const practiceSlug = dojoSlugFor(arch.name + ' ' + (arch.keyInnovation || ''));
  const learnTopic = findTopic(arch.name);

  const mdxContent = getMdxContent('architectures', slug);
  const headings = mdxContent ? extractHeadings(mdxContent) : ARCH_SECTIONS;

  const diagramSlug = toDiagramSlug(arch.slug) ?? toDiagramSlug(arch.name);

  return (
    <>
      <PageSummary
        eyebrow={`${arch.category} · ${arch.year}`}
        title={arch.name}
        description={arch.keyInnovation || `By ${arch.authors}.`}
      />
      <div className="flex h-[calc(100vh-56px)] bg-transparent text-white overflow-hidden">
      {/* LEFT SIDEBAR (Nav) */}
      <ArchSidebar sections={headings} slug={arch.slug} />

      {/* MAIN CONTENT */}
      <div className="flex-1 overflow-y-auto scroll-smooth">
        <div className="max-w-4xl mx-auto p-12">
          {/* HEADER */}
          <div className="mb-12 relative">
            <ArchHeroBackground color="#D4825E" />
            <div className="flex items-center gap-3 mb-4">
              <span className="text-[11px] font-bold uppercase tracking-wider text-[#D4825E]">
                {arch.category}
              </span>
              <span className="text-[#787269]">|</span>
              <span className="text-[11px] text-[#B3AEA8] font-medium">{arch.year}</span>
            </div>
            
            <h1 className="text-[40px] font-bold text-white mb-4 leading-tight">{arch.name}</h1>
            <div className="text-[14px] text-[#B3AEA8] mb-6">By {arch.authors}</div>
            
            <div className="flex items-center gap-3">
              <span className="px-3 py-1 rounded-md text-[12px] font-bold uppercase tracking-wider" 
                style={{ backgroundColor: `${getDifficultyColor(arch.difficulty)}15`, color: getDifficultyColor(arch.difficulty) }}>
                {arch.difficulty}
              </span>
            </div>
          </div>

          {/* ARCHITECTURE DIAGRAM */}
          {diagramSlug && (
            <div className="mb-12">
              <div className="text-[11px] font-bold text-[#B3AEA8] uppercase tracking-wider mb-4">Interactive Blueprint</div>
              <ArchDiagramView slug={diagramSlug} />
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-12">
            <div className="bg-[#211F1C] border border-[#383530] rounded-xl p-6">
              <div className="text-[11px] font-bold text-[#B3AEA8] uppercase tracking-wider mb-3">Key Innovation</div>
              <div className="text-[14px] text-[#E4DDD4] leading-relaxed">{arch.keyInnovation}</div>
            </div>
            <div className="bg-[#211F1C] border border-[#383530] rounded-xl p-6">
              <div className="text-[11px] font-bold text-[#B3AEA8] uppercase tracking-wider mb-3">Industry Usage</div>
              <div className="text-[14px] text-[#E4DDD4] leading-relaxed">{arch.industryUsage}</div>
            </div>
          </div>

          {/* LINEAGE */}
          {(parents.length > 0 || derived.length > 0) && (
            <div className="bg-[#262421] border border-[#383530] rounded-xl p-6 mb-16">
              <h3 className="text-[14px] font-bold text-white mb-4">Architecture Lineage</h3>
              <div className="flex flex-col gap-4">
                {parents.length > 0 && (
                  <div>
                    <div className="text-[11px] font-medium text-[#787269] mb-2 uppercase">Parent Architectures</div>
                    <div className="flex flex-wrap">{parents.map(renderLineageToken)}</div>
                  </div>
                )}
                {derived.length > 0 && (
                  <div>
                    <div className="text-[11px] font-medium text-[#787269] mb-2 uppercase">What This Unlocks</div>
                    <div className="flex flex-wrap">{derived.map(renderLineageToken)}</div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* CONTENT AREA */}
          <div className="mt-8">
            {mdxContent ? (
              <MdxRenderer source={mdxContent} />
            ) : (
              <div>
                <div className="text-center py-20 text-[#B3AEA8] border border-[#383530] border-dashed rounded-xl bg-[#211F1C]">
                  <p className="text-[16px] font-semibold text-white mb-2">Deep content coming soon</p>
                  <p className="text-[13px]">We are active implementing deep chapter templates for {arch.name}.</p>
                </div>
                <div className="space-y-4 mt-8">
                  <SectionGrid sections={ARCH_SECTIONS} />
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* RIGHT SIDEBAR */}
      <div className="w-[280px] border-l border-[#383530] bg-[#211F1C] flex-shrink-0 flex flex-col h-full overflow-y-auto p-6 gap-8">
        
        {/* 1. Learn */}
        {learnTopic && (
          <div className="bg-[#262421] border border-[#383530] rounded-xl p-5">
            <div className="text-[13px] font-bold text-white mb-2">Learn Concepts</div>
            <p className="text-[12px] text-[#B3AEA8] mb-4">Study the theory and math behind {arch.name}.</p>
            <Link href={`/learn/${learnTopic.domainSlug}/${learnTopic.topicSlug}`} className="bg-[#D4825E] text-black text-[12px] font-bold px-4 py-2 rounded-lg hover:bg-[#E8A98C] transition-all flex items-center justify-center gap-1.5">
              Go to Lesson <Icon name="arrow-right" size={14} />
            </Link>
          </div>
        )}

        {/* 2. Practice */}
        {practiceSlug && (
          <div className="bg-[#262421] border border-[#383530] rounded-xl p-5">
            <div className="text-[13px] font-bold text-white mb-2">Build from Scratch</div>
            <p className="text-[12px] text-[#B3AEA8] mb-4">Implement this architecture&apos;s core components.</p>
            <Link href={`/dojo/${practiceSlug}`} className="bg-[#CB986C] text-black text-[12px] font-bold px-4 py-2 rounded-lg transition-all flex items-center justify-center gap-1.5">
              Practice in Dojo <Icon name="arrow-right" size={14} />
            </Link>
          </div>
        )}

        {/* 3. Related Papers */}
        {relatedPapers.length > 0 && (
          <div>
            <div className="text-[11px] font-bold text-[#B3AEA8] uppercase tracking-wider mb-4 border-b border-[#383530] pb-2">
              Related Papers
            </div>
            <div className="space-y-3">
              {relatedPapers.slice(0, 3).map(p => {
                const workspaceId = LIBRARY_TO_WORKSPACE_ID[p.slug];
                const href = workspaceId ? `/papers/${workspaceId}` : `/papers?tab=library`;
                return (
                  <Link key={p.slug} href={href} className="block group">
                    <div className="text-[13px] font-medium text-[#E4DDD4] group-hover:text-white transition-colors line-clamp-2">{p.title}</div>
                    <div className="text-[11px] text-[#787269] mt-0.5">{p.year}</div>
                  </Link>
                );
              })}
            </div>
          </div>
        )}

        {/* 4. Same Category */}
        {categorySiblings.length > 0 && (
          <div>
            <div className="text-[11px] font-bold text-[#B3AEA8] uppercase tracking-wider mb-4 border-b border-[#383530] pb-2">
              Related: {arch.category}
            </div>
            <div className="space-y-3">
              {categorySiblings.map(sib => (
                <Link key={sib.slug} href={`/architectures/${sib.slug}`} className="block group">
                  <div className="text-[13px] font-medium text-[#E4DDD4] group-hover:text-white transition-colors">{sib.name}</div>
                  <div className="text-[11px] text-[#787269] mt-0.5">{sib.year}</div>
                </Link>
              ))}
            </div>
          </div>
        )}
      </div>
      </div>
    </>
  );
}
