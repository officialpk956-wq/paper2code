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
import { extractArchitectureBlueprint } from '@/components/arch/architectureSource';
import DocumentedArchitecture from '@/components/arch/DocumentedArchitecture';
import TensorLab from '@/components/arch/TensorLab';
import SectionGrid from '@/components/arch/SectionGrid';
import { ARCHITECTURE_ROUTE_ALIASES } from '@/data/content/routeAliases';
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
    case 'Expert': return '#DC9674';
    default: return '#BDB7AE';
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
        <Link href="/architectures" className="text-[#DC9674] hover:underline flex items-center gap-2">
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
          className="px-2.5 py-1 bg-[#282622] border border-[#45413A] rounded-md text-[12px] text-white hover:border-[#DC9674]/50 hover:bg-[#DC9674]/10 transition-colors inline-block mr-2 mb-2"
        >
          {trimmed}
        </Link>
      );
    }
    return (
      <span key={trimmed} className="px-2.5 py-1 bg-[#282622] border border-[#45413A] rounded-md text-[12px] text-[#BDB7AE] inline-block mr-2 mb-2 cursor-default">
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

  const blueprint = extractArchitectureBlueprint(mdxContent);

  return (
    <>
      <div className="flex flex-col xl:flex-row xl:h-[calc(100dvh-56px)] bg-transparent text-white xl:overflow-hidden">
      {/* LEFT SIDEBAR (Nav) */}
      <ArchSidebar sections={headings} slug={arch.slug} />

      {/* MAIN CONTENT */}
      <div className="min-w-0 flex-1 xl:overflow-y-auto scroll-smooth">
        <div className="max-w-4xl mx-auto p-4 sm:p-8">
          {/* HEADER */}
          <div className="mb-8 relative">

            <div className="flex items-center gap-3 mb-4">
              <span className="text-xs font-bold uppercase tracking-wider text-[#DC9674]">
                {arch.category}
              </span>
              <span className="text-[#BDB7AE]">|</span>
              <span className="text-xs text-[#BDB7AE] font-medium">{arch.year}</span>
            </div>
            
            <h1 className="text-[28px] md:text-[36px] font-bold text-white mb-4 leading-tight">{arch.name}</h1>
            <div className="text-[14px] text-[#BDB7AE] mb-6">By {arch.authors}</div>
            
            <div className="flex items-center gap-3">
              <span className="px-3 py-1 rounded-md text-[12px] font-bold uppercase tracking-wider" 
                style={{ backgroundColor: `${getDifficultyColor(arch.difficulty)}15`, color: getDifficultyColor(arch.difficulty) }}>
                {arch.difficulty}
              </span>
            </div>
          </div>

          <nav aria-label="Architecture workflow" className="studio-section-nav">{(blueprint || slug === "transformer" || slug === "resnext")&&<a href="#architecture-blueprint">Explore blueprint</a>}<a href="#tensor-experiment">Experiment with tensors</a><a href="#architecture-reading">Read details</a>{practiceSlug&&<Link href={`/dojo/${practiceSlug}`}>Implement in Dojo</Link>}</nav>
          {/* ARCHITECTURE DIAGRAM */}
          {(blueprint || slug === 'transformer' || slug === 'resnext') && (
            <div id="architecture-blueprint" className="studio-anchor mb-12">
              <div className="text-xs font-bold text-[#BDB7AE] uppercase tracking-wider mb-4">Interactive Blueprint</div>
              {slug === 'transformer' || slug === 'resnext' ? <ArchDiagramView key={slug} slug={slug} /> : blueprint && <DocumentedArchitecture key={slug} blueprint={blueprint} />}
            </div>
          )}

          <div id="tensor-experiment" className="studio-anchor mb-12">
            <TensorLab key={slug} initialMode={/cnn|convolution/i.test(arch.category) ? 'convolution' : /transformer|attention/i.test(arch.category + ' ' + arch.name) ? 'attention' : 'linear'} />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-12">
            <div className="bg-[#211F1C] border border-[#45413A] rounded-xl p-6">
              <div className="text-xs font-bold text-[#BDB7AE] uppercase tracking-wider mb-3">Key Innovation</div>
              <div className="text-[14px] text-[#E4DDD4] leading-relaxed">{arch.keyInnovation}</div>
            </div>
            <div className="bg-[#211F1C] border border-[#45413A] rounded-xl p-6">
              <div className="text-xs font-bold text-[#BDB7AE] uppercase tracking-wider mb-3">Industry Usage</div>
              <div className="text-[14px] text-[#E4DDD4] leading-relaxed">{arch.industryUsage}</div>
            </div>
          </div>

          {/* LINEAGE */}
          {(parents.length > 0 || derived.length > 0) && (
            <div className="bg-[#282622] border border-[#45413A] rounded-xl p-6 mb-16">
              <h3 className="text-[14px] font-bold text-white mb-4">Architecture Lineage</h3>
              <div className="flex flex-col gap-4">
                {parents.length > 0 && (
                  <div>
                    <div className="text-xs font-medium text-[#BDB7AE] mb-2 uppercase">Parent Architectures</div>
                    <div className="flex flex-wrap">{parents.map(renderLineageToken)}</div>
                  </div>
                )}
                {derived.length > 0 && (
                  <div>
                    <div className="text-xs font-medium text-[#BDB7AE] mb-2 uppercase">What This Unlocks</div>
                    <div className="flex flex-wrap">{derived.map(renderLineageToken)}</div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* CONTENT AREA */}
          <div id="architecture-reading" className="studio-anchor mt-8">
            {mdxContent ? (
              <MdxRenderer source={mdxContent} />
            ) : (
              <div>
                <div className="text-center py-20 text-[#BDB7AE] border border-[#45413A] border-dashed rounded-xl bg-[#211F1C]">
                  <p className="text-[16px] font-semibold text-white mb-2">Deep content coming soon</p>
                  <p className="text-sm">We are active implementing deep chapter templates for {arch.name}.</p>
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
      <div className="w-full xl:w-[240px] border-t xl:border-t-0 xl:border-l border-[#45413A] bg-[#211F1C] flex-shrink-0 flex flex-col xl:h-full xl:overflow-y-auto p-4 gap-6">
        
        {/* 1. Learn */}
        {learnTopic && (
          <div className="bg-[#282622] border border-[#45413A] rounded-xl p-5">
            <div className="text-sm font-bold text-white mb-2">Learn Concepts</div>
            <p className="text-[12px] text-[#BDB7AE] mb-4">Study the theory and math behind {arch.name}.</p>
            <Link href={`/learn/${learnTopic.domainSlug}/${learnTopic.topicSlug}`} className="bg-[#DC9674] text-black text-[12px] font-bold px-4 py-2 rounded-lg hover:bg-[#E8A98C] transition-all flex items-center justify-center gap-1.5">
              Go to Lesson <Icon name="arrow-right" size={14} />
            </Link>
          </div>
        )}

        {/* 2. Practice */}
        {practiceSlug && (
          <div className="bg-[#282622] border border-[#45413A] rounded-xl p-5">
            <div className="text-sm font-bold text-white mb-2">Build from Scratch</div>
            <p className="text-[12px] text-[#BDB7AE] mb-4">Implement this architecture&apos;s core components.</p>
            <Link href={`/dojo/${practiceSlug}`} className="bg-[#CB986C] text-black text-[12px] font-bold px-4 py-2 rounded-lg transition-all flex items-center justify-center gap-1.5">
              Practice in Dojo <Icon name="arrow-right" size={14} />
            </Link>
          </div>
        )}

        {/* 3. Related Papers */}
        {relatedPapers.length > 0 && (
          <div>
            <div className="text-xs font-bold text-[#BDB7AE] uppercase tracking-wider mb-4 border-b border-[#45413A] pb-2">
              Related Papers
            </div>
            <div className="space-y-3">
              {relatedPapers.slice(0, 3).map(p => {
                const workspaceId = LIBRARY_TO_WORKSPACE_ID[p.slug];
                const href = workspaceId ? `/papers/${workspaceId}` : `/papers?tab=library`;
                return (
                  <Link key={p.slug} href={href} className="block group">
                    <div className="text-sm font-medium text-[#E4DDD4] group-hover:text-white transition-colors line-clamp-2">{p.title}</div>
                    <div className="text-xs text-[#BDB7AE] mt-0.5">{p.year}</div>
                  </Link>
                );
              })}
            </div>
          </div>
        )}

        {/* 4. Same Category */}
        {categorySiblings.length > 0 && (
          <div>
            <div className="text-xs font-bold text-[#BDB7AE] uppercase tracking-wider mb-4 border-b border-[#45413A] pb-2">
              Related: {arch.category}
            </div>
            <div className="space-y-3">
              {categorySiblings.map(sib => (
                <Link key={sib.slug} href={`/architectures/${sib.slug}`} className="block group">
                  <div className="text-sm font-medium text-[#E4DDD4] group-hover:text-white transition-colors">{sib.name}</div>
                  <div className="text-xs text-[#BDB7AE] mt-0.5">{sib.year}</div>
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
