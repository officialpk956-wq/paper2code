import type { Metadata } from 'next';
import { withSeo, NOINDEX } from '@/lib/seo';
import Link from 'next/link';
import { CURRICULUM } from '@/data/content/curriculum';
import { PREREQ_EDGES } from '@/data/content/prerequisites';
import { dojoSlugFor, findArch, resolveLearningReference } from '@/lib/crosslinks';
import { FadeIn } from '@/components/FadeIn';
import { getMdxContent } from '@/lib/mdx';
import MdxRenderer from '@/components/MdxRenderer';
import { PageSummary } from '@/components/PageSummary';
import { Icon } from '@/components/ui/Icon';

export async function generateMetadata({
  params,
}: {
  params: Promise<{ domain: string; topic: string }>;
}): Promise<Metadata> {
  const { domain: domainSlug, topic: topicSlug } = await params;
  const domain = CURRICULUM.find(d => d.slug === domainSlug);
  const topic = domain?.topics.find(t => t.slug === topicSlug);
  if (!domain || !topic) return { title: 'Topic Not Found | paper2code', ...NOINDEX };
  return withSeo(`/learn/${domainSlug}/${topicSlug}`, {
    title: `${topic.title} | ${domain.name} | paper2code`,
    description: (topic.why || `Learn ${topic.title} in the ${domain.name} curriculum.`).slice(0, 155),
  });
}

const getDifficultyColor = (diff: string) => {
  switch(diff) {
    case 'Beginner': return '#7DB37D';
    case 'Intermediate': return '#D2A64A';
    case 'Advanced': return '#CF6F66';
    case 'Expert': return '#D4825E';
    default: return '#787269';
  }
};

const ALL_TOPICS = CURRICULUM.flatMap(d => d.topics.map(t => ({ ...t, domainSlug: d.slug })));
const TOPIC_MAP = new Map(ALL_TOPICS.map(t => [t.title.trim().toLowerCase(), t]));

export default async function TopicPage({
  params,
}: {
  params: Promise<{ domain: string; topic: string }>;
}) {
  const { domain: domainSlug, topic: topicSlug } = await params;

  const domain = CURRICULUM.find(d => d.slug === domainSlug);
  const topic = domain?.topics.find(t => t.slug === topicSlug);
  const mdxContent = getMdxContent(`curriculum/${domainSlug}`, topicSlug);

  if (!domain || !topic) {
    return (
      <div className="min-h-screen bg-transparent text-white flex flex-col items-center justify-center">
        <h1 className="text-2xl font-bold mb-4">Topic not found</h1>
        <Link href={`/learn/${domainSlug || ''}`} className="text-[#D4825E] hover:underline flex items-center gap-2">
          <Icon name="arrow-left" size={16} /> Back
        </Link>
      </div>
    );
  }

  const renderChip = (text: string, isPrereq: boolean) => {
    const trimmed = text.trim();
    const matched = TOPIC_MAP.get(trimmed.toLowerCase());
    const reference = resolveLearningReference(trimmed);
    
    if (matched) {
      return (
        <Link 
          key={text} 
          href={`/learn/${matched.domainSlug}/${matched.slug}`} 
          className="bg-[#262421] border border-[#383530] rounded-md px-3 py-1.5 text-[12px] text-white hover:border-[#D4825E]/50 hover:bg-[#D4825E]/10 transition-colors flex items-center gap-1.5 cursor-pointer mr-2 mb-2 inline-flex"
        >
          {isPrereq ? null : <Icon name="arrow-right" size={12} className="text-[#787269]" />}
          {trimmed}
        </Link>
      );
    }
    if (reference) {
      return (
        <Link
          key={text}
          href={reference.href}
          className="bg-[#262421] border border-[#383530] rounded-md px-3 py-1.5 text-[12px] text-white hover:border-[#D4825E]/50 hover:bg-[#D4825E]/10 transition-colors flex items-center gap-1.5 cursor-pointer mr-2 mb-2 inline-flex"
        >
          {isPrereq ? null : <Icon name="arrow-right" size={12} className="text-[#787269]" />}
          {trimmed}
        </Link>
      );
    }
    return (
      <div key={text} className="bg-[#262421] border border-[#383530] rounded-md px-3 py-1.5 text-[12px] text-[#B3AEA8] flex items-center gap-1.5 cursor-default mr-2 mb-2 inline-flex">
        {isPrereq ? null : <Icon name="arrow-right" size={12} className="text-[#787269]" />}
        {trimmed}
      </div>
    );
  };

  // Find prerequisites chain
  const prereqEdgesTo = PREREQ_EDGES.filter(e => e.to.toLowerCase() === topic.title.trim().toLowerCase());
  const prereqEdgesFrom = PREREQ_EDGES.filter(e => e.from.toLowerCase() === topic.title.trim().toLowerCase());

  return (
    <>
    <PageSummary
      eyebrow={`${domain.name} · ${topic.level}`}
      title={topic.title}
      description={topic.why || `Learn ${topic.title} in the ${domain.name} curriculum.`}
    />
    <div className="min-h-screen bg-transparent text-white">
      {/* Top Nav */}
      <div className="border-b border-[#383530] px-8 py-4 bg-[#211F1C] flex items-center gap-2 sticky top-0 z-10 text-[13px] font-medium">
        <Link href="/learn" className="text-[#B3AEA8] hover:text-white transition-colors">
          Learn
        </Link>
        <span className="text-[#787269]">/</span>
        <Link href={`/learn/${domain.slug}`} className="text-[#B3AEA8] hover:text-white transition-colors">
          {domain.name}
        </Link>
        <span className="text-[#787269]">/</span>
        <span className="text-white">{topic.title}</span>
      </div>

      <div className="max-w-4xl mx-auto px-8 py-12">
        {/* HEADER */}
        <div className="mb-12">
          <div className="text-[12px] font-bold text-[#D4825E] uppercase tracking-wider mb-3">
            {domain.name} <span className="text-[#787269] mx-2">→</span> {topic.level}
          </div>
          
          <h1 className="text-[40px] font-bold text-white mb-6 leading-tight">{topic.title}</h1>
          
          <div className="flex items-center gap-3 mb-8">
            <span className="px-3 py-1 rounded-md text-[12px] font-bold uppercase tracking-wider"
              style={{ backgroundColor: `${getDifficultyColor(topic.level)}15`, color: getDifficultyColor(topic.level) }}>
              {topic.level}
            </span>
            {topic.studyTime && (
              <span className="flex items-center gap-1.5 text-[12px] text-[#B3AEA8] bg-[#262421] border border-[#383530] px-3 py-1 rounded-md">
                {topic.studyTime}
              </span>
            )}
          </div>

          {topic.why && topic.why.trim() && (
            <div className="border border-[#383530] bg-[#262421] rounded px-5 py-4 mb-8">
              <div className="text-[11px] font-bold text-[#D4825E] uppercase tracking-wider mb-2">Why this matters</div>
              <p className="text-[15px] text-[#E4DDD4] leading-relaxed">{topic.why.trim()}</p>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-[#211F1C] border border-[#383530] rounded-xl p-5">
              <div className="text-[12px] font-semibold text-[#B3AEA8] uppercase tracking-wider mb-4 flex items-center gap-2">
                Prerequisites
              </div>
              {topic.prerequisites.length > 0 ? (
                <div className="flex flex-wrap">
                  {topic.prerequisites.map(p => renderChip(p, true))}
                </div>
              ) : (
                <div className="text-[13px] text-[#787269] italic">None required</div>
              )}
            </div>

            <div className="bg-[#211F1C] border border-[#383530] rounded-xl p-5">
              <div className="text-[12px] font-semibold text-[#B3AEA8] uppercase tracking-wider mb-4 flex items-center gap-2">
                <Icon name="arrow-right" size={14} className="text-[#7DB37D]" /> What This Unlocks
              </div>
              {topic.unlocks.length > 0 ? (
                <div className="flex flex-wrap">
                  {topic.unlocks.map(u => renderChip(u, false))}
                </div>
              ) : (
                <div className="text-[13px] text-[#787269] italic">End of path</div>
              )}
            </div>
          </div>
          
          {(() => {
            const dojoSlug = dojoSlugFor(topic.title);
            const arch = findArch(topic.title);
            
            const topicIndex = domain.topics.findIndex(t => t.slug === topic.slug);
            const prevTopic = topicIndex > 0 ? domain.topics[topicIndex - 1] : null;
            const nextTopic = topicIndex < domain.topics.length - 1 ? domain.topics[topicIndex + 1] : null;
            
            if (!dojoSlug && !arch && !prevTopic && !nextTopic) return null;

            return (
              <div className="mt-8 pt-8 border-t border-[#383530] flex flex-wrap gap-3 items-center">
                <span className="text-[12px] font-bold text-[#787269] uppercase tracking-wider mr-2">Continue</span>
                
                {prevTopic && (
                  <Link href={`/learn/${domain.slug}/${prevTopic.slug}`} className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#262421] border border-[#383530] rounded-md text-[12px] font-medium text-[#B3AEA8] hover:text-white hover:border-[#787269] transition-colors">
                    ← {prevTopic.title}
                  </Link>
                )}
                
                {nextTopic && (
                  <Link href={`/learn/${domain.slug}/${nextTopic.slug}`} className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#262421] border border-[#383530] rounded-md text-[12px] font-medium text-[#B3AEA8] hover:text-white hover:border-[#787269] transition-colors">
                    {nextTopic.title} →
                  </Link>
                )}

                {dojoSlug && (
                  <Link href={`/dojo/${dojoSlug}`} className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#262421] border border-[#D4825E]/30 rounded-md text-[12px] font-medium text-[#D4825E] hover:bg-[#D4825E]/10 transition-colors ml-auto">
                    Practice: {dojoSlug} →
                  </Link>
                )}

                {arch && (
                  <Link href={`/architectures/${arch.slug}`} className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#262421] border border-[#D4825E]/30 rounded-md text-[12px] font-medium text-[#D4825E] hover:bg-[#D4825E]/10 transition-colors">
                    Architecture: {arch.name} →
                  </Link>
                )}
              </div>
            );
          })()}
        </div>

        {/* PREREQUISITE CHAIN */}
        {(prereqEdgesTo.length > 0 || prereqEdgesFrom.length > 0) && (
          <FadeIn>
            <div className="bg-[#262421] border border-[#383530] rounded-xl p-6 mb-16">
              <h3 className="text-[14px] font-bold text-white mb-4">Prerequisite Chain</h3>
              <div className="flex flex-col gap-4">
                {prereqEdgesTo.length > 0 && (
                  <div>
                    <div className="text-[11px] font-medium text-[#787269] mb-2 uppercase">Learn these first</div>
                    <div className="flex flex-wrap">
                      {prereqEdgesTo.map(e => renderChip(e.from, true))}
                    </div>
                  </div>
                )}
                {prereqEdgesFrom.length > 0 && (
                  <div>
                    <div className="text-[11px] font-medium text-[#787269] mb-2 uppercase">This unlocks</div>
                    <div className="flex flex-wrap">
                      {prereqEdgesFrom.map(e => renderChip(e.to, false))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </FadeIn>
        )}

        {/* DYNAMIC SECTIONS - RENDERED FROM TS DATA */}
        <div className="space-y-12">
          {mdxContent && (
            <FadeIn>
              <article className="curriculum-lesson">
                <MdxRenderer source={mdxContent} />
              </article>
            </FadeIn>
          )}

          {/* Motivation section */}
          {topic.why && (
            <FadeIn>
              <section id="motivation" className="bg-[#262421] border border-[#383530] rounded-xl p-8 relative overflow-hidden">
                <h2 className="text-[20px] font-bold text-white mb-4 border-b border-[#383530] pb-2 flex items-center gap-2">
                  Why this exists
                </h2>
                <div className="text-[16px] leading-[1.8] text-[#E4DDD4] italic">
                  &quot;{topic.why}&quot;
                </div>
              </section>
            </FadeIn>
          )}

          {/* Practice section */}
          {(() => {
            const dojoSlug = dojoSlugFor(topic.title);
            const arch = findArch(topic.title);
            if (!dojoSlug && !arch) return null;

            return (
              <FadeIn>
                <section id="practice" className="bg-[#262421] border border-[#383530] rounded-xl p-6">
                  <h2 className="text-[18px] font-bold text-white mb-4">Hands-on Practice & Reference Models</h2>
                  <p className="text-[13px] text-[#B3AEA8] mb-6">Apply your theoretical learning immediately with these practice items:</p>
                  
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {dojoSlug && (
                      <div>
                        <Link href={`/dojo/${dojoSlug}`} className="bg-[#2D2B28] border border-[#383530] p-5 rounded-xl block hover:border-[#D4825E]/40 transition-colors h-full flex flex-col justify-between">
                          <div>
                            <div className="text-[10px] font-bold text-[#D4825E] uppercase tracking-wider mb-1">Dojo Challenge</div>
                            <div className="text-[15px] font-bold text-white mb-2">{dojoSlug}</div>
                            <p className="text-[12px] text-[#B3AEA8] mb-4">Implement this concept from scratch in the browser coding dojo.</p>
                          </div>
                          <span className="text-[12px] text-[#D4825E] font-medium flex items-center gap-1 mt-4">Practice Now <Icon name="arrow-right" size={14} /></span>
                        </Link>
                      </div>
                    )}

                    {arch && (
                      <div>
                        <Link href={`/architectures/${arch.slug}`} className="bg-[#2D2B28] border border-[#383530] p-5 rounded-xl block hover:border-[#D4825E]/40 transition-colors h-full flex flex-col justify-between">
                          <div>
                            <div className="text-[10px] font-bold text-[#D4825E] uppercase tracking-wider mb-1">Reference Architecture</div>
                            <div className="text-[15px] font-bold text-white mb-2">{arch.name}</div>
                            <p className="text-[12px] text-[#B3AEA8] mb-4">Read deep analysis, lineage, and implementation code of this architecture.</p>
                          </div>
                          <span className="text-[12px] text-[#D4825E] font-medium flex items-center gap-1 mt-4">View Model Details <Icon name="arrow-right" size={14} /></span>
                        </Link>
                      </div>
                    )}
                  </div>
                </section>
              </FadeIn>
            );
          })()}
        </div>
      </div>
    </div>
    </>
  );
}
