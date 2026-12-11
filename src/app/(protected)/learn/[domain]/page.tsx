import type { Metadata } from 'next';
import { withSeo, NOINDEX } from '@/lib/seo';
import Link from 'next/link';
import { CURRICULUM, CurriculumTopic } from '@/data/content/curriculum';
import { FadeIn } from '@/components/FadeIn';
import { LearnField } from '@/components/learn/LearnField';
import { Icon } from '@/components/ui/Icon';
import MathLab from '@/components/learn/math/MathLab';

const getDifficultyColor = (diff: string) => {
  switch(diff) {
    case 'Beginner': return '#7DB37D';
    case 'Intermediate': return '#D2A64A';
    case 'Advanced': return '#CF6F66';
    case 'Expert': return '#DC9674';
    default: return '#BDB7AE';
  }
};

export async function generateMetadata({ params }: { params: Promise<{ domain: string }> }): Promise<Metadata> {
  const { domain: domainSlug } = await params;
  const domain = CURRICULUM.find(d => d.slug === domainSlug);
  if (!domain) return { title: 'Domain Not Found | paper2code', ...NOINDEX };
  return withSeo(`/learn/${domainSlug}`, {
    title: `${domain.name}: Learning Domain | paper2code`,
    description: `Study ${domain.topics.length} topics in ${domain.name}, from beginner to expert level.`,
  });
}

export default async function DomainPage({ params }: { params: Promise<{ domain: string }> }) {
  const { domain: domainSlug } = await params;

  const domain = CURRICULUM.find(d => d.slug === domainSlug);

  if (!domain) {
    return (
      <div className="min-h-screen bg-transparent text-white flex flex-col items-center justify-center">
        <h1 className="text-2xl font-bold mb-4">Domain not found</h1>
        <Link href="/learn" className="text-[#DC9674] hover:underline">
          ← Back to Curriculum
        </Link>
      </div>
    );
  }

  // Group topics by level
  const groupedTopics: Record<string, CurriculumTopic[]> = {
    Beginner: [],
    Intermediate: [],
    Advanced: [],
    Expert: []
  };
  domain.topics.forEach(t => groupedTopics[t.level].push(t));

  // Stats counts
  const beginnerCount    = groupedTopics.Beginner.length;
  const intermediateCount = groupedTopics.Intermediate.length;
  const advancedCount    = groupedTopics.Advanced.length;
  const expertCount      = groupedTopics.Expert.length;

  return (
    <>
    <div className="min-h-screen bg-transparent text-white">
      {/* Top Nav */}
      <FadeIn>
        <div className="border-b border-[#45413A] px-4 sm:px-8 py-6 bg-[#211F1C] relative">
          <div className="pointer-events-none absolute inset-0 overflow-hidden opacity-25">
            <LearnField color="#DC9674" />
          </div>
          <Link href="/learn" className="text-[#BDB7AE] hover:text-white text-sm flex items-center gap-1.5 mb-6 transition-colors">
            <Icon name="chevron-left" size={16} /> Back to Curriculum
          </Link>
          <div className="text-[12px] font-semibold text-[#DC9674] mb-2 tracking-wider">DOMAIN {domain.number}</div>
          <h1 className="text-[32px] font-bold text-white leading-tight">{domain.name}</h1>

          {/* Stats pills */}
          <div className="flex flex-wrap items-center gap-2 mt-4">
            <span className="text-xs text-[#BDB7AE] font-medium">{domain.topics.length} Topics</span>
            {beginnerCount > 0 && (
              <span className="rounded px-2.5 py-0.5 text-xs font-semibold" style={{ backgroundColor: '#7DB37D15', color: '#7DB37D' }}>
                {beginnerCount} Beginner
              </span>
            )}
            {intermediateCount > 0 && (
              <span className="rounded px-2.5 py-0.5 text-xs font-semibold" style={{ backgroundColor: '#D2A64A15', color: '#D2A64A' }}>
                {intermediateCount} Intermediate
              </span>
            )}
            {advancedCount > 0 && (
              <span className="rounded px-2.5 py-0.5 text-xs font-semibold" style={{ backgroundColor: '#CF6F6615', color: '#CF6F66' }}>
                {advancedCount} Advanced
              </span>
            )}
            {expertCount > 0 && (
              <span className="rounded px-2.5 py-0.5 text-xs font-semibold" style={{ backgroundColor: '#DC967415', color: '#DC9674' }}>
                {expertCount} Expert
              </span>
            )}
          </div>
        </div>
      </FadeIn>

      <div className="max-w-5xl mx-auto px-4 sm:px-4 sm:px-8 py-6 sm:py-8 space-y-10">
        {domain.slug === 'mathematics' && <MathLab />}
        {(['Beginner', 'Intermediate', 'Advanced', 'Expert'] as const).map((level, levelIdx) => {
          const topics = groupedTopics[level];
          if (topics.length === 0) return null;
          const levelDelay = levelIdx * 0.1;
          return (
            <FadeIn key={level} delay={levelDelay}>
              <div>
                <FadeIn>
                  <div className="text-[12px] font-bold tracking-widest uppercase mb-6 flex items-center gap-3"
                    style={{ color: getDifficultyColor(level) }}>
                    {level}
                    <div className="flex-1 h-px bg-[#45413A]"></div>
                  </div>
                </FadeIn>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {topics.map((t, topicIdx) => (
                    <FadeIn key={t.slug} delay={topicIdx * 0.06}>
                      <div className="relative h-full">
                        <Link
                          href={`/learn/${domain.slug}/${t.slug}`}
                          className="bg-[#282622] border border-[#45413A] p-6 rounded-xl block hover:border-[#DC9674]/40 transition-colors group flex flex-col h-full"
                        >
                          <div className="flex items-start justify-between mb-4">
                            <div>
                              <h3 className="text-[18px] font-bold text-white group-hover:text-[#DC9674] transition-colors">{t.title}</h3>
                              <div className="text-[14px] text-[#BDB7AE] mt-2 line-clamp-2 leading-relaxed">{t.why}</div>
                            </div>
                          </div>
                          <div className="mt-auto pt-4 flex items-center justify-between border-t border-[#45413A]">
                            <div className="flex items-center gap-3">
                              <span className="px-2.5 py-1 rounded-md text-xs font-bold uppercase tracking-wider"
                                style={{ backgroundColor: `${getDifficultyColor(t.level)}15`, color: getDifficultyColor(t.level) }}>
                                {t.level}
                              </span>
                              {t.studyTime && (
                                <span className="flex items-center gap-1.5 text-xs text-[#BDB7AE]">
                                  {t.studyTime}
                                </span>
                              )}
                            </div>
                            <Icon name="arrow-right" size={16} className="text-[#BDB7AE] group-hover:text-[#DC9674] transition-colors" />
                          </div>
                        </Link>
                      </div>
                    </FadeIn>
                  ))}
                </div>
              </div>
            </FadeIn>
          );
        })}
      </div>
    </div>
    </>
  );
}
