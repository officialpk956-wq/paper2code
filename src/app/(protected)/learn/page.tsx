import LLMInternals from '@/components/learn/systems/LLMInternals';
import type { Metadata } from 'next';
import { withSeo } from '@/lib/seo';
import Link from 'next/link';
import { CURRICULUM } from '@/data/content/curriculum';
import StaggerList from '@/components/StaggerList';
import { MotionDiv } from '@/components/anim/MotionDiv';
import { Reveal } from '@/components/anim';
import ResearchCapstones from '@/components/learn/capstones/ResearchCapstones';
import StructuredPaths from '@/components/learn/paths/StructuredPaths';

export const metadata: Metadata = withSeo('/learn', {
  title: `Curriculum: ${CURRICULUM.length} ML Learning Domains | paper2code`,
  description: `A structured path from basics to advanced ML research, across ${CURRICULUM.length} domains from mathematics to production deployment.`,
});

export default function LearnPage() {
  return (
    <>
    <div className="min-h-screen bg-transparent text-white py-8 sm:py-12">
      <div className="studio-shell">
        <Reveal className="mb-8">
          <h1 className="studio-heading text-white mb-3">Curriculum</h1>
          <p className="text-sm text-[#B6C6D0]">
            A structured path from basics to advanced research.
          </p>
        </Reveal>

        <div className="workflow-grid" aria-label="Choose your learning goal">
          <a className="workflow-link" href="#learning-paths"><strong>Follow a guided path</strong><span>Start with foundations or specialize in transformers and vision.</span></a>
          <Link className="workflow-link" href="/learn/mathematics"><strong>Practice mathematics</strong><span>Explore the concepts behind model implementations.</span></Link>
          <a className="workflow-link" href="#llm-internals"><strong>Explore LLM internals</strong><span>Experiment with attention and memory.</span></a>
          <a className="workflow-link" href="#research-capstones"><strong>Reproduce research</strong><span>Work through a guided research project.</span></a>
        </div>
        <nav aria-label="Curriculum sections" className="studio-section-nav"><a href="#learning-paths">Learning paths</a><a href="#llm-internals">LLM internals</a><a href="#research-capstones">Research capstones</a><a href="#learning-domains">All domains</a></nav>
        <div id="learning-paths" className="studio-anchor"><StructuredPaths /></div>
        <div id="llm-internals" className="studio-anchor"><LLMInternals /></div>
        <div id="research-capstones" className="studio-anchor"><ResearchCapstones /></div>
        <h2 id="learning-domains" className="studio-anchor text-2xl font-semibold mb-5">Learning domains</h2>
        <StaggerList className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {CURRICULUM.map((domain) => {
            const topicCount = domain.topics.length;
            const beginnerCount = domain.topics.filter(t => t.level === 'Beginner').length;
            const intermediateCount = domain.topics.filter(t => t.level === 'Intermediate').length;
            const advancedCount = domain.topics.filter(t => t.level === 'Advanced').length;
            const expertCount = domain.topics.filter(t => t.level === 'Expert').length;

            return (
              <div key={domain.slug} className="relative h-full">
                <Link 
                  href={`/learn/${domain.slug}`}
                  className="bg-[#192733] border border-[#344957] rounded-xl p-5 hover:border-[#E5A17F]/40 transition-colors flex flex-col h-full block"
                >
                  <div className="text-xs font-semibold text-[#E5A17F] mb-2 uppercase tracking-wider">
                    Domain {domain.number}
                  </div>
                  <h2 className="text-[18px] font-bold text-white mb-4 leading-tight">{domain.name}</h2>
                  <div className="mt-auto">
                    <div className="flex justify-between items-end mb-2">
                      <span className="text-[12px] font-medium text-[#B6C6D0]">{topicCount} Topics</span>
                    </div>
                    
                    {/* 4-segment level bar */}
                    <div className="flex gap-1 h-1.5 w-full">
                      {topicCount > 0 ? (
                        <>
                          <MotionDiv className="h-full bg-[#7DB37D] rounded-l-sm" initial={{ width: 0 }} whileInView={{ width: `${(beginnerCount / topicCount) * 100}%` }} viewport={{ once: true }} transition={{ duration: 0.6, ease: 'easeOut', delay: 0 * 0.08 }} title={`Beginner: ${beginnerCount}`} />
                          <MotionDiv className="h-full bg-[#D2A64A]" initial={{ width: 0 }} whileInView={{ width: `${(intermediateCount / topicCount) * 100}%` }} viewport={{ once: true }} transition={{ duration: 0.6, ease: 'easeOut', delay: 1 * 0.08 }} title={`Intermediate: ${intermediateCount}`} />
                          <MotionDiv className="h-full bg-[#CF6F66]" initial={{ width: 0 }} whileInView={{ width: `${(advancedCount / topicCount) * 100}%` }} viewport={{ once: true }} transition={{ duration: 0.6, ease: 'easeOut', delay: 2 * 0.08 }} title={`Advanced: ${advancedCount}`} />
                          <MotionDiv className="h-full bg-[#E5A17F] rounded-r-sm" initial={{ width: 0 }} whileInView={{ width: `${(expertCount / topicCount) * 100}%` }} viewport={{ once: true }} transition={{ duration: 0.6, ease: 'easeOut', delay: 3 * 0.08 }} title={`Expert: ${expertCount}`} />
                        </>
                      ) : (
                        <div className="h-full w-full bg-[#344957] rounded-sm" />
                      )}
                    </div>
                    <div className="flex justify-between text-xs text-[#B6C6D0] mt-1">
                      <span>Beg</span>
                      <span>Int</span>
                      <span>Adv</span>
                      <span>Exp</span>
                    </div>
                  </div>
                </Link>
              </div>
            );
          })}
        </StaggerList>

        {CURRICULUM.length === 0 && (
          <div className="py-20 text-center text-[#B6C6D0] border border-[#344957] border-dashed rounded-xl">
            No results found.
          </div>
        )}
      </div>
    </div>
    </>
  );
}
