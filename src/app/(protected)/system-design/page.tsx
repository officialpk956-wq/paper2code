import type { Metadata } from 'next';
import { withSeo } from '@/lib/seo';
import Link from 'next/link';
import { SD_SYSTEMS } from '@/data/content/systemDesign';

import { MotionDiv } from '@/components/anim/MotionDiv';
import { Reveal } from '@/components/anim';
import { PageSummary } from '@/components/PageSummary';
import { Icon } from '@/components/ui/Icon';

export const metadata: Metadata = withSeo('/system-design', {
  title: `AI System Design: ${SD_SYSTEMS.length} Production Systems | paper2code`,
  description: 'Master the architecture of production AI systems: vector search, LLM serving, RAG, and agentic workflows.',
});

export default function SystemDesignPage() {
  return (
    <>
    <PageSummary
      title="AI System Design"
      description="Master the architecture of production AI systems. Learn how to design scalable, robust infrastructure for vector search, LLM serving, RAG, and agentic workflows."
    />
    <div className="min-h-screen bg-transparent text-white">
      {/* HEADER */}
      <div className="border-b border-[#383530] bg-[#211F1C] px-8 py-10 text-center">
        <Reveal>
          <h1 className="text-[32px] font-bold text-white mb-3">AI System Design</h1>
          <p className="text-[15px] text-[#B3AEA8] max-w-2xl mx-auto">
            Master the architecture of production AI systems. Learn how to design scalable,
            robust infrastructure for vector search, LLM serving, RAG, and agentic workflows.
          </p>
        </Reveal>
      </div>

      {/* GRID */}
      <div className="max-w-6xl mx-auto px-8 py-12">
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {SD_SYSTEMS.map(sys => {
            // Count total hands-on projects across all modules
            const projectCount = sys.modules.reduce((acc, mod) => acc + mod.handsOnProjects.length, 0);
            
            return (
              <Link key={sys.slug} href={`/system-design/${sys.slug}`} className="block">
                <MotionDiv
                  className="group bg-[#262421] border border-[#383530] rounded-2xl p-6 hover:border-[#D4825E]/50 transition-all flex flex-col h-full"
                  transition={{ type: 'spring', stiffness: 400, damping: 25 }}
                >
                  <div className="text-[11px] font-bold text-[#D4825E] uppercase tracking-wider mb-2">
                    System {sys.number}
                  </div>
                  <h2 className="text-[20px] font-bold text-white mb-3 group-hover:text-[#D4825E] transition-colors leading-tight">
                    {sys.name}
                  </h2>
                  
                  <div className="mt-auto space-y-3">
                    <div className="flex items-center text-[12px] text-[#B3AEA8]">
                      <span className="w-1.5 h-1.5 rounded-full bg-[#7DB37D] mr-2"></span>
                      4 levels · Beginner → Research
                    </div>
                    <div className="flex items-center justify-between pt-4 border-t border-[#383530]">
                      <span className="text-[12px] font-medium text-[#787269]">
                        {projectCount} Hands-on Projects
                      </span>
                      <Icon name="arrow-right" size={16} className="text-[#787269] group-hover:text-[#D4825E] transition-colors" />
                    </div>
                  </div>
                </MotionDiv>
              </Link>
            );
          })}
        </div>
      </div>
    </div>
    </>
  );
}
