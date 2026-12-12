import ArchitectureStudio from '@/components/system-design/ArchitectureStudio';
import SystemCanvas from '@/components/learn/systems/SystemCanvas';
import type { Metadata } from 'next';
import { withSeo } from '@/lib/seo';
import Link from 'next/link';
import { SD_SYSTEMS } from '@/data/content/systemDesign';

import { MotionDiv } from '@/components/anim/MotionDiv';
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
      {/* GRID */}
      <div className="studio-shell py-6 sm:py-8">
        <nav aria-label="System design sections" className="studio-section-nav"><a href="#architecture-studio">Architecture studio</a><a href="#design-canvas">Pipeline exercise</a><a href="#system-library">System library</a></nav>
        <div id="architecture-studio" className="studio-anchor mb-8"><ArchitectureStudio /></div>
        <div id="design-canvas" className="studio-anchor"><SystemCanvas /></div>
        <h2 id="system-library" className="studio-anchor mb-5 text-2xl font-semibold">System library</h2>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {SD_SYSTEMS.map(sys => {
            // Count total hands-on projects across all modules
            const projectCount = sys.modules.reduce((acc, mod) => acc + mod.handsOnProjects.length, 0);
            
            return (
              <Link key={sys.slug} href={`/system-design/${sys.slug}`} className="block">
                <MotionDiv
                  className="group bg-[#192733] border border-[#344957] rounded-2xl p-6 hover:border-[#E5A17F]/50 transition-all flex flex-col h-full"
                  transition={{ type: 'spring', stiffness: 400, damping: 25 }}
                >
                  <div className="text-xs font-bold text-[#E5A17F] uppercase tracking-wider mb-2">
                    System {sys.number}
                  </div>
                  <h2 className="text-[20px] font-bold text-white mb-3 group-hover:text-[#E5A17F] transition-colors leading-tight">
                    {sys.name}
                  </h2>
                  
                  <div className="mt-auto space-y-3">
                    <div className="flex items-center text-[12px] text-[#B6C6D0]">
                      <span className="w-1.5 h-1.5 rounded-full bg-[#7DB37D] mr-2"></span>
                      4 levels · Beginner → Research
                    </div>
                    <div className="flex items-center justify-between pt-4 border-t border-[#344957]">
                      <span className="text-[12px] font-medium text-[#B6C6D0]">
                        {projectCount} Hands-on Projects
                      </span>
                      <Icon name="arrow-right" size={16} className="text-[#B6C6D0] group-hover:text-[#E5A17F] transition-colors" />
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
