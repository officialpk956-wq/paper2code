import ArchitectureStudio from '@/components/system-design/ArchitectureStudio';
import type { Metadata } from 'next';
import { withSeo } from '@/lib/seo';
import { PageSummary } from '@/components/PageSummary';

export const metadata: Metadata = withSeo('/system-design', {
  title: 'AI System Design | paper2code',
  description: 'Build interactive AI system architectures, simulate traffic, and identify capacity bottlenecks.',
});

export default function SystemDesignPage() {
  return (
    <>
      <PageSummary
        title="AI System Design"
        description="Build, connect, and simulate production AI infrastructure in the Architecture Studio."
      />
      <div className="studio-shell py-6 sm:py-8">
        <ArchitectureStudio />
      </div>
    </>
  );
}
