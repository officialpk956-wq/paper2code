import ArchitectureStudio from '@/components/system-design/ArchitectureStudio';
import type { Metadata } from 'next';
import { withSeo } from '@/lib/seo';
import styles from '@/components/system-design/workspace.module.css';

export const metadata: Metadata = withSeo('/system-design', {
  title: 'AI System Design | paper2code',
  description: 'Build interactive AI system architectures, simulate traffic, and identify capacity bottlenecks.',
});

export default function SystemDesignPage() {
  return (
    <div className={styles.fullWorkspace}>
      <ArchitectureStudio />
    </div>
  );
}
