import type { Metadata, Viewport } from 'next';
import { IBM_Plex_Sans } from 'next/font/google';
import './globals.css';
import { TopNavbar } from '@/components/TopNavbar';
import { AuthModalProvider } from '@/components/AuthModalContext';
import { AuthModal } from '@/components/AuthModal';
import 'katex/dist/katex.min.css';
import PageTransition from '@/components/PageTransition';
import { MotionProvider } from '@/components/anim';
import { SITE_URL } from '@/lib/seo';

const sans = IBM_Plex_Sans({ subsets: ['latin'], weight: ['400', '500', '600', '700'], variable: '--font-sans' });

export const viewport: Viewport = {
  width: 'device-width',
  initialScale: 1,
  themeColor: '#211F1C',
};

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: 'paper2code: From Papers to Code',
  description: 'Upload ML papers and get coding challenges, architecture diagrams, and guided implementations.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`dark ${sans.variable}`}>
      <body>
        <MotionProvider>
          <AuthModalProvider>
            <TopNavbar />
            <PageTransition>
              <div className="page-fade-in">{children}</div>
            </PageTransition>
            <AuthModal />
          </AuthModalProvider>
        </MotionProvider>
      </body>
    </html>
  );
}
