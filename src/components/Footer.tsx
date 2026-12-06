'use client';

import Link from 'next/link';
import Brand from './Brand';
import { LEGAL } from '@/lib/legal';

const FOOTER_COLS = [
  { 
    title: 'Product', 
    links: [
      { label: 'Dojo', href: '/dojo' }, 
      { label: 'Papers', href: '/papers' }, 
      { label: 'Learn', href: '/learn' }, 
      { label: 'Labs', href: '/labs' }
    ] 
  },
  { 
    title: 'Company', 
    links: [
      { label: 'About', href: '/about' },
      { label: 'System Design', href: '/system-design' }, 
      { label: 'Architectures', href: '/architectures' }, 
      { label: 'Contact', href: `mailto:${LEGAL.contactEmail}` }
    ] 
  },
  { 
    title: 'Legal',   
    links: [
      { label: 'Privacy', href: '/privacy' }, 
      { label: 'Terms', href: '/terms' }, 
      { label: 'Security', href: '/security' }, 
      { label: 'Cookies', href: '/cookies' }
    ] 
  },
];

export function Footer() {
  return (
    <footer className="mt-auto border-t border-[#2D2B28] bg-[#211F1C] px-6 md:px-12 py-10">
      <div className="mx-auto flex max-w-7xl flex-col justify-between gap-10 md:flex-row">
        <div className="max-w-sm">
          <div className="flex items-center gap-2">
            <Brand />
          </div>
          <p className="mt-2 text-sm text-[#BDB7AE]">Bridge research and practice.</p>
        </div>
        <div className="flex flex-wrap gap-12">
          {FOOTER_COLS.map(col => (
            <div key={col.title} className="flex flex-col gap-2">
              <div className="text-xs font-semibold uppercase tracking-wider text-white">{col.title}</div>
              {col.links.map(l => (
                <Link key={l.label} href={l.href} className="text-sm text-[#BDB7AE] transition-colors hover:text-white">
                  {l.label}
                </Link>
              ))}
            </div>
          ))}
        </div>
      </div>
      <div className="mx-auto mt-12 flex max-w-7xl items-center justify-between border-t border-[#2D2B28] pt-6">
        <div className="text-xs text-[#BDB7AE]">© 2026 paper2code</div>
        <div className="text-xs text-[#BDB7AE] flex gap-4">
          <Link href="/privacy" className="hover:text-white transition-colors">Privacy</Link>
          <Link href="/terms" className="hover:text-white transition-colors">Terms</Link>
        </div>
      </div>
    </footer>
  );
}

export default Footer;
