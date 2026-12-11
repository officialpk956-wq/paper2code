'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { useAuthModal } from './AuthModalContext';
import Brand from './Brand';
import { Icon } from '@/components/ui/Icon';

type NavItem = { label: string; href: string; desc?: string };
type NavEntry = { label: string; href?: string; items?: NavItem[] };



// Grouped navigation — only routes that exist in this app (nothing 404s).
const NAV: NavEntry[] = [
  { label: 'Papers', href: '/papers' },
  { label: 'Dojo', href: '/dojo' },
  {
    label: 'Learn',
    items: [
      { label: 'Curriculum', href: '/learn', desc: 'Structured learning paths' },
      { label: 'Architectures', href: '/architectures', desc: 'Model blueprints' },
      { label: 'System Design', href: '/system-design', desc: 'ML case studies' },
      { label: 'Labs', href: '/labs', desc: 'Interactive experiments' },
      { label: 'Model visualizer', href: '/model-viz', desc: 'Inspect model layers' },
      { label: 'Extract code', href: '/extract-code', desc: 'From paper to implementation' },
    ],
  },
];

export function TopNavbar() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  const [accountOpen, setAccountOpen] = useState(false);
  const [desktopGroup, setDesktopGroup] = useState<string | null>(null);
  const [mobileGroup, setMobileGroup] = useState<string | null>(null);
  const drawerRef = useRef<HTMLElement>(null);
  const menuRef = useRef<HTMLButtonElement>(null);
  const { open: openAuth, user, signOut } = useAuthModal();

  useEffect(() => {
    setOpen(false);
    setAccountOpen(false);
    setDesktopGroup(null);
    setMobileGroup(null);
  }, [pathname]);

  useEffect(() => {
    if (!open) return;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const drawer = drawerRef.current;
    drawer?.querySelector<HTMLButtonElement>('button')?.focus();
    const keydown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { event.preventDefault(); setOpen(false); }
      if (event.key !== 'Tab' || !drawer) return;
      const elements = Array.from(drawer.querySelectorAll<HTMLElement>('a[href], button:not([disabled])'));
      const first = elements[0], last = elements[elements.length - 1];
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
    };
    document.addEventListener('keydown', keydown);
    return () => {
      document.body.style.overflow = overflow;
      document.removeEventListener('keydown', keydown);
      menuRef.current?.focus();
    };
  }, [open]);

  const isActive = (href: string) => pathname === href || pathname.startsWith(href + '/');
  const groupActive = (e: NavEntry) =>
    e.href ? isActive(e.href) : !!e.items?.some((i) => isActive(i.href));

  const triggerCls = (active: boolean) =>
    'flex h-full items-center gap-1 px-4 text-sm transition-colors ' +
    (active
      ? 'text-[#E5A17F] border-b-2 border-[#E5A17F] bg-[#E5A17F]/[0.08]'
      : 'text-[#B6C6D0] hover:text-white border-b-2 border-transparent');

  return (
    <header
      className={`studio-header sticky top-0 z-50 h-14 border-b ${NAV.some(entry => groupActive(entry)) ? 'p2c-product-header' : ''}`}
      style={{ background: 'rgba(16,25,34,0.98)', borderColor: '#223340' }}
    >
      <div className="mx-auto flex h-full items-center justify-between px-4">
        {/* Logo */}
        <Link href="/" className="flex items-center gap-2">
          <Brand />
        </Link>

        {/* Desktop nav */}
        <nav className="p2c-top-nav hidden h-full items-center md:flex">
          {NAV.map((entry) => {
            const active = groupActive(entry);

            if (!entry.items) {
              return (
                <Link key={entry.label} href={entry.href!} aria-current={active ? 'page' : undefined} className={triggerCls(active)}>
                  {entry.label}
                </Link>
              );
            }

            return (
              <div key={entry.label} className="relative h-full" onMouseEnter={() => setDesktopGroup(entry.label)}
                onMouseLeave={() => setDesktopGroup(null)} onBlur={event => {
                  if (!event.currentTarget.contains(event.relatedTarget)) setDesktopGroup(null);
                }} onKeyDown={event => { if (event.key === 'Escape') { setDesktopGroup(null); event.currentTarget.querySelector('button')?.focus(); } }}>
                <button type="button" aria-expanded={desktopGroup === entry.label} aria-controls={`desktop-nav-${entry.label}`}
                  onClick={() => setDesktopGroup(desktopGroup === entry.label ? null : entry.label)}
                  className={triggerCls(active) + ' outline-none focus-visible:ring-2 focus-visible:ring-[#E5A17F]'}>
                  {entry.label}
                  <Icon name="chevron-down" size={12} className="opacity-60" />
                </button>
                {/* Dropdown (pt-2 bridges the hover gap): plain show/hide, no movement. */}
                <div id={`desktop-nav-${entry.label}`} className={(desktopGroup === entry.label ? 'visible' : 'invisible') + ' absolute left-0 top-full z-50 min-w-[260px] pt-2'}>
                  <div className="rounded border border-[#344957] bg-[#141F2A] p-1.5">
                    {entry.items.map((item) => {
                      const iActive = isActive(item.href);
                      return (
                        <Link
                          key={item.href}
                          href={item.href}
                          className={'block rounded px-3 py-2 ' + (iActive ? 'bg-[#E5A17F]/10' : 'hover:bg-white/[0.06]')}
                        >
                          <div className={'text-sm font-medium ' + (iActive ? 'text-[#E5A17F]' : 'text-white')}>
                            {item.label}
                          </div>
                          {item.desc && <div className="mt-0.5 text-xs text-[#B6C6D0]">{item.desc}</div>}
                        </Link>
                      );
                    })}
                  </div>
                </div>
              </div>
            );
          })}
        </nav>

        {/* Right side */}
        <div className="flex items-center gap-2">
          <div className="hidden items-center gap-2 md:flex">
            {user ? (
              <div className="relative" onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) setAccountOpen(false); }} onKeyDown={event => { if (event.key === 'Escape') { setAccountOpen(false); event.currentTarget.querySelector('button')?.focus(); } }}>
                <button type="button" aria-label="Account menu" aria-expanded={accountOpen} onClick={() => setAccountOpen(v => !v)} className="p2c-button p2c-button-ghost"><span className="flex h-7 w-7 items-center justify-center rounded-full bg-brand text-xs font-bold text-black">{user.name.charAt(0).toUpperCase()}</span><Icon name="chevron-down" /></button>
                {accountOpen && <div className="absolute right-0 top-full mt-2 w-52 rounded-lg border border-border bg-surface p-2 shadow-lg"><div className="px-3 py-2 text-sm font-medium break-words">{user.name}</div><Link href="/papers?tab=workspace" className="block rounded px-3 py-2 text-sm hover:bg-surface-3" onClick={() => setAccountOpen(false)}>My workspace</Link><button type="button" onClick={() => {setAccountOpen(false); signOut();}} className="w-full rounded px-3 py-2 text-left text-sm hover:bg-surface-3">Sign Out</button></div>}
              </div>
            ) : (
              <>
                <button type="button" onClick={() => openAuth('signin')}
                  className="rounded-lg border border-[#344957] bg-[#192733] px-3 py-1.5 text-xs text-[#EFF4F6] transition-colors hover:bg-[#223340]">
                  Sign In
                </button>
                <button type="button" onClick={() => openAuth('signup')}
                  className="rounded bg-[#E5A17F] px-4 py-1.5 text-xs font-semibold text-black transition-colors hover:bg-[#F0B99B]">
                  Get Started
                </button>
              </>
            )}
          </div>

          {/* Mobile menu toggle */}
          <button ref={menuRef} type="button" aria-label="Open menu" aria-expanded={open} aria-controls="mobile-navigation" onClick={() => setOpen(true)}
            className="flex items-center justify-center min-h-11 min-w-11 p-2 text-[#B6C6D0] hover:text-white md:hidden">
            <Icon name="menu" size={20} />
          </button>
        </div>
      </div>

      {/* Mobile drawer: backdrop fades, the panel slides in from the left. */}
      <AnimatePresence>
      {open && (
        <div key="drawer" className="fixed inset-0 z-50 md:hidden">
          <motion.div className="absolute inset-0 bg-black/60" onClick={() => setOpen(false)}
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.2 }} />
          <motion.aside ref={drawerRef} id="mobile-navigation" role="dialog" aria-modal="true" aria-label="Navigation"
            onClick={event => { if ((event.target as HTMLElement).closest('a')) setOpen(false); }}
            className="absolute left-0 top-0 flex h-full w-72 flex-col overflow-y-auto bg-[#192733] p-4"
            style={{ borderRight: '1px solid #223340' }}
            initial={{ x: '-100%' }} animate={{ x: 0 }} exit={{ x: '-100%' }}
            transition={{ duration: 0.25, ease: [0.16, 1, 0.3, 1] }}>
            <div className="mb-6 flex items-center justify-between">
              <Link href="/" onClick={() => setOpen(false)} className="flex items-center gap-2">
                <Brand />
              </Link>
              <button type="button" aria-label="Close menu" onClick={() => setOpen(false)}
                className="p-1.5 text-[#B6C6D0] hover:text-white">
                <Icon name="x" size={20} />
              </button>
            </div>
            <nav className="flex flex-col gap-1">
              {NAV.map((entry) => {
                if (!entry.items) {
                  const active = isActive(entry.href!);
                  return (
                    <Link key={entry.label} href={entry.href!} onClick={() => setOpen(false)}
                      className={'rounded-md px-3 py-2.5 text-sm transition-colors ' +
                        (active ? 'bg-[#E5A17F]/10 text-[#E5A17F]' : 'text-[#B6C6D0] hover:bg-white/5 hover:text-white')}>
                      {entry.label}
                    </Link>
                  );
                }
                return (
                  <div key={entry.label} className="mt-2">
                    <button type="button" aria-expanded={mobileGroup === entry.label} aria-controls={`mobile-nav-${entry.label}`}
                      onClick={() => setMobileGroup(mobileGroup === entry.label ? null : entry.label)}
                      className="flex w-full items-center justify-between rounded-md px-3 py-2.5 text-sm text-[#B6C6D0] hover:bg-white/5">
                      {entry.label}
                      <Icon name="chevron-down" size={14} />
                    </button>
                    {mobileGroup === entry.label && <div id={`mobile-nav-${entry.label}`} className="ml-3 border-l border-[#344957] pl-2">
                    {entry.items.map((item) => {
                      const active = isActive(item.href);
                      return (
                        <Link key={item.href} href={item.href} onClick={() => setOpen(false)}
                          className={'block rounded-md px-3 py-2.5 text-sm transition-colors ' +
                            (active ? 'bg-[#E5A17F]/10 text-[#E5A17F]' : 'text-[#B6C6D0] hover:bg-white/5 hover:text-white')}>
                          {item.label}
                        </Link>
                      );
                    })}
                    </div>}
                  </div>
                );
              })}
            </nav>
            <div className="mt-6 flex flex-col gap-2">
              {user ? (
                <>
                  <div className="flex items-center gap-2 px-1 py-2">
                    <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#E5A17F] text-xs font-bold text-black">
                      {user.name.charAt(0).toUpperCase()}
                    </div>
                    <span className="text-sm text-white truncate">{user.name}</span>
                  </div>
                  <button type="button" onClick={() => { setOpen(false); signOut(); }}
                    className="rounded-lg border border-[#344957] bg-[#192733] px-3 py-2 text-xs text-[#EFF4F6]">
                    Sign Out
                  </button>
                </>
              ) : (
                <>
                  <button type="button" onClick={() => { setOpen(false); openAuth('signin'); }}
                    className="rounded-lg border border-[#344957] bg-[#192733] px-3 py-2 text-xs text-[#EFF4F6]">
                    Sign In
                  </button>
                  <button type="button" onClick={() => { setOpen(false); openAuth('signup'); }}
                    className="rounded bg-[#E5A17F] px-4 py-2 text-xs font-semibold text-black">
                    Get Started
                  </button>
                </>
              )}
            </div>
          </motion.aside>
        </div>
      )}
      </AnimatePresence>
    </header>
  );
}

export default TopNavbar;
