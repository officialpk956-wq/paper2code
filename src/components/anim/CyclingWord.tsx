'use client';

import { AnimatePresence, motion } from 'framer-motion';
import { useEffect, useState } from 'react';
import { usePrefersReducedMotion } from './usePrefersReducedMotion';

interface Props {
  words: string[];
  interval?: number;
  className?: string;
  /** Text color of the rotating word. */
  color?: string;
}

export function CyclingWord({ words, interval = 3500, className, color = '#D4825E' }: Props) {
  const [i, setI] = useState(0);
  const reduced = usePrefersReducedMotion();

  useEffect(() => {
    if (reduced) return;
    const id = window.setInterval(() => setI((v) => (v + 1) % words.length), interval);
    return () => window.clearInterval(id);
  }, [words.length, interval, reduced]);

  const word = words[i];

  if (reduced) {
    return (
      <span className={className} style={{ color }}>
        {word}
      </span>
    );
  }

  return (
    <span className={className} style={{ position: 'relative', display: 'inline-block' }}>
      <span style={{ visibility: 'hidden', whiteSpace: 'nowrap' }} aria-hidden>
        {words.reduce((a, b) => (a.length >= b.length ? a : b))}
      </span>
      <span style={{ position: 'absolute', inset: 0, display: 'inline-flex', alignItems: 'center', whiteSpace: 'nowrap' }}>
        {/* popLayout: the outgoing word slides up while the next slides in, with no blank gap. */}
        <AnimatePresence mode="popLayout" initial={false}>
          <motion.span
            key={word}
            initial={{ opacity: 0, y: '60%' }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: '-60%' }}
            transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
            style={{ display: 'inline-block', color }}
          >
            {word}
          </motion.span>
        </AnimatePresence>
      </span>
    </span>
  );
}
