'use client';

import { motion, useScroll, useSpring } from 'framer-motion';

interface Props {
  className?: string;
  /** Bar color. */
  color?: string;
}

export function ScrollProgressBar({ className, color = '#D4825E' }: Props) {
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, { stiffness: 140, damping: 20, mass: 0.3 });

  return (
    <motion.div
      className={className}
      style={{
        scaleX,
        transformOrigin: '0% 50%',
        position: 'fixed',
        top: 0,
        left: 0,
        right: 0,
        height: 2,
        zIndex: 60,
        background: color,
        pointerEvents: 'none',
      }}
      aria-hidden
    />
  );
}
