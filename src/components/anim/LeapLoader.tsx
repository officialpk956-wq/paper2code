import { Icon } from '@/components/ui/Icon';

/**
 * Route/data loading indicator: a document leaps across a water line, with a
 * splash at take-off and landing. Pure CSS (see `.p2c-leap-*` in globals.css);
 * under reduced motion it renders as a still glyph.
 */
export function LeapLoader({ label = 'Loading' }: { label?: string }) {
  return (
    <div role="status" aria-label={label} className="flex flex-col items-center gap-3">
      <div className="p2c-leap" aria-hidden>
        <span className="p2c-leap-splash p2c-leap-splash-out" />
        <span className="p2c-leap-splash p2c-leap-splash-in" />
        <div className="p2c-leap-x">
          <div className="p2c-leap-body">
            <div className="p2c-leap-spin">
              <Icon name="doc" size={24} className="text-[#DC9674]" />
            </div>
          </div>
        </div>
      </div>
      <span className="text-xs text-[#8E877D] [font-family:var(--font-mono,monospace)]">{label}…</span>
    </div>
  );
}
