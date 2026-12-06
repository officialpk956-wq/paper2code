import { Icon } from '@/components/ui/Icon';
import { PAPER_STEPS, paperStepIndex } from '@/lib/paper-processing';

export function PaperProcessingProgress({ stage }: { stage: string }) {
  const current = paperStepIndex(stage);
  return (
    <div>
      <p role="status" className="mt-2 text-sm text-[#DC9674]">
        {stage === 'uploading' ? 'Uploading PDF…' : current < 0 ? 'Waiting for a processing worker…' :
          current === PAPER_STEPS.length ? 'Workspace ready' : PAPER_STEPS[current].label}
      </p>
      <ol aria-label="Paper processing steps" className="mt-5 space-y-3">
        {PAPER_STEPS.map((step, index) => {
          const done = index < current;
          const active = index === current;
          return (
            <li key={step.key} aria-current={active ? 'step' : undefined} className="flex items-center gap-3 text-sm">
              <span className={'flex h-6 w-6 shrink-0 items-center justify-center rounded-full border text-xs ' +
                (done ? 'border-[#7DB37D]/40 text-[#7DB37D]' : active ? 'border-[#DC9674] text-[#DC9674]' : 'border-[#45413A] text-[#BDB7AE]')}>
                {done ? <Icon name="check" size={14} /> : index + 1}
              </span>
              <span className={active ? 'text-white' : 'text-[#BDB7AE]'}>{step.label}</span>
              <span className="ml-auto text-xs text-[#8D877C]">{done ? 'Done' : active ? 'In progress' : 'Waiting'}</span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
