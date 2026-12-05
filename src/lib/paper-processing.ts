export const PAPER_STEPS = [
  { key: 'parsing', label: 'Read PDF' },
  { key: 'analyzing', label: 'Extract structure' },
  { key: 'diagram', label: 'Build architecture' },
  { key: 'generating', label: 'Generate and check code' },
  { key: 'saving', label: 'Prepare workspace' },
] as const;

export function paperStepIndex(stage: string): number {
  if (stage === 'complete') return PAPER_STEPS.length;
  const aliases: Record<string, string> = {
    extracting: 'parsing', extracting_structure: 'analyzing',
    generating_diagram: 'diagram', generating_code: 'generating',
  };
  return PAPER_STEPS.findIndex(step => step.key === (aliases[stage] ?? stage));
}

export function paperFailure(message: string) {
  if (/scanned|image.only|extract.*text|parse.*pdf|pdf.*pars|corrupt|empty.*pdf|invalid pdf|password.protected|encrypted/i.test(message)) {
    return {
      title: "We couldn't read this PDF",
      advice: 'Try a PDF with selectable text. If it is scanned, run OCR first; if it is password-protected, unlock it before uploading. Download a fresh copy if the file is damaged.',
    };
  }
  if (/no architecture|low.confidence|needs.review/i.test(message)) {
    return {
      title: "We couldn't confidently identify the architecture",
      advice: 'Try the full paper, including its methods, diagrams and appendix. Some papers do not describe a neural architecture that we can reconstruct.',
    };
  }
  return {
    title: 'Paper processing interrupted',
    advice: 'Your upload did not finish. Check your connection and retry, or choose a different PDF. If it keeps failing, the processing service may be unavailable.',
  };
}
