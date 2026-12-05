// Server-rendered, real text that sits above any AuthGuard boundary on the
// product routes — so crawlers, link-preview bots, and the initial HTML
// always have real page-specific content, even on the pages that still show
// a sign-in wall (compare, labs, extract-code, the paper workspace).
export function PageSummary({
  eyebrow,
  title,
  description,
}: {
  eyebrow?: string;
  title: string;
  description: string;
}) {
  return (
    <div className="border-b border-[#383530] bg-[#211F1C] px-8 py-10">
      {eyebrow && (
        <div className="mb-2 text-[11px] font-bold uppercase tracking-wider text-[#B3AEA8]">{eyebrow}</div>
      )}
      <h1 className="text-[26px] font-bold text-white">{title}</h1>
      <p className="mt-2 max-w-2xl text-[14px] leading-relaxed text-[#B3AEA8]">{description}</p>
    </div>
  );
}

export default PageSummary;
