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
    <div className="border-b border-[#45413A] bg-[#211F1C] px-4 py-5 sm:px-8 sm:py-6">
      {eyebrow && (
        <div className="mb-2 text-xs font-bold uppercase tracking-wider text-[#BDB7AE]">{eyebrow}</div>
      )}
      <h1 className="text-[28px] md:text-[32px] font-semibold tracking-tight text-white">{title}</h1>
      <p className="mt-2 max-w-2xl text-[14px] leading-relaxed text-[#BDB7AE]">{description}</p>
    </div>
  );
}

export default PageSummary;
