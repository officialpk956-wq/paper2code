export default function Brand() {
  return (
    <span className="inline-flex items-center gap-2 whitespace-nowrap text-lg font-bold tracking-tight text-white">
      <svg
        width="27"
        height="27"
        viewBox="0 0 32 32"
        fill="none"
        stroke="var(--brand)"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M5 18V4h14l8 8v6M19 4v8h8M11 19l-6 6 6 5m10-11 6 6-6 5M18 19l-4 11" />
      </svg>
      <span>
        paper<span className="text-brand">2</span>code
      </span>
    </span>
  );
}
