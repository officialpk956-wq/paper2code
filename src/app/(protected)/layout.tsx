import ProductShell from "@/components/layout/ProductShell";
// AuthGuard remains per-page to retain server-rendered summaries and public content.
export default function ProtectedLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return <ProductShell>{children}</ProductShell>;
}
