"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { Icon, type IconName } from "@/components/ui/Icon";
const groups: {
  label: string;
  links: { label: string; href: string; icon: IconName }[];
}[] = [
  {
    label: "Explore",
    links: [
      { label: "Home", href: "/", icon: "home" },
      { label: "Research papers", href: "/papers", icon: "doc" },
      { label: "Architectures", href: "/architectures", icon: "layers" },
      { label: "Learning paths", href: "/learn", icon: "book" },
    ],
  },
  {
    label: "Build",
    links: [
      { label: "Coding Dojo", href: "/dojo", icon: "code" },
      { label: "System design", href: "/system-design", icon: "network" },
      { label: "Interactive labs", href: "/labs", icon: "lab" },
      { label: "Model visualizer", href: "/model-viz", icon: "search" },
      { label: "Extract code", href: "/extract-code", icon: "upload" },
    ],
  },
  {
    label: "Personal",
    links: [
      { label: "My workspace", href: "/papers?tab=workspace", icon: "folder" },
    ],
  },
];
export default function ProductShell({
  children,
}: {
  children: React.ReactNode;
}) {
  const path = usePathname();
  const [collapsed, setCollapsed] = useState(false);
  return (
    <div className="p2c-shell">
      <aside className={`p2c-sidebar ${collapsed ? "p2c-sidebar-small" : ""}`}>
        <button
          type="button"
          className="p2c-button p2c-button-ghost mb-4"
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          aria-expanded={!collapsed}
          onClick={() => setCollapsed((v) => !v)}
        >
          <Icon name="menu" />
          {!collapsed && "Navigation"}
        </button>
        <nav aria-label="Product navigation">
          {groups.map((g) => (
            <div key={g.label} className="mb-5">
              <p className="p2c-sidebar-label">{g.label}</p>
              {g.links.map((l) => {
                const active =
                  l.href !== "/" &&
                  !l.href.includes("?") &&
                  (path === l.href || path.startsWith(l.href + "/"));
                return (
                  <Link
                    key={l.href}
                    href={l.href}
                    title={l.label}
                    aria-label={l.label}
                    aria-current={active ? "page" : undefined}
                    className={`p2c-side-link ${active ? "p2c-side-active" : ""}`}
                  >
                    <Icon name={l.icon} size={17} />
                    <span>{l.label}</span>
                  </Link>
                );
              })}
            </div>
          ))}
        </nav>
      </aside>
      <div className="p2c-main">{children}</div>
    </div>
  );
}
