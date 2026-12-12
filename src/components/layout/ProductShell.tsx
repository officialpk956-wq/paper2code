"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { Icon, type IconName } from "@/components/ui/Icon";
const groups: {
  label: string;
  links: { label: string; href: string; icon: IconName }[];
}[] = [
  {label:"Learn",links:[{label:"Learning paths",href:"/learn",icon:"book"},{label:"Interactive labs",href:"/labs",icon:"lab"}]},
  {label:"Practice",links:[{label:"Coding Dojo",href:"/dojo",icon:"code"}]},
  {label:"Research",links:[{label:"Research papers",href:"/papers",icon:"doc"},{label:"Extract code",href:"/extract-code",icon:"upload"}]},
  {label:"Build",links:[{label:"Architectures",href:"/architectures",icon:"layers"},{label:"System design",href:"/system-design",icon:"network"},{label:"Model visualizer",href:"/model-viz",icon:"search"}]},
  {label:"Personal",links:[{label:"Home",href:"/",icon:"home"},{label:"My workspace",href:"/papers?tab=workspace",icon:"folder"}]},
];
export default function ProductShell({
  children,
}: {
  children: React.ReactNode;
}) {
  const path = usePathname();
  const [normalCollapsed, setNormalCollapsed] = useState(false);
  const [studioExpanded, setStudioExpanded] = useState(false);
  const isStudio = path === "/system-design";
  const collapsed = isStudio ? !studioExpanded : normalCollapsed;
  const toggleSidebar = () => isStudio ? setStudioExpanded(v => !v) : setNormalCollapsed(v => !v);
  return (
    <div className={`p2c-shell ${path.startsWith('/dojo/') ? 'focus-workspace' : ''}`}>
      <aside className={`p2c-sidebar ${collapsed ? "p2c-sidebar-small" : ""}`}>
        <button
          type="button"
          className="p2c-button p2c-button-ghost mb-4"
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          aria-expanded={!collapsed}
          onClick={toggleSidebar}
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
