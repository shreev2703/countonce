"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

export function NavLink({ href, match, children }: { href: string; match: string[]; children: ReactNode }) {
  const path = usePathname() ?? "";
  const active = match.some((m) => path === m || path.startsWith(`${m}/`));
  return (
    <Link href={href} aria-current={active ? "page" : undefined} className="nav-link shrink-0 whitespace-nowrap">
      {children}
    </Link>
  );
}
