"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

export function NavLink({ href, match, children }: { href: string; match: string[]; children: ReactNode }) {
  const path = usePathname() ?? "";
  const active = match.some((m) => path === m || path.startsWith(`${m}/`));
  return (
    <Link
      href={href}
      aria-current={active ? "page" : undefined}
      className={cn(
        "rounded-full px-3 py-1.5 font-medium text-muted-foreground transition-colors hover:text-foreground",
        active && "bg-muted text-foreground",
      )}
    >
      {children}
    </Link>
  );
}
