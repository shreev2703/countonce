import type { ReactNode } from "react";

import { CODE_ON_REQUEST, repoLink, repoPublic } from "@/lib/site";

/**
 * A link into the CountOnce repository that never dead-ends. While the repository is private
 * (NEXT_PUBLIC_REPO_PUBLIC is not "true") it renders no link: a standalone link becomes the words
 * "Code available on request"; an `inline` one (a file named in a sentence) keeps its text and adds
 * "(code available on request)". Hook-free, so server and client components can both use it.
 */
export function RepoLink({
  path = "",
  gitRef,
  className,
  children,
  inline = false,
  external = false,
}: {
  path?: string;
  gitRef?: string;
  className?: string;
  children: ReactNode;
  inline?: boolean;
  external?: boolean;
}) {
  if (!repoPublic()) {
    return inline ? (
      <span data-repo-private="inline">
        {children} <span className="text-ink-2">(code available on request)</span>
      </span>
    ) : (
      <span data-repo-private="link" className={className}>
        {CODE_ON_REQUEST}
      </span>
    );
  }
  return (
    <a href={repoLink(path, gitRef)} className={className} {...(external ? { target: "_blank", rel: "noopener noreferrer" } : {})}>
      {children}
    </a>
  );
}
