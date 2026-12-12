/** Puts an HTML comment naming the committed file(s) behind the numbers next to it (honesty rule 1). */
export function Cite({ files }: { files: string }) {
  return <span hidden dangerouslySetInnerHTML={{ __html: `<!-- source: ${files} -->` }} />;
}
