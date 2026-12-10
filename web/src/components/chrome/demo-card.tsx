import Link from "next/link";

import type { DemoCard } from "@/lib/demo-index";

export function DemoSceneCard({ scene }: { scene: DemoCard }) {
  const img = scene.poster ?? scene.thumb;
  return (
    <article className="surface group relative flex h-full flex-col overflow-hidden rounded-[22px]">
      {img ? (
        // eslint-disable-next-line @next/next/no-img-element -- small static image
        <img
          src={img}
          alt={`The ${scene.label}, ${scene.poster ? "as seen in the 3D viewer" : "photo 1"}`}
          loading="lazy"
          decoding="async"
          className="aspect-[3/2] w-full bg-[#f3f5fa] object-cover transition-transform duration-500 group-hover:scale-[1.02]"
        />
      ) : null}
      <div className="flex flex-1 flex-col gap-3 p-5">
        <div>
          <h3 className="font-display text-lg font-semibold first-letter:uppercase">
            <Link href={`/demo/${scene.id}`} className="after:absolute after:inset-0">
              {scene.synthetic ? `${scene.label}` : scene.label}
            </Link>
          </h3>
          <p data-testid="scene-kind" className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {scene.synthetic ? "Synthetic" : "Real"}
          </p>
          <p className="text-sm text-muted-foreground">
            Counting &ldquo;{scene.prompt}&rdquo; from {scene.nFrames} photos
          </p>
        </div>
        <p className="tabular mt-auto text-sm">
          <span className="font-display text-3xl font-semibold text-cobalt">{scene.count}</span> predicted
          {scene.gtCount !== null ? (
            <span className="text-muted-foreground">
              , {scene.synthetic ? "true count" : "hand count"} {scene.gtCount}
            </span>
          ) : (
            <span className="text-muted-foreground">, no hand count</span>
          )}
        </p>
        {scene.synthetic ? <p className="text-xs text-muted-foreground">Synthetic test scene, not a real-world capture.</p> : null}
      </div>
    </article>
  );
}
