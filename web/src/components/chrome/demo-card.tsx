import Image from "next/image";
import Link from "next/link";

import type { DemoCard } from "@/lib/demo-index";

/** `eager` for the cards in the first row, which are the gallery's largest paint. */
export function DemoSceneCard({ scene, wide = false, eager = false }: { scene: DemoCard; wide?: boolean; eager?: boolean }) {
  const img = scene.poster ?? scene.thumb;
  return (
    <article className={`surface group relative flex h-full flex-col overflow-hidden rounded-[22px] transition-colors hover:border-hairline-strong ${wide ? "md:flex-row" : ""}`}>
      {img ? (
        <div className={`relative aspect-[3/2] w-full overflow-hidden bg-ground ${wide ? "md:w-1/3" : ""}`}>
          <Image
            src={img}
            alt={`The ${scene.label}, ${scene.poster ? "as seen in the 3D viewer" : "photo 1"}`}
            fill
            loading={eager ? "eager" : undefined}
            sizes="(min-width: 1024px) 25vw, (min-width: 640px) 50vw, 100vw"
            className="object-cover transition-transform duration-700 ease-out group-hover:scale-[1.03]"
          />
        </div>
      ) : null}
      <div className="flex flex-1 flex-col gap-3 p-5">
        <div>
          <h3 className="font-display text-lg font-semibold first-letter:uppercase">
            <Link href={`/demo/${scene.id}`} className="after:absolute after:inset-0">
              {scene.synthetic ? `${scene.label}` : scene.label}
            </Link>
          </h3>
          <p data-testid="scene-kind" className="eyebrow mb-1.5 !text-[0.6875rem]">
            {scene.synthetic ? "Synthetic" : "Real"} · {scene.domain}
          </p>
          <p className="text-sm text-muted-foreground">
            Counting &ldquo;{scene.prompt}&rdquo; from {scene.nFrames} photos
          </p>
        </div>
        <p className="mt-auto text-sm">
          <span className="tabular text-3xl font-medium text-optic">{scene.count}</span> CountOnce
          {scene.gtCount !== null ? (
            <span className="text-muted-foreground">
              , {scene.synthetic ? "true count" : "hand count"} <span className="tabular">{scene.gtCount}</span>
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
