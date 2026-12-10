import { FRUITNERF_ATTRIBUTION as A } from "@/lib/attribution";

/** Visible CC BY 4.0 credit; required on every page that shows FruitNeRF photographs. */
export function FruitNerfAttribution({ className = "" }: { className?: string }) {
  return (
    <p className={`text-xs text-muted-foreground ${className}`} data-testid="attribution">
      Photos: {A.authors} —{" "}
      <a href={A.url} className="underline underline-offset-2" rel="noreferrer">
        {A.work}
      </a>
      , licensed under{" "}
      <a href={A.licenseUrl} className="underline underline-offset-2" rel="noreferrer">
        {A.license}
      </a>
      . {A.changes}
    </p>
  );
}
