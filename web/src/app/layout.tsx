import { publicOrigin } from "@/lib/public-origin";
import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import type { ReactNode } from "react";

import { Providers } from "@/components/providers";

import "./globals.css";

// One family, used across its width axis: wide for display (film-box lettering), normal for reading,
// condensed for frame numbers and captions. Mono is kept for code only. Both are self-hosted variable
// woff2 files (src/app/fonts/README.md), so builds work offline and behind proxies.
const archivo = localFont({
  src: "./fonts/archivo-latin-wdth-normal.woff2",
  variable: "--font-archivo",
  display: "swap",
  weight: "100 900",
  declarations: [{ prop: "font-stretch", value: "62% 125%" }],
});
const mono = localFont({
  src: "./fonts/jetbrains-mono-latin-wght-normal.woff2",
  variable: "--font-jetbrains",
  display: "swap",
  weight: "100 800",
});

export const metadata: Metadata = {
  metadataBase: new URL(publicOrigin()),
  title: "CountOnce: count things from a few photos",
  description:
    "Take a few photos of anything. CountOnce tries to work out which ones show the same object so each thing is counted once. A research prototype: it is not yet accurate on real photos.",
};

export const viewport: Viewport = {
  themeColor: "#05070D",
  colorScheme: "light",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${archivo.variable} ${mono.variable}`}>
      <body>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
