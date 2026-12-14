import { publicOrigin } from "@/lib/public-origin";
import type { Metadata, Viewport } from "next";
import { Archivo, JetBrains_Mono } from "next/font/google";
import type { ReactNode } from "react";

import { Providers } from "@/components/providers";

import "./globals.css";

// One family, used across its width axis: wide for display (film-box lettering), normal for reading,
// condensed for frame numbers and captions. Mono is kept for code only.
const archivo = Archivo({ subsets: ["latin"], axes: ["wdth"], variable: "--font-archivo", display: "swap" });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-jetbrains", display: "swap" });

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
