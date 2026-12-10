import { publicOrigin } from "@/lib/public-origin";
import type { Metadata } from "next";
import localFont from "next/font/local";
import type { ReactNode } from "react";

import { Providers } from "@/components/providers";

import "./globals.css";

const geist = localFont({ src: "./fonts/geist.woff2", variable: "--font-geist", display: "swap", weight: "100 900" });
const bricolage = localFont({
  src: "./fonts/bricolage.woff2",
  variable: "--font-bricolage",
  display: "swap",
  weight: "200 800",
});

export const metadata: Metadata = {
  metadataBase: new URL(publicOrigin()),
  title: "CountOnce: count things from a few photos",
  description:
    "Take a few photos of anything. CountOnce works out which ones show the same object, so each thing is counted once.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${geist.variable} ${bricolage.variable}`}>
      <body>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
