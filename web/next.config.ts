import type { NextConfig } from "next";

const config: NextConfig = {
  reactStrictMode: true,
  // three.js ships ESM that Next must transpile for the 3D viewer.
  transpilePackages: ["three"],
  // The benchmark page was folded into /research.
  redirects() {
    return [{ source: "/benchmark", destination: "/research#benchmarks", permanent: true }];
  },
};

export default config;
