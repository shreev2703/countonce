#!/usr/bin/env bash
# The light phone sequence for the hero film: every 2nd frame of the mobile sequence (5 fps, 60
# frames), 640x576, as AVIF with a WebP fallback. Phones under 640 px wide load this set, and only
# after the visitor first scrolls or touches the page (see cinema-hero.tsx).
#
#   bash web/scripts/extract-hero-lite.sh [path/to/hero.mp4]
#
# Same crop, lift and timing as extract-hero-frames.sh: lite frame j is mobile frame 2j, so the
# reticle track (hud.json, indexed by mobile frame) lines up with stride 2. CPU encoders only.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../public/hero"
SRC="${1:-$OUT/hero.mp4}"
DEST="$OUT/frames-mobile-lite"

command -v ffmpeg >/dev/null || { echo "ffmpeg not found" >&2; exit 1; }
[ -f "$SRC" ] || { echo "missing $SRC" >&2; exit 1; }

LIFT="lutrgb=r='5+val*250/255':g='7+val*248/255':b='13+val*242/255'"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "lite frames (png)"
ffmpeg -v error -y -i "$SRC" \
  -vf "fps=10,select='not(mod(n\,2))',crop=1200:1080:360:0,$LIFT,scale=640:576:flags=lanczos" \
  -fps_mode passthrough -start_number 0 "$TMP/frame_%04d.png"

rm -rf "$DEST"
mkdir -p "$DEST"
echo "lite frames (avif + webp)"
for png in "$TMP"/frame_*.png; do
  name="$(basename "$png" .png)"
  ffmpeg -v error -y -i "$png" -c:v libaom-av1 -still-picture 1 -crf 40 -cpu-used 4 -pix_fmt yuv420p "$DEST/$name.avif"
  ffmpeg -v error -y -i "$png" -c:v libwebp -quality 62 -compression_level 6 "$DEST/$name.webp"
done

N=$(find "$DEST" -name 'frame_*.avif' | wc -l)
echo "$N lite frames; avif $(du -ch "$DEST"/*.avif | tail -1 | cut -f1), webp $(du -ch "$DEST"/*.webp | tail -1 | cut -f1)"
