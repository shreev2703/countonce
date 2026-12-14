#!/usr/bin/env bash
# Turns the hero film (web/public/hero/hero.mp4, not committed) into the
# scroll-scrubbed WebP sequences the landing page draws on a <canvas>.
#
#   bash web/scripts/extract-hero-frames.sh [path/to/hero.mp4]
#
# Outputs, all under web/public/hero/:
#   poster.webp               frame 0 at 1600w, painted before any script runs
#   poster-mobile.webp        the same frame, centre 10:9 crop
#   frames-desktop/frame_NNNN.webp   ~145 frames (12 fps), 1600x900
#   frames-mobile/frame_NNNN.webp    ~121 frames (10 fps), centre 10:9 crop, 800x720
#   hero-manifest.json        counts, sizes and the ground colour the page uses
#
# The film is one continuous 12 s studio orbit (no cuts: checked with ffmpeg's scene score), so the
# whole clip is used. Its studio black is pure rgb(0,0,0); the lutrgb lift maps it to the page
# ground #05070D (5,7,13) so the full-bleed canvas has no visible rectangle.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../public/hero"
SRC="${1:-$OUT/hero.mp4}"

command -v ffmpeg >/dev/null || { echo "ffmpeg not found" >&2; exit 1; }
[ -f "$SRC" ] || { echo "missing $SRC" >&2; exit 1; }

LIFT="lutrgb=r='5+val*250/255':g='7+val*248/255':b='13+val*242/255'"
DESKTOP_FPS=12
MOBILE_FPS=10

rm -rf "$OUT/frames-desktop" "$OUT/frames-mobile"
mkdir -p "$OUT/frames-desktop" "$OUT/frames-mobile"

echo "poster"
ffmpeg -v error -y -i "$SRC" -frames:v 1 \
  -vf "$LIFT,scale=1600:900:flags=lanczos" \
  -c:v libwebp -quality 86 -compression_level 6 "$OUT/poster.webp"
ffmpeg -v error -y -i "$SRC" -frames:v 1 \
  -vf "crop=1200:1080:360:0,$LIFT,scale=800:720:flags=lanczos" \
  -c:v libwebp -quality 84 -compression_level 6 "$OUT/poster-mobile.webp"

echo "desktop frames"
ffmpeg -v error -y -i "$SRC" \
  -vf "fps=$DESKTOP_FPS,$LIFT,scale=1600:900:flags=lanczos" \
  -c:v libwebp -quality 80 -compression_level 6 -start_number 0 \
  "$OUT/frames-desktop/frame_%04d.webp"

echo "mobile frames"
ffmpeg -v error -y -i "$SRC" \
  -vf "fps=$MOBILE_FPS,crop=1200:1080:360:0,$LIFT,scale=800:720:flags=lanczos" \
  -c:v libwebp -quality 74 -compression_level 6 -start_number 0 \
  "$OUT/frames-mobile/frame_%04d.webp"

ND=$(find "$OUT/frames-desktop" -name 'frame_*.webp' | wc -l)
NM=$(find "$OUT/frames-mobile" -name 'frame_*.webp' | wc -l)
DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$SRC")

cat > "$OUT/hero-manifest.json" <<JSON
{
  "source": { "width": 1920, "height": 1080, "fps": 24, "duration": $DUR, "segment": [0, $DUR] },
  "ground": "#05070D",
  "poster": { "src": "/hero/poster.webp", "width": 1600, "height": 900 },
  "posterMobile": { "src": "/hero/poster-mobile.webp", "width": 800, "height": 720 },
  "desktop": {
    "pattern": "/hero/frames-desktop/frame_{i}.webp",
    "count": $ND,
    "width": 1600,
    "height": 900,
    "aspect": 1.7778,
    "fps": $DESKTOP_FPS
  },
  "mobile": {
    "pattern": "/hero/frames-mobile/frame_{i}.webp",
    "count": $NM,
    "width": 800,
    "height": 720,
    "aspect": 1.1111,
    "fps": $MOBILE_FPS,
    "crop": { "x": 360, "y": 0, "width": 1200, "height": 1080 }
  }
}
JSON

du -sh "$OUT/frames-desktop" "$OUT/frames-mobile" "$OUT/poster.webp"
echo "desktop=$ND mobile=$NM"
