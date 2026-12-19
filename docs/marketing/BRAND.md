# Keyhole / visual identity

The clipped corners make the emblem a memory tile. Its opening is negative space. In the banner the same cut passes through a stack of tiles: the orange face represents fast memory, the outlines the capacity behind it. The number of planes is illustrative, not a memory ratio.

## Color

| Role | Dark | Light |
| --- | --- | --- |
| Canvas | `#101516` | `#F4F5F1` |
| Surface | `#192122` | `#FFFFFF` |
| Primary ink | `#F5F6EF` | `#141919` |
| Secondary ink | `#B0BDBB` | `#455454` |
| Rules | `#364243` | `#C5CFCA` |
| Active tier | `#FF7846` | `#BA390A` |

Use `#829794` for comparison bars on charcoal. Orange marks one path or result. Label the value as well as coloring it. Never put white type over the bright orange.

## Type and spacing

- Display and prose: Adwaita Sans, Cantarell, sans-serif. Use 740 for the wordmark, 660 for headings and 460 for prose. Wordmark tracking is −0.055 em. Keep the supplied lockup intact.
- Data and commands: Hack, DejaVu Sans Mono, monospace at 400. On a 1200-unit canvas use 38–42 for headings, 24–29 for body and 20–23 for notes. SVG lettering is outlined, so a reader needs no local fonts. Keep accessible descriptions beside graphics.
- Use an 8-unit grid with 4-unit optical adjustments. Allow 40 units around diagrams, 16 between tiles and 24 inside nodes. Use 2-unit rules, 8-unit corner radii and no shadows. Keep one quarter of the mark width clear on all sides when placing it. Minimum emblem 24 px; horizontal lockup 144 px.

## Files and placement

- `../assets/brand/`: use the dark variant on dark backgrounds, light on pale backgrounds and monochrome for one-ink print. Use `icon-512.png` for circular crops. Never stretch or fill the opening. The release badge is static: update it with the release link, independently of benchmark dates.
- `../assets/`: use a dark media source with light fallback for the hero and architecture. The other panels have opaque backgrounds. Use SVG on GitHub and the double-resolution benchmark PNGs where vectors are unsupported.
- `social-preview-1280x640.png`: repository social preview. Upload manually after approval. `launch-hero.png`: X announcement. `launch-benchmark.png`: r/LocalLLaMA, with a link to both runs. `launch-architecture.png`: Discord explainer. Keep the source lines and avoid automatic square cropping.

## Motion

Use the animated architecture pair for the README and the original diagrams for slides. The 6-second layer cycle, 4-second draft batch and 8-second conversation switch illustrate independent operations, not hardware timings. The chart animates relative speed for the December 11 comparison; the December 18 replay alternates actual run averages every 14 seconds. Each segment represents 50 tokens. Loading is compressed, not measured.

Keep SVGs self-contained. Use only CSS keyframes, local path references and outlined labels. Keep `../assets/still/` in sync: the outer picture selects these copies for reduced motion even if the browser ignores the media query inside the SVG. The replay counter estimates progress in ten-token steps from the measured means. Verify through an image element in both themes and with reduced motion enabled.

## Evidence policy

The runtime is a designed summary, not raw stdout. Run 1 used 6,471 of 10,240 experts in VRAM; the remaining 3,769 fit RAM. The two code replies ran at 274.42 and 274.19 tok/s. Do not republish either number as a universal chat rate. When changing measurements, update the image, alt text, launch card and caption together. Keep version, workload, context, selection rule, model, quantization, hardware and date attached.

[Run log](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/results/vs-llamacpp.md) · [Placement](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/results/now.md) · [Architecture](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/docs/architecture.md)
