// Draws each banner of this folder at each size, through this PC's Edge or Chrome, headless (app/tests/browser.mjs),
// into the folder above as STYLE-WIDTHxHEIGHT.png, the fonts loaded first.
//
//   node assets/banners/keyhole/src/render.mjs
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { open } from "../../../../app/tests/browser.mjs";

const here = path.dirname(fileURLToPath(import.meta.url)), out = path.dirname(here);
const STYLES = ["tiers"], SIZES = [[1280, 640], [1280, 320]];
const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-banner-"));
const page = await open("about:blank", home, { width: 1280, height: 640 });
try {
    for (const style of STYLES) for (const [width, height] of SIZES) {
        await page.resize(width, height);
        await page.send("Page.navigate", { url: pathToFileURL(path.join(here, style + ".html")).href });
        await page.until(`document.readyState === "complete" && document.fonts.status === "loaded" && innerWidth === ${width} && innerHeight === ${height}`, `${style} at ${width}x${height}`);
        await new Promise(resolve => setTimeout(resolve, 250));
        const shot = await page.send("Page.captureScreenshot", { format: "png", clip: { x: 0, y: 0, width, height, scale: 1 } });
        const file = path.join(out, `${style}-${width}x${height}.png`);
        fs.writeFileSync(file, Buffer.from(shot.data, "base64"));
        console.log(file);
    }
} finally {
    page.close();
    await page.exited;
    fs.rmSync(home, { recursive: true, force: true });
}
process.exit(0);
