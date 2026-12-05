// Keyhole.exe's icon, made from the page's own (app/web/icon.svg): drawn by this PC's Edge or Chrome, headless, at each
// size Windows asks for, and packed into one .ico (each size a PNG in it, as Windows takes them since Vista).
//
//   node app/release/icon.mjs      writes app/native/icons/keyhole.ico (Keyhole.exe's icon and its window's)
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { APP } from "../common.mjs";
import { open } from "../tests/browser.mjs";

const SIZES = [16, 20, 24, 32, 40, 48, 64, 128, 256];
const svg = fs.readFileSync(path.join(APP, "web", "icon.svg")).toString("base64");
const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-icon-"));
const page = await open("about:blank", home, { width: 256, height: 256 });
const pictures = [];
try {
    await page.send("Emulation.setDefaultBackgroundColorOverride", { color: { r: 0, g: 0, b: 0, a: 0 } }); // a ground that is not there
    for (const size of SIZES) {
        await page.resize(size, size);
        await page.send("Page.navigate", { url: `data:text/html,<body style="margin:0"><img src="data:image/svg+xml;base64,${svg}" width="${size}" height="${size}">` });
        await page.until(`document.images[0]?.complete && document.images[0].naturalWidth > 0`, "the icon drawn");
        const shot = await page.send("Page.captureScreenshot", { format: "png", clip: { x: 0, y: 0, width: size, height: size, scale: 1 } });
        pictures.push([size, Buffer.from(shot.data, "base64")]);
    }
} finally {
    page.close();
    await page.exited;
    fs.rmSync(home, { recursive: true, force: true });
}
// The .ico: a header, an entry a size, then the pictures.
const head = Buffer.alloc(6 + 16 * pictures.length);
head.writeUInt16LE(0, 0);
head.writeUInt16LE(1, 2); // an icon
head.writeUInt16LE(pictures.length, 4);
let offset = head.length;
pictures.forEach(([size, png], i) => {
    const at = 6 + 16 * i;
    head.writeUInt8(size >= 256 ? 0 : size, at);
    head.writeUInt8(size >= 256 ? 0 : size, at + 1);
    head.writeUInt16LE(1, at + 4); // planes
    head.writeUInt16LE(32, at + 6); // bits a pixel
    head.writeUInt32LE(png.length, at + 8);
    head.writeUInt32LE(offset, at + 12);
    offset += png.length;
});
const out = path.join(APP, "native", "icons", "keyhole.ico");
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, Buffer.concat([head, ...pictures.map(([, png]) => png)]));
console.log(`${out}: ${pictures.length} sizes, ${fs.statSync(out).size} bytes`);
process.exit(0);
