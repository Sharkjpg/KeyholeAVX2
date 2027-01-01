// A terminal's screen as a page with its picture (app/tests/tui.mjs --pictures): cells of one size, the frames, blocks and dots drawn as a terminal draws them, the letters in a terminal's font.
import { look } from "../tui/theme.mjs";
import { pad, signs } from "../tui/text.mjs";

/** The page of a screen: its `lines` (tui/text.mjs), `width` columns wide. */
export function page(lines, width) {
    const cells = [];
    lines.forEach((line, y) => { let x = 0; for (const [words, style] of pad(line, width)) { const { words: fg, ground, signs: set } = look(style); for (const [sign, n] of signs(words)) { if (n) cells.push([x, y, n, sign, fg, ground, set.includes("bold") ? 1 : 0]); x += n; } } });
    return `<!doctype html><meta charset="utf-8"><style>html,body{margin:0;background:#07090c}canvas{display:block}</style><canvas id="c"></canvas><script>(${draw})(${JSON.stringify(cells)}, ${width}, ${lines.length})</script>`;
}
/** In the page: each cell [column, line, columns it takes, sign, colour, ground, bold]. */
function draw(cells, W, H) {
    const CW = 10, CH = 21, PAD = 10, S = 2, cv = document.getElementById("c"), g = cv.getContext("2d");
    cv.width = (W * CW + 2 * PAD) * S; cv.height = (H * CH + 2 * PAD) * S; cv.style.width = `${cv.width / S}px`;
    function paint() {
        g.setTransform(S, 0, 0, S, 0, 0); g.fillStyle = "#0b0e13"; g.fillRect(0, 0, cv.width, cv.height); g.translate(PAD, PAD);
        for (const [x, y, n, , , ground] of cells) if (ground !== "#0b0e13") { g.fillStyle = ground; g.fillRect(x * CW, y * CH, n * CW + 0.5, CH + 0.5); }
        for (const [x, y, n, sign, fg, , bold] of cells) if (sign !== " ") glyph(sign, x * CW, y * CH, n * CW, fg, bold);
    }
    function glyph(sign, x, y, w, fg, bold) {
        const code = sign.codePointAt(0), mx = x + CW / 2, my = y + CH / 2, r = 5;
        g.fillStyle = g.strokeStyle = fg; g.lineWidth = 1.5;
        if (code >= 0x2800 && code <= 0x28ff) return [[0, 0, 1], [0, 1, 2], [0, 2, 4], [1, 0, 8], [1, 1, 16], [1, 2, 32], [0, 3, 64], [1, 3, 128]].forEach(([dx, dy, bit]) => { if ((code - 0x2800) & bit) { g.beginPath(); g.arc(x + 2.6 + dx * 4.8, y + 3 + dy * 5.05, 1.75, 0, 7); g.fill(); } });
        const paths = { "─": [[x, my, x + CW, my]], "│": [[mx, y, mx, y + CH]], "╌": [[x + 1, my, x + 4, my], [x + 6, my, x + 9, my]], "┤": [[mx, y, mx, y + CH], [x, my, mx, my]], "┼": [[mx, y, mx, y + CH], [x, my, x + CW, my]] }[sign];
        if (paths) { g.beginPath(); for (const [a, b, c, d] of paths) { g.moveTo(a, b); g.lineTo(c, d); } return g.stroke(); }
        const corner = { "╭": [1, 1], "╮": [-1, 1], "╰": [1, -1], "╯": [-1, -1] }[sign];
        if (corner) { const [h, v] = corner; g.beginPath(); g.moveTo(mx, v > 0 ? y + CH : y); g.lineTo(mx, my + v * r); g.quadraticCurveTo(mx, my, mx + h * r, my); g.lineTo(h > 0 ? x + CW : x, my); return g.stroke(); }
        const left = "▏▎▍▌▋▊▉█".indexOf(sign), low = "▁▂▃▄▅▆▇".indexOf(sign);
        if (left >= 0) return g.fillRect(x, y, ((left + 1) / 8) * CW + (left === 7 ? 0.4 : 0), CH + 0.5);
        if (low >= 0) return g.fillRect(x, y + CH - ((low + 1) / 8) * CH, CW + 0.4, ((low + 1) / 8) * CH + 0.3);
        if (sign === "▐") return g.fillRect(mx, y, CW / 2 + 0.4, CH + 0.5);
        if (sign === "▀") return g.fillRect(x, y, CW + 0.4, CH / 2 + 0.2);
        if (sign === "■") return g.fillRect(x + 1.2, my - 4, CW - 2.4, 8);
        g.font = `${bold ? 700 : 400} 16px "Cascadia Mono", Consolas, "DejaVu Sans Mono", "Segoe UI Symbol", monospace`;
        g.fillText(sign, x + (w - g.measureText(sign).width) / 2, y + 15.6);
    }
    document.fonts.load('16px "Cascadia Mono"').then(paint, paint);
    paint();
}
