// The Benchmark tab's map of a model's experts: its layers as columns of 16 cells, VRAM's share of each from below, RAM's over it, the drive's rest dark,
// and the light of what the engine does going through them from the first layer to the last. A canvas, drawn in steps: the GPU that draws it computes the
// model (styles/base.css, the lamp), so that it moves some twelve times a second, and stands still where nothing goes on.
import { el } from "../ui/dom.js";

const ROWS = 16;
/** How long a light takes from the first layer to the last, in ms: a pass that writes, and pieces of a prompt; and how soon the next one follows, alone. */
const WRITES = 1000, READS = 1500, NEXT = 900;
/** What is left of a light after a sixtieth of a second. */
const FADES = 0.955;

/** The map: its `canvas`; `show(work)` takes what it shows (benchmark-view.js, `work`), `step(now, still)` moves it on, without a light for one who wants less
 *  motion, and says whether anything still moves. */
export function expertsMap() {
    const canvas = el("canvas", { class: "benchmark-map", role: "img" });
    let layers = 40, each = 256, held = null, lights = null, levels = new Float32Array(layers * ROWS), waves = [], paints = null, last = 0, stale = true;

    /** Where each layer's cells of VRAM end, and those of RAM. */
    const ends = l => { const cell = n => Math.round(ROWS * n / each), top = held ? cell(held.vram[l]) : 0; return [top, held ? Math.max(top, cell(held.vram[l] + held.ram[l])) : 0]; };

    function draw() {
        const W = canvas.clientWidth, H = canvas.clientHeight;
        if (!W || !H) return;
        stale = false;
        const dpr = Math.min(2, devicePixelRatio || 1), gap = Math.round((W / layers > 11 ? 3 : 2) * dpr), w = Math.round(W * dpr), h = Math.round(H * dpr), g = canvas.getContext("2d");
        if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
        paints ??= Object.fromEntries(["accent", "cool", "faint", "chip"].map(name => [name, getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim()]));
        g.clearRect(0, 0, w, h);
        // On whole pixels, so that every cell's edge is sharp: a column or a row may be a pixel wider than the next.
        const at = (i, n, size, space) => { const from = Math.round(i * (size + space) / n); return [from, Math.round((i + 1) * (size + space) / n) - space - from]; }, down = Math.round(2 * dpr);
        for (let l = 0; l < layers; l++) {
            const [x, wide] = at(l, layers, w, gap), [top, ram] = ends(l);
            for (let r = 0; r < ROWS; r++) {
                const [y, high] = at(ROWS - 1 - r, ROWS, h, down), v = levels[l * ROWS + r], [paint, dim] = r < top ? ["accent", 0.36] : r < ram ? ["cool", 0.3] : ["chip", 1];
                g.fillStyle = paints[paint];
                g.globalAlpha = dim + (1 - dim) * v;
                g.fillRect(x, y, wide, high);
                if (r >= ram && v > 0) { g.fillStyle = paints.faint; g.globalAlpha = v; g.fillRect(x, y, wide, high); } // picked on the drive
            }
        }
        g.globalAlpha = 1;
    }

    /** Lights in layer `l` as many cells of each tier as what goes through it picks experts there: a long piece all of them, a pass that writes VRAM's, the
     *  most used first, and a few of RAM's. */
    function light(l) {
        const { from, picks = 8, pieces, tokens, passes } = lights, writes = lights.at === "writing", n = picks * (writes ? tokens / (passes || tokens) : pieces.reduce((a, b) => a + b, 0)), [top, ram] = ends(l);
        for (const [tier, begin, end] of [["vram", 0, top], ["ram", top, ram], ["drive", ram, ROWS]]) {
            const cells = Array.from({ length: end - begin }, (_, i) => begin + i), hits = Math.floor(n * (from ? from[tier] / 100 : tier === "drive" ? 0 : 1) + Math.random());
            while (cells.length > hits) cells.splice(Math.floor(Math.random() * cells.length), 1);
            for (const r of cells) levels[l * ROWS + r] = Math.max(levels[l * ROWS + r], !writes ? (tier === "vram" ? 1 : 0.85) : tier === "vram" ? Math.exp(-r / 5) * (0.7 + 0.3 * Math.random()) : 0.8);
        }
    }

    function step(now, still) {
        const past = Math.min(250, now - last), going = lights && held && !still;
        last = now;
        if (!going) waves = [];
        else if (lights.whole) { // the engine says which layer it is at
            const w = waves[0]?.whole ? waves[0] : (waves = [{ whole: true, at: -1 }])[0];
            if (lights.layer < w.at) w.at = -1; // the next pieces
            while (w.at < lights.layer) light(++w.at);
        } else {
            const takes = lights.at === "writing" ? WRITES : READS, next = lights.at === "writing" ? NEXT : READS / lights.pieces.length;
            if (!waves.length || waves[0].whole || now - waves.at(-1).since >= next) waves = [...waves.filter(w => !w.whole), { since: now, at: -1 }];
            for (const w of waves) for (const to = Math.min(layers - 1, Math.floor((now - w.since) / takes * layers)); w.at < to;) light(++w.at);
            waves = waves.filter(w => w.at < layers - 1);
        }
        const lit = levels.some(v => v > 0);
        if (lit || stale) draw();
        const left = FADES ** (past * 60 / 1000);
        if (lit) levels.forEach((v, i) => { levels[i] = v * left < 0.02 ? 0 : v * left; });
        if (lit && !levels.some(v => v > 0)) stale = true; // once more, without the last of the light
        return going || stale || lit;
    }

    /** What the map shows now; its `words` are for one who does not see it. */
    function show(work) {
        if (work.layers !== layers) [levels, waves] = [new Float32Array(work.layers * ROWS), []];
        stale ||= work.layers !== layers || work.each !== each || work.held !== held;
        ({ layers, each, held, lights } = work);
        if (canvas.getAttribute("aria-label") !== work.words) canvas.setAttribute("aria-label", work.words);
    }
    const again = () => { paints = null; draw(); };
    new ResizeObserver(draw).observe(canvas);
    new MutationObserver(again).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    matchMedia("(prefers-color-scheme: light)").addEventListener("change", again);
    return { canvas, show, step };
}
