// The terminal's colours: the app's dark ones (web/styles), on a ground of their own, so that the screens look the same in a light terminal. A style is a name, or several
// with spaces between; a colour may also be given as it is (#ff7a45 for the words, on#ff7a45 for the ground), which the ramps below make. A terminal that takes 24-bit
// colour gets them as they are; another the nearest of its 256; NO_COLOR (no-color.org) none, where bold, turned colours and the signs say what matters.
const COLOURS = { text: "#dfe5ec", soft: "#aab4c0", grey: "#9aa3ad", dim: "#7d8894", faint: "#4d5864", line: "#2a3542", orange: "#ff7a45", amber: "#ffb454", sun: "#ffe08a", teal: "#4fd1b8", violet: "#b18cff", good: "#7ee08a", bad: "#f07178", warn: "#f5b54a",
    k: "#c792ea", s: "#9fe29b", n: "#f5b54a", c: "#8b929d", f: "#82aaff", v: "#f07178", link: "#82aaff", code: "#f2c9a8" };
const GROUNDS = { chosen: "#2b1a12", added: "#12291d", removed: "#33181d", strip: "#151b24", track: "#18202a" };
const SIGNS = { bold: 1, italic: 3, under: 4 }, BASE = { words: COLOURS.text, ground: "#0b0e13" }, FILLED = { words: "#1a0d06", ground: COLOURS.orange };

const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
const near = hex => { // one of the 256: the cube of 6 x 6 x 6, or the greys
    const c = rgb(hex), step = v => (v < 48 ? 0 : v < 115 ? 1 : Math.floor((v - 35) / 40)), [r, g, b] = c.map(step);
    return Math.max(...c) - Math.min(...c) < 12 ? 232 + Math.max(0, Math.min(23, Math.round((c[0] - 8) / 10))) : 16 + 36 * r + 6 * g + b;
};
/** A colour between two, `t` from 0 to 1; and one on a ramp of several. */
export const mix = (a, b, t) => { const [x, y] = [rgb(a), rgb(b)], k = Math.max(0, Math.min(1, t)); return "#" + x.map((v, i) => Math.round(v + (y[i] - v) * k).toString(16).padStart(2, "0")).join(""); };
export const ramp = (stops, t) => { const at = Math.max(0, Math.min(1, t)) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(at)); return mix(stops[i], stops[i + 1], at - i); };
/** The ramps of the graphs and bars: what the graphics card does and holds is orange, the processor and its RAM teal, the drive and the context violet. */
export const RAMPS = { card: ["#2c140c", "#7c3219", "#e8693a", "#ffb05a", "#ffdf94"], cpu: ["#0e2b2a", "#1f7f78", "#4fd1b8", "#b4f5e6"], drive: ["#3b2a66", "#7a5cc4", "#c9b2ff"], vram: ["#d9532a", "#ff7a45", "#ffb454"], ram: ["#1f7f78", "#4fd1b8"], text: ["#5b3fa0", "#b18cff"], others: ["#77828e", "#77828e"] };
export const LINE = COLOURS.line, ORANGE = COLOURS.orange, AMBER = COLOURS.warn;

/** How many bits of colour a terminal takes by its environment: 24, 8 or 0. Windows' own take 24. */
export const depthOf = env => (env.NO_COLOR ? 0 : /truecolor|24bit/i.test(env.COLORTERM ?? "") || env.WT_SESSION || process.platform === "win32" || /kitty|ghostty|alacritty|wezterm|direct/i.test(`${env.TERM} ${env.TERM_PROGRAM}`) ? 24 : 8);
/** What a style comes to: its words' colour, its ground's, its signs, and whether it is turned where there is no colour. */
export function look(style) {
    const out = { ...BASE, signs: [], turned: false };
    for (const name of String(style ?? "").split(" ")) {
        if (SIGNS[name]) out.signs.push(name);
        else if (name === "filled") { Object.assign(out, FILLED, { turned: true }); out.signs.push("bold"); }
        else if (name.startsWith("on#")) out.ground = name.slice(2); else if (name[0] === "#") out.words = name;
        else if (COLOURS[name]) out.words = COLOURS[name]; else if (GROUNDS[name]) { out.ground = GROUNDS[name]; out.turned ||= name === "chosen"; }
    }
    return out;
}
const made = new Map();
/** The code that begins a style at a depth, whatever stood before it. */
export function code(style, depth) {
    const key = `${depth} ${style}`;
    if (!made.has(key)) {
        if (made.size > 4000) made.clear();
        const { words, ground, signs, turned } = look(style), colour = (of, hex) => (depth === 24 ? `${of};2;${rgb(hex).join(";")}` : `${of};5;${near(hex)}`);
        made.set(key, `\x1b[${["0", ...signs.map(s => SIGNS[s]), ...(depth ? [colour(38, words), colour(48, ground)] : turned ? [7] : [])].join(";")}m`);
    }
    return made.get(key);
}
