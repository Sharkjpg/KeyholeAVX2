// Keyhole's name as a picture of dots, each half a cell high: the O is a lock's plate with its keyhole. Now and then a light passes over it.
import { mix, ramp } from "./theme.mjs";

const LETTERS = {
    K: ["##....##", "##...###", "##..###.", "##.###..", "#####...", "#####...", "##.###..", "##..###.", "##...###", "##....##"],
    E: ["#######", "#######", "##.....", "##.....", "######.", "######.", "##.....", "##.....", "#######", "#######"],
    Y: ["##....##", "##....##", "###..###", ".######.", "..####..", "...##...", "...##...", "...##...", "...##...", "...##..."],
    H: ["##....##", "##....##", "##....##", "##....##", "########", "########", "##....##", "##....##", "##....##", "##....##"],
    O: [".##########.", "####....####", "###......###", "###......###", "####....####", "#####..#####", "#####..#####", "####....####", "####....####", ".##########."],
    L: ["##.....", "##.....", "##.....", "##.....", "##.....", "##.....", "##.....", "##.....", "#######", "#######"] };
const STOPS = ["#ff5a36", "#ff7a45", "#ffa24a", "#ffc860"], SHADE = "#3d1c10";
const dots = Array.from({ length: 12 }, () => []), hole = [0, 0];
let wide = 0;
for (const name of "KEYHOLE") {
    if (name === "O") [hole[0], hole[1]] = [wide + 2, wide + 10];
    LETTERS[name].forEach((row, r) => [...row].forEach((dot, i) => { if (dot === "#") dots[r][wide + i] = true; }));
    wide += LETTERS[name][0].length + 2;
}
/** The columns and lines it takes. */
export const LOGO = { w: wide - 1, h: 6 };
/** How long a light takes to pass over it, and how long until the next, in ms. */
const PASS = 1300, EVERY = 14000;
/** Whether the light is on it now, `since` the screen was opened: the screen is then drawn often enough to see it move. */
export const shining = (since, now = Date.now()) => (now - since) % EVERY < PASS;

export function logo(c, x, y, since, now = Date.now()) {
    const at = (((now - since) % EVERY) / PASS) * 1.3 - 0.15;
    const dot = (i, r) => {
        if (dots[r]?.[i]) { const t = i / LOGO.w, light = Math.max(0, 1 - Math.abs(t + r * 0.005 - at) / 0.05); return mix(mix(ramp(STOPS, t), "#000000", r * 0.012), "#fff6e0", light * 0.85); }
        return dots[r - 1]?.[i - 1] && !(i >= hole[0] && i < hole[1] && r < 9) ? SHADE : "";
    };
    for (let r = 0; r < 12; r += 2) for (let i = 0; i < LOGO.w; i++) {
        const above = dot(i, r), below = dot(i, r + 1);
        if (above) { c.put(x + i, y + r / 2, "▀", above); if (below) c.ground(x + i, y + r / 2, 1, 1, `on${below}`); } else if (below) c.put(x + i, y + r / 2, "▄", below);
    }
}
