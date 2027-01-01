// What the engine does now, as the figures that the panels draw (panels.mjs): from the same state as the window's (web/facts.js), and the speed of the reply being written.
import { engineState, hardware, memory } from "../web/facts.js";

const KEPT = 400;
/** The speed of the reply being written, a figure for each half second of writing: counted from the turn's tokens, as the engine's log tells them. */
export function pace() {
    let last = null, list = [], at = 0;
    return {
        list: () => list, at: () => at,
        /** One look: the turn's tokens so far, and whether a reply is being written. */
        look(state, now = Date.now()) {
            const t = state.turn, written = t?.written ?? 0;
            if (last && t?.since === last.since && written > last.written) { list = [...list, ((written - last.written) * 1000) / Math.max(1, now - last.at)].slice(-KEPT); at = now; last = { since: t.since, written, at: now }; }
            else if (!last || t?.since !== last.since || written < last.written) last = { since: t?.since, written, at: now };
            else if (now - last.at > 2000) last = { ...last, at: now }; // a tool runs, or a prompt is read: no speed of writing
        },
    };
}

const TURNS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏";
export const turning = (now = Date.now()) => TURNS[Math.floor(now / 90) % TURNS.length];

export function figures(state, pace, now = Date.now()) {
    const s = state.status ?? {}, n = s.counts ?? {}, t = state.turn, list = pace.list(), { what } = engineState(state), writing = state.busy && list.length > 0 && now - pace.at() < 2500;
    const speed = writing ? list.slice(-6).reduce((a, b) => a + b, 0) / Math.min(6, list.length) : t?.wrote > 0 && t.written ? (t.written * 1000) / t.wrote : parseFloat(s.speed) || 0;
    return { what, writing, speed, list, best: n.peakWrite ?? 0, turn: t, counts: n, ready: !!s.ready, busy: state.busy, since: state.app?.since ?? 0, used: s.used ?? 0, room: s.ready ? s.room ?? 0 : 0, tiers: s.tiers ?? null, memory: memory(state), hw: hardware(state), now };
}
