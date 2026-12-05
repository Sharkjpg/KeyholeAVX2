// What the page's parts share: the state the host's events build (state.js), the token, a call to the host, and
// the parts' drawing functions, which each part registers here so that another can ask for a drawing without
// importing it (`redraw.composer()` and the like).
import { call, empty } from "../state.js";

export const page = {
    state: empty(),
    token: "",
    gone: "", // why the page has no host to talk to, if it has none
    hint: "", // a line under the message box: why a send or an undo did not happen
    started: Date.now(),
    still: matchMedia("(prefers-reduced-motion: reduce)"),
};

/** A call to the host, with the token. Gives the answer's fields and its status. */
export const post = (route, body) => call("", page.token, route, body);

/** The parts' drawings, by name: each part sets its own (composer, log, place, line, head, rail, side, screens). */
export const redraw = {};
