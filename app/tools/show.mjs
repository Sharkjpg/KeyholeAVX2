// The tool Show: a file of the working folder put before the user, beside the chat, in the app's preview pane. It reads
// nothing for the model and changes nothing, so it is never asked about; the host gives it to the page (turn.mjs), at
// most once a reply, and the page shows it without taking the focus (app/web/pane/pane.js). Offered while the app's
// setting "Let the model open the preview" is on.
import fs from "node:fs";
import path from "node:path";
import { file, fold, slash } from "../common.mjs";
import { locate } from "./files.mjs";

/** How a file may be shown: as the page it is (a page with its CSS and scripts, Markdown, SVG, a picture), as its text,
 *  or as the changes this conversation made to it. */
export const VIEWS = ["preview", "code", "changes"];

/** The file `a` names, inside the working folder and not through a link out of it, as the page names it, with the view
 *  asked for ("preview" where none is). */
export function show(a) {
    const given = file(a), { root, target, inside, linked } = locate(given);
    if (!given || !inside || linked || fold(target) === fold(root)) throw new Error(`${given || "no path"}: give a file inside the working folder ${root}`);
    if (!fs.statSync(target, { throwIfNoEntry: false })?.isFile()) throw new Error(`${given}: no such file`);
    return { text: "shown", show: { path: slash(path.relative(root, target)), view: VIEWS.includes(a.view) ? a.view : "preview" } };
}
