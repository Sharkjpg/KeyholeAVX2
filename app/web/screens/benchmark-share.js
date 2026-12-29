// Share on GitHub and Copy report, for a measurement's report and a tune's on the Benchmark tab. Share opens GitHub's form for a new issue with the report
// filled in, for the person to read and send; the app itself sends nothing. What a link has no room for goes on the clipboard (web/issue.js).
import { el, put } from "../ui/dom.js";

/** The two buttons and the word that a copy was made. `name`: before the buttons' own; `holds`: what the report holds, on Share's title; `rest(done)`: told
 *  whether the part that the link had no room for is on the clipboard. `draw(report)`: { title, text, url, paste }, or null while there is none. */
export function shareRow(name, holds, rest = () => {}) {
    let report = null, later = 0;
    const said = el("span", { class: "benchmark-said", role: "status" });
    const say = words => { put(said, words); clearTimeout(later); later = setTimeout(() => put(said, ""), 5000); };
    const share = el("a", { class: "btn", target: "_blank", rel: "noopener noreferrer", "data-name": `${name}-share`, onclick: () => { if (report?.paste) navigator.clipboard.writeText(report.paste).then(() => rest(true), () => rest(false)); } }, "Share on GitHub");
    const copy = el("button", { type: "button", class: "btn", "data-name": `${name}-copy`, onclick: () => navigator.clipboard.writeText(`# ${report.title}\n\n${report.text}`).then(() => say("Report copied"), () => say("Not copied")) }, "Copy report");
    return {
        node: el("div", { class: "benchmark-share" }, share, copy, said),
        draw(next) {
            report = next;
            put(copy, !report, "disabled");
            put(share, report ? `GitHub's form for a new issue, filled in: you read it and send it. ${holds}${report.paste ? " It is too long for one link: Share fills in its first part and copies the rest, for you to paste where the form asks for it." : ""}` : "", "title");
            if (!report) { if (!share.hasAttribute("aria-disabled")) { share.removeAttribute("href"); share.setAttribute("aria-disabled", "true"); } }
            else if (share.getAttribute("href") !== report.url) { share.href = report.url; share.removeAttribute("aria-disabled"); }
        },
    };
}
