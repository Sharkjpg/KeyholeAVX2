// GitHub's form for a new issue, filled in, for the person to read and send: where Share leads from a measurement's report
// (app/bench.mjs) and a tune's (app/tune/report.mjs). What the form is filled with goes in the link, and GitHub takes only a
// short one: who is not signed in there gets to its sign-in page with 6,000 characters, and to an error page with 7,000 (500),
// 8,000 (502) and 8,250 (414). The link stands in another one on the way to that page, encoded once more, and it is that one
// that must be short enough. So a longer report goes in two: what the link has room for, and the rest by the clipboard.
export const ISSUES = "https://github.com/iTroy0/Keyhole/issues/new";
/** The characters of a link, encoded once more, at most. */
export const LONGEST = 6000;
/** The form's last line where the link has not all of the report. */
export const PASTE = "**Paste the rest of the report here, in place of this line.** A link holds no more than the part above: the app's Share put the rest on the clipboard, and `keyhole-cli tune --share` printed it.";

/** The form under `template`, a file of .github/ISSUE_TEMPLATE, with `title` and a report's `parts`, what says the most first:
 *  { url, paste }, where `paste` is the parts that the link has no room for, "" where it holds them all. */
export function issueForm(template, title, parts) {
    const link = n => `${ISSUES}?${new URLSearchParams({ template, title, body: [...parts.slice(0, n), ...(n < parts.length ? [PASTE] : [])].join("\n\n") })}`;
    let n = parts.length;
    while (n > 1 && encodeURIComponent(link(n)).length > LONGEST) n--;
    return { url: link(n), paste: parts.slice(n).join("\n\n") };
}
