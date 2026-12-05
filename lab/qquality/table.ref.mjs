// A module that meets the spec table.txt: what `lab/qquality.py check` proves the spec's checks on.
function cell(value) {
    if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(2);
    if (value === null || value === undefined) return "";
    if (value === true) return "yes";
    if (value === false) return "no";
    return String(value).replace(/\s+/g, " ").trim();
}

function fit(text, width) {
    const letters = [...text];
    return letters.length > width ? letters.slice(0, width - 1).join("") + "…" : text;
}

const pad = (text, width, right) => {
    const fill = " ".repeat(Math.max(0, width - [...text].length));
    return right ? fill + text : text + fill;
};

export function formatTable(rows, options = {}) {
    const most = Math.max(4, options.maxWidth ?? 20);
    let columns = options.columns;
    if (!columns) {
        columns = [];
        for (const row of rows) for (const key of Object.keys(row)) if (!columns.includes(key)) columns.push(key);
    }
    if (!columns.length) return "";
    const heads = columns.map(key => String(key).toUpperCase());
    const texts = rows.map(row => columns.map(key => cell(Object.hasOwn(row, key) ? row[key] : undefined)));
    const widths = columns.map((_, c) => Math.min(most, Math.max([...heads[c]].length, ...texts.map(line => [...line[c]].length))));
    const line = parts => parts.join("  ").trimEnd();
    const out = [line(heads.map((head, c) => pad(fit(head, widths[c]), widths[c], false))), line(widths.map(width => "-".repeat(width)))];
    rows.forEach((row, r) => out.push(line(columns.map((key, c) => pad(fit(texts[r][c], widths[c]), widths[c], typeof row[key] === "number")))));
    return out.join("\n");
}
