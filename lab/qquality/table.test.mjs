// The checks of the spec table.txt: node lab/qquality/table.test.mjs MODULE.mjs
import { run } from "./harness.mjs";

const gives = (name, rows, options, lines) => [name, m => (options === undefined ? m.formatTable(rows) : m.formatTable(rows, options)) === lines.join("\n")];

run([
    gives("two columns, a number at the right", [{ name: "ann", age: 31 }, { name: "bo", age: 4 }], undefined,
        ["NAME  AGE", "----  ---", "ann    31", "bo      4"]),
    gives("numbers that are not integers get two decimals", [{ v: 1.5 }, { v: -2 }, { v: 10.25 }, { v: 0.1 }], undefined,
        ["V", "-----", " 1.50", "   -2", "10.25", " 0.10"]),
    gives("true, false, null, undefined and a missing key", [{ a: true, b: null }, { a: false, c: "x" }, { b: undefined, c: "y" }], undefined,
        ["A    B  C", "---  -  -", "yes", "no      x", "        y"]),
    gives("keys in the order they first appear", [{ b: 1 }, { a: 2, b: 3 }], undefined,
        ["B  A", "-  -", "1", "3  2"]),
    gives("options.columns chooses and orders", [{ a: 1, b: 2, c: 3 }], { columns: ["c", "a"] },
        ["C  A", "-  -", "3  1"]),
    gives("a column no row has", [{ a: "q" }], { columns: ["a", "zz"] },
        ["A  ZZ", "-  --", "q"]),
    gives("a long text is cut and ends with the ellipsis", [{ word: "abcdefghij" }], { maxWidth: 6 },
        ["WORD", "------", "abcde…"]),
    gives("a text as long as the column is not cut", [{ w: "abcde" }], { maxWidth: 5 },
        ["W", "-----", "abcde"]),
    gives("a long header is cut too, at the default width of 20", [{ averyveryverylongheadername: 1 }], undefined,
        ["AVERYVERYVERYLONGHE…", "--------------------", "                   1"]),
    gives("a maxWidth under 4 counts as 4", [{ k: "abcdef" }], { maxWidth: 2 },
        ["K", "----", "abc…"]),
    gives("white space in a text becomes single spaces", [{ t: "  a \n b\t\tc  " }], undefined,
        ["T", "-----", "a b c"]),
    gives("numbers right and texts left in one column", [{ x: 5 }, { x: "five" }, { x: 12.5 }], undefined,
        ["X", "-----", "    5", "five", "12.50"]),
    gives("other values as String writes them", [{ o: [1, 2] }, { o: 0 }, { o: 1000000 }], undefined,
        ["O", "-------", "1,2", "      0", "1000000"]),
    gives("no rows and no columns: the empty string", [], undefined, [""]),
    gives("no rows with columns: the header and the rule", [], { columns: ["id", "name"] },
        ["ID  NAME", "--  ----"]),
    ["no line ends with a space, and the text does not end with a newline", m => {
        const out = m.formatTable([{ a: "x", b: "" }, { a: "", b: null }, { a: 1, b: "long enough" }]);
        return typeof out === "string" && !/ (\n|$)/.test(out) && !out.endsWith("\n") && out.split("\n").length === 5;
    }],
    ["the rows are not changed", m => {
        const rows = [{ a: " x ", b: 2.5 }];
        m.formatTable(rows, { columns: ["b", "a"] });
        return JSON.stringify(rows) === JSON.stringify([{ a: " x ", b: 2.5 }]);
    }],
]);
