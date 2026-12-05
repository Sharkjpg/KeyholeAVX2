// Two kinds of slip counted in a module a model wrote, for lab/qquality.py:
//
//   node --expose-internals lab/qquality/slips.mjs MODULE.mjs       one line of JSON
//
// - `unknown`: names that are used and defined nowhere in the module (no declaration, parameter or import of
//   that name in any scope, and not a global of Node).
// - `again`: a statement written again right after itself: two statements in a row with the same text, or two
//   in a row that give a value to the same target where the second does not read the first's
//   (`x = a; x = b;`).
//
// Both are read from the module's syntax tree, by the parser Node carries for its own use (acorn; hence
// --expose-internals: nothing is installed). A module that does not parse gives {"parsed": false}.
import fs from "node:fs";
import { createRequire } from "node:module";

const acorn = createRequire(import.meta.url)("internal/deps/acorn/acorn/dist/acorn");
const source = fs.readFileSync(process.argv[2], "utf8");
let tree;
try {
    tree = acorn.parse(source, { ecmaVersion: "latest", sourceType: "module", locations: true });
} catch (e) {
    console.log(JSON.stringify({ parsed: false, error: String(e.message).slice(0, 200) }));
    process.exit(0);
}

const declared = new Set(), used = new Map(), again = [];
const text = node => source.slice(node.start, node.end);

/** The names a pattern binds: an identifier, or those inside a destructuring. */
function binds(pattern) {
    if (!pattern) return;
    if (pattern.type === "Identifier") declared.add(pattern.name);
    else if (pattern.type === "ObjectPattern") pattern.properties.forEach(p => binds(p.type === "RestElement" ? p.argument : p.value));
    else if (pattern.type === "ArrayPattern") pattern.elements.forEach(binds);
    else if (pattern.type === "RestElement") binds(pattern.argument);
    else if (pattern.type === "AssignmentPattern") binds(pattern.left);
}

/** The target and the value of a statement that gives one value to one target, or nothing. */
function gives(statement) {
    if (statement.type === "ExpressionStatement" && statement.expression.type === "AssignmentExpression" && statement.expression.operator === "=") return [text(statement.expression.left), statement.expression.right];
    if (statement.type === "VariableDeclaration" && statement.declarations.length === 1 && statement.declarations[0].init) return [text(statement.declarations[0].id), statement.declarations[0].init];
    return null;
}

function statements(list) {
    for (let i = 1; i < list.length; i++) {
        const [a, b] = [list[i - 1], list[i]];
        if (text(a).length >= 12 && text(a) === text(b)) again.push([b.loc.start.line, "the same statement twice"]);
        else {
            const [first, second] = [gives(a), gives(b)];
            if (first && second && first[0] === second[0] && !new RegExp(`(^|[^\\w$.])${first[0].replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}([^\\w$]|$)`).test(text(second[1]))) again.push([b.loc.start.line, `${first[0]} given a value twice`]);
        }
    }
}

function walk(node, parent, key) {
    if (!node || typeof node.type !== "string") return;
    switch (node.type) {
        case "VariableDeclarator": binds(node.id); break;
        case "FunctionDeclaration": case "FunctionExpression": case "ArrowFunctionExpression":
            if (node.id) declared.add(node.id.name);
            node.params.forEach(binds);
            break;
        case "ClassDeclaration": case "ClassExpression": if (node.id) declared.add(node.id.name); break;
        case "ImportSpecifier": case "ImportDefaultSpecifier": case "ImportNamespaceSpecifier": declared.add(node.local.name); break;
        case "CatchClause": binds(node.param); break;
        case "Program": case "BlockStatement": case "StaticBlock": statements(node.body); break;
        case "SwitchCase": statements(node.consequent); break;
        case "Identifier": {
            const named = (parent.type === "MemberExpression" && key === "property" && !parent.computed)
                || ((parent.type === "Property" || parent.type === "MethodDefinition" || parent.type === "PropertyDefinition") && key === "key" && !parent.computed)
                || ((parent.type === "LabeledStatement" || parent.type === "BreakStatement" || parent.type === "ContinueStatement") && key === "label")
                || (parent.type === "ExportSpecifier" && key === "exported") || (parent.type === "ImportSpecifier" && key === "imported") || parent.type === "MetaProperty";
            if (!named && !used.has(node.name)) used.set(node.name, node.loc.start.line);
            break;
        }
    }
    for (const [name, child] of Object.entries(node)) {
        if (name === "loc" || name === "type") continue;
        if (Array.isArray(child)) child.forEach(c => walk(c, node, name));
        else if (child && typeof child.type === "string") walk(child, node, name);
    }
}

walk(tree, null, "");
const unknown = [...used].filter(([name]) => !declared.has(name) && !(name in globalThis) && name !== "arguments").map(([name, line]) => [line, name]);
console.log(JSON.stringify({ parsed: true, lines: source.split("\n").filter(line => line.trim()).length, unknown, again }));
