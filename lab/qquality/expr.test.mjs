// The checks of the spec expr.txt: node lab/qquality/expr.test.mjs MODULE.mjs
import { run, throws } from "./harness.mjs";

const is = (text, value, vars) => [`${JSON.stringify(text)} is ${value}`, m => m.evaluate(text, vars) === value];
const bad = (text, kind, vars) => [`${JSON.stringify(text)} throws ${kind.name}`, m => throws(kind, () => m.evaluate(text, vars))];

run([
    is("1+2*3", 7),
    is("(1+2)*3", 9),
    is("2^3^2", 512),
    is("-2^2", -4),
    is("2^-1", 0.5),
    is("2^3*2", 16),
    is("--3", 3),
    is("+4 - -4", 8),
    is("2*-3", -6),
    is("10-4-3", 3),
    is("100/10/5", 2),
    is("7%4*2", 6),
    is(".5+2.", 2.5),
    is(" 3 *\t( 4 + 5 )\n", 27),
    is("x*y+_z1", 10, { x: 2, y: 3, _z1: 4 }),
    is("max(1, 5, 3) - min(4, 2)", 3),
    is("max(2)", 2),
    is("sqrt(abs(-16))", 4),
    is("abs(x)+max(x, 0)", 3, { x: -3 }),
    bad("", SyntaxError),
    bad("1+", SyntaxError),
    bad("(1+2", SyntaxError),
    bad("1 2", SyntaxError),
    bad("3 $ 4", SyntaxError),
    bad("1.2.3", SyntaxError),
    bad("abs(1, 2)", SyntaxError),
    bad("max()", SyntaxError),
    bad("x+1", ReferenceError, {}),
    bad("foo(1)", ReferenceError),
    bad("toString", ReferenceError, {}),
]);
