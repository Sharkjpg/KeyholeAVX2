// A module that meets the spec expr.txt: what `lab/qquality.py check` proves the spec's checks on.
const FUNCTIONS = { min: [Math.min, 1, Infinity], max: [Math.max, 1, Infinity], abs: [Math.abs, 1, 1], sqrt: [Math.sqrt, 1, 1] };

function tokens(text) {
    const out = [], pattern = /\s*(?:(\d+\.?\d*|\.\d+)|([A-Za-z_][A-Za-z0-9_]*)|([-+*/%^(),]))/y;
    let at = 0;
    while (at < text.length) {
        pattern.lastIndex = at;
        const m = pattern.exec(text);
        if (!m) {
            if (!text.slice(at).trim()) break;
            throw new SyntaxError(`unexpected character at ${at}`);
        }
        out.push(m[1] !== undefined ? { number: Number(m[1]) } : m[2] !== undefined ? { name: m[2] } : { sign: m[3] });
        at = pattern.lastIndex;
    }
    return out;
}

export function evaluate(text, vars = {}) {
    const list = tokens(String(text));
    let at = 0;
    const sign = s => list[at]?.sign === s && ++at > 0;
    const expect = s => {
        if (!sign(s)) throw new SyntaxError(`expected ${s}`);
    };

    function sum() {
        let value = product();
        for (;;) {
            if (sign("+")) value += product();
            else if (sign("-")) value -= product();
            else return value;
        }
    }
    function product() {
        let value = unary();
        for (;;) {
            if (sign("*")) value *= unary();
            else if (sign("/")) value /= unary();
            else if (sign("%")) value %= unary();
            else return value;
        }
    }
    function unary() {
        if (sign("-")) return -unary();
        if (sign("+")) return +unary();
        return power();
    }
    function power() {
        const base = atom();
        return sign("^") ? base ** unary() : base;
    }
    function atom() {
        const t = list[at++];
        if (!t) throw new SyntaxError("the expression ends too soon");
        if (t.number !== undefined) return t.number;
        if (t.sign === "(") {
            const value = sum();
            expect(")");
            return value;
        }
        if (t.name === undefined) throw new SyntaxError(`unexpected ${t.sign}`);
        if (!sign("(")) {
            if (!Object.hasOwn(vars, t.name)) throw new ReferenceError(`${t.name} is not defined`);
            return vars[t.name];
        }
        if (!Object.hasOwn(FUNCTIONS, t.name)) throw new ReferenceError(`${t.name} is not a function`);
        const [f, least, most] = FUNCTIONS[t.name], given = [];
        if (!sign(")")) {
            do given.push(sum());
            while (sign(","));
            expect(")");
        }
        if (given.length < least || given.length > most) throw new SyntaxError(`${t.name} takes another number of arguments`);
        return f(...given);
    }

    const value = sum();
    if (at < list.length) throw new SyntaxError("input is left over");
    return value;
}
