// The checks of the spec pqueue.txt: node lab/qquality/pqueue.test.mjs MODULE.mjs
import { run, throws } from "./harness.mjs";

const same = (a, b) => a.length === b.length && a.every((x, i) => Object.is(x, b[i]));
const drain = q => { const out = []; while (q.size) out.push(q.pop()); return out; };
const filled = (Q, ...pairs) => { const q = new Q(); for (const [item, p] of pairs) q.push(item, p); return q; };

/** A queue kept as a plain list, to hold the module's against: the order is by priority, then by when an item was pushed. */
class Plain {
    constructor() { this.rows = []; this.n = 0; }
    push(item, p) { this.rows.push({ item, p, n: this.n++ }); }
    sorted() { return [...this.rows].sort((a, b) => a.p - b.p || a.n - b.n); }
    pop() { const first = this.sorted()[0]; if (first) this.rows.splice(this.rows.indexOf(first), 1); return first?.item; }
    find(item) { return this.rows.find(r => r.item === item); }
    remove(item) { const r = this.find(item); if (r) this.rows.splice(this.rows.indexOf(r), 1); return !!r; }
}

/** Many random calls on the module's queue and on the plain one: every answer must be the same. */
function random(Q, seed, steps) {
    let state = seed;
    const next = n => { state = (Math.imul(state, 1103515245) + 12345) >>> 0; return (state >>> 8) % n; };
    const q = new Q(), plain = new Plain();
    let made = 0;
    for (let i = 0; i < steps; i++) {
        const what = next(10), item = "i" + next(Math.max(1, made)), p = next(12);
        if (what < 4) {
            const fresh = "i" + made++;
            q.push(fresh, p);
            plain.push(fresh, p);
        } else if (what < 6) {
            if (q.pop() !== plain.pop()) return false;
        } else if (what < 8) {
            const r = plain.find(item);
            if (q.update(item, p) !== !!r) return false;
            if (r) r.p = p;
        } else if (what < 9) {
            if (q.remove(item) !== plain.remove(item)) return false;
        } else if (q.has(item) !== !!plain.find(item) || q.priority(item) !== plain.find(item)?.p || q.peek() !== plain.sorted()[0]?.item) return false;
        if (q.size !== plain.rows.length) return false;
    }
    return same(q.toArray(), plain.sorted().map(r => r.item)) && same(drain(q), plain.sorted().map(r => r.item));
}

run([
    ["an empty queue pops and peeks undefined", m => { const q = new m.PriorityQueue(); return q.pop() === undefined && q.peek() === undefined && q.size === 0; }],
    ["pop gives the lowest priority first", m => same(drain(filled(m.PriorityQueue, ["a", 3], ["b", 1], ["c", 2])), ["b", "c", "a"])],
    ["equal priorities come out in the order pushed", m => same(drain(filled(m.PriorityQueue, ["a", 1], ["b", 1], ["c", 0], ["d", 1], ["e", 1])), ["c", "a", "b", "d", "e"])],
    ["push returns the queue", m => { const q = new m.PriorityQueue(); return q.push("a", 1) === q; }],
    ["push of an item already there throws", m => { const q = filled(m.PriorityQueue, ["a", 1]); return throws(Error, () => q.push("a", 2)) && q.size === 1; }],
    ["peek does not remove", m => { const q = filled(m.PriorityQueue, ["a", 2], ["b", 1]); return q.peek() === "b" && q.size === 2; }],
    ["has and priority", m => { const q = filled(m.PriorityQueue, ["a", 2]); return q.has("a") === true && q.has("b") === false && q.priority("a") === 2 && q.priority("b") === undefined; }],
    ["update moves an item up", m => { const q = filled(m.PriorityQueue, ["a", 1], ["b", 2], ["c", 3]); return q.update("c", 0) === true && same(drain(q), ["c", "a", "b"]); }],
    ["update moves an item down", m => { const q = filled(m.PriorityQueue, ["a", 1], ["b", 2], ["c", 3]); return q.update("a", 9) === true && q.priority("a") === 9 && same(drain(q), ["b", "c", "a"]); }],
    ["update of an item not there gives false", m => { const q = filled(m.PriorityQueue, ["a", 1]); return q.update("z", 5) === false && q.size === 1; }],
    ["update keeps the order of pushing among equals", m => { const q = filled(m.PriorityQueue, ["a", 5], ["b", 1], ["c", 1]); q.update("a", 1); return same(drain(q), ["a", "b", "c"]); }],
    ["remove takes an item from the middle", m => { const q = filled(m.PriorityQueue, ["a", 1], ["b", 2], ["c", 3], ["d", 4]); return q.remove("b") === true && q.has("b") === false && same(drain(q), ["a", "c", "d"]); }],
    ["remove of an item not there gives false", m => { const q = filled(m.PriorityQueue, ["a", 1]); return q.remove("z") === false && q.size === 1; }],
    ["remove of the last item empties the queue", m => { const q = filled(m.PriorityQueue, ["a", 1]); return q.remove("a") === true && q.size === 0 && q.pop() === undefined; }],
    ["toArray gives the order of pop and leaves the queue", m => { const q = filled(m.PriorityQueue, ["a", 2], ["b", 1], ["c", 2]); return same(q.toArray(), ["b", "a", "c"]) && q.size === 3 && same(drain(q), ["b", "a", "c"]); }],
    ["items are told apart as a Map's keys: objects, NaN, 0", m => { const [x, y] = [{}, {}], q = filled(m.PriorityQueue, [x, 2], [y, 1], [NaN, 3], [0, 0]); return q.has(NaN) && q.has(x) && !q.has({}) && same(drain(q), [0, y, x, NaN]); }],
    ["an item pushed again after pop is a new one", m => { const q = filled(m.PriorityQueue, ["a", 1], ["b", 1]); q.pop(); q.push("a", 1); return same(drain(q), ["b", "a"]); }],
    ["random calls, seed 1", m => random(m.PriorityQueue, 1, 3000)],
    ["random calls, seed 2", m => random(m.PriorityQueue, 2, 3000)],
    ["random calls, seed 3", m => random(m.PriorityQueue, 3, 3000)],
    ["200,000 items pushed, updated and removed in under four seconds", m => {
        const q = new m.PriorityQueue(), t0 = Date.now(), n = 200000;
        for (let i = 0; i < n; i++) q.push(i, (i * 7919) % 1000);
        for (let i = 0; i < n; i += 2) q.update(i, (i * 31) % 1000);
        for (let i = 1; i < n; i += 2) q.remove(i);
        let last = -1;
        while (q.size) { const p = q.priority(q.peek()); if (p < last) return false; last = p; q.pop(); }
        return Date.now() - t0 < 4000;
    }],
]);
