// The checks of lab/qquality.py's code specs run through this: `node SPEC.test.mjs MODULE.mjs` imports the
// module a model wrote, runs every case by itself, and prints one line of JSON: how many passed, how many there
// are, and the names of those that failed. A module that cannot be imported fails every case.
import { pathToFileURL } from "node:url";
import path from "node:path";

export async function run(cases) {
    const failed = [];
    let module = null, broken = "";
    try {
        module = await import(pathToFileURL(path.resolve(process.argv[2])).href);
    } catch (e) {
        broken = `${e?.name}: ${e?.message}`.slice(0, 200);
    }
    for (const [name, check] of cases) {
        try {
            if (!module) throw new Error("no module");
            if ((await check(module)) === false) throw new Error("false");
        } catch {
            failed.push(name);
        }
    }
    console.log(JSON.stringify({ passed: cases.length - failed.length, total: cases.length, failed, broken }));
}

/** Whether calling `f` throws an error of the class `kind`. */
export function throws(kind, f) {
    try {
        f();
    } catch (e) {
        return e instanceof kind;
    }
    return false;
}
