// The engine's watcher, a process apart from the app's (serve.mjs starts it): if the app's process is gone while its
// engine still runs, it asks the engine to stop (its stop file), ends it 3 s later if it is still there, and frees the
// rig if the lock is still the app's. It ends when the engine has ended, whoever ended it.
//
//   node app/engine/watch.mjs APP_PID ENGINE_PID STOP_FILE [LOCK LINE]
import fs from "node:fs";
import { free } from "./rig.mjs";

const [app, engine, stopFile, lock, line] = process.argv.slice(2);
const alive = pid => { try { process.kill(+pid, 0); return true; } catch { return false; } };
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
while (alive(engine)) {
    if (!alive(app)) {
        fs.writeFileSync(stopFile, "");
        for (let i = 0; i < 30 && alive(engine); i++) await sleep(100);
        if (alive(engine)) try { process.kill(+engine); } catch {}
        for (let i = 0; i < 50 && alive(engine); i++) await sleep(100);
        if (lock) free(lock, line);
        break;
    }
    await sleep(1000);
}
