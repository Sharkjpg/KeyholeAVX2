//! How the engine ends where a wait of the moves' would never end: each case in a process of its own, this test's
//! executable started again for `a_case` alone, so that the process may end as the engine's does.

use super::*;
use crate::gpu::Patience;
use std::process::{Command, Stdio};

/// The cases that need a copy engine; the others run on any card.
const BY_ENGINE: [&str; 6] = ["engine", "back", "store", "mover", "mark", "stop"];

/// Runs `cases` at once, a wait's limit `limit` seconds: each one's exit status and what it wrote on standard error.
/// `stop`: asks each to stop, as rig.sh does, once it says that it waits.
fn ends(cases: &[&str], limit: &str, stop: bool) -> Vec<(Option<i32>, String)> {
    let started: Vec<_> = cases
        .iter()
        .map(|case| {
            let file = std::env::temp_dir().join(format!("keyhole-ends-{}-{case}", std::process::id()));
            let _ = std::fs::remove_file(&file);
            let child = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "qwen4::moves::ends::a_case", "--ignored", "--nocapture"])
                .envs([("KEYHOLE_TEST_END", *case), ("KEYHOLE_GPU_WAIT_S", limit)])
                .env("KEYHOLE_STOP", &file)
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            (child, file)
        })
        .collect();
    started
        .into_iter()
        .map(|(mut child, file)| {
            use std::io::{BufRead, Read};
            let mut lines = std::io::BufReader::new(child.stderr.take().unwrap());
            let mut said = String::new();
            while stop && !said.contains("waits now") && lines.read_line(&mut said).unwrap() > 0 {}
            if stop {
                std::fs::write(&file, b"").unwrap();
            }
            let t0 = Instant::now();
            let status = loop {
                match child.try_wait().unwrap() {
                    Some(status) => break status.code(),
                    None if t0.elapsed().as_secs() > 40 => {
                        child.kill().unwrap();
                        child.wait().unwrap();
                        break None;
                    }
                    None => std::thread::sleep(std::time::Duration::from_millis(20)),
                }
            };
            lines.read_to_string(&mut said).unwrap();
            let _ = std::fs::remove_file(&file);
            (status, said)
        })
        .collect()
}

/// One case, in the process `ends` starts for it (KEYHOLE_TEST_END); by itself it is no test.
#[test]
#[ignore]
fn a_case() {
    let Ok(case) = std::env::var("KEYHOLE_TEST_END") else { return };
    let gpu = Gpu::of_a_test().unwrap();
    let dma = || gpu.dma.clone().expect("the copy engine");
    let pieces = || Pieces::new(&gpu, 1, 4096, 0, 0);
    eprintln!("waits now");
    match case.as_str() {
        // A copy that is never done, waited for by its fence.
        "engine" | "stop" => dma().wait(dma().never()),
        // The next call of moves, the copies of the one before never done; and the store asking for them.
        "back" | "store" => {
            let (buffer, at, _) = gpu.host_raw(4096, true);
            let mut back = Back::new(&gpu, buffer, at as *const u8);
            back.by_engine(&dma().never());
            match case.as_str() {
                "back" => back.reset(&gpu),
                _ => {
                    let there = back.watcher(&gpu);
                    while !there() {}
                }
            }
        }
        // The same on wgpu's queue, which never sets the event.
        "queue" => {
            let (buffer, at, _) = gpu.host_raw(4096, true);
            let mut back = Back::new(&gpu, buffer, at as *const u8);
            back.by_queue();
            back.reset(&gpu);
        }
        // The moves that arrive late, whose thread is not done with a job it was never given.
        "mover" => Mover::new(dma(), &Late::default()).wait_for(1),
        // A mark that the queue never writes, before a prompt's moves.
        "mark" => {
            let p = pieces();
            p.jobs.as_ref().unwrap().send(PieceJob { regions: vec![], after: 1, event: None, id: 1, pack: vec![] }).unwrap();
            std::thread::sleep(std::time::Duration::from_secs(60));
        }
        // What is read back never comes.
        "read" => gpu.read_take(&[], std::sync::Arc::new(1.into()), |_, _| ()),
        // The loop's own limit, on any card.
        "patience" => {
            let mut patience = Patience::new("a test");
            loop {
                patience.turn();
            }
        }
        other => panic!("no case {other}"),
    }
}

/// Every wait of the moves', given up after KEYHOLE_GPU_WAIT_S with a line that says what was waited for, and status 1.
#[test]
fn a_wait_that_would_never_end_ends_the_engine() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let all = [
        ("engine", "the copy engine"),
        ("back", "the experts copied out of VRAM"),
        ("store", "the experts copied out of VRAM"),
        ("mover", "the moves' thread"),
        ("mark", "the queue's mark before a prompt's moves"),
        ("queue", "the experts copied out of VRAM"),
        ("read", "what is read back from the GPU"),
        ("patience", "a test"),
    ];
    let these: Vec<_> = all.into_iter().filter(|(case, _)| gpu.dma.is_some() || !BY_ENGINE.contains(case)).collect();
    drop(gpu);
    let cases: Vec<&str> = these.iter().map(|&(case, _)| case).collect();
    for ((case, what), (status, said)) in these.iter().zip(ends(&cases, "0.5", false)) {
        assert!(status == Some(1) && said.contains(&format!("for {what}, most likely after a reset of the GPU")), "{case}: status {status:?}\n{said}");
    }
}

/// A stop asked for while a wait goes on that would never end is a stop as any other: status 0, long before the limit.
#[test]
fn a_stop_is_a_stop_while_the_copy_engine_is_waited_for() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    if gpu.dma.is_none() {
        return;
    }
    let (status, said) = ends(&["stop"], "30", true).remove(0);
    assert!(status == Some(0) && said.contains("the engine stops as asked"), "status {status:?}\n{said}");
}
