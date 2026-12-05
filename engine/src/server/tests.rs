use super::http::foreign;

#[test]
fn call_markup_in_the_log() {
    use super::{generate::Answer, repeats::markup};
    use crate::server::conversation::{Call, Tool};
    use crate::json::Json;
    let tools = [Tool { name: "Read".into(), description: String::new(), parameters: Json::Null }];
    let call = |name: &str, arguments: &str| Call { name: name.into(), arguments: arguments.into() };
    let fine = Answer { reasoning: "Hm.".into(), content: "Reading.".into(), calls: vec![call("Read", r#"{"path":"a"}"#)] };
    assert_eq!(markup(&fine, &tools, &Default::default()), None);
    // A block that went out as text, a tag in the thinking, a call of no declared tool, a call cut off.
    let odd = Answer { reasoning: "I call <function=Read> now.".into(), content: "<tool_call>\n{}\n</tool_call>".into(), calls: vec![call("Raed", "{}"), call("Read", r#"{"path":"a"#)] };
    let mut m = crate::qwen::Markup { unread: 1, ..Default::default() };
    m.shapes[crate::qwen::Shape::NoFunctionEnd as usize] = 1;
    let want = "blocks that gave no call 1, tags as text in the answer 1, tags as text in the thinking 1, calls of no declared tool 1, calls whose arguments are no JSON object 1; read as calls: calls without </function> 1";
    assert_eq!(markup(&odd, &tools, &m).as_deref(), Some(want));
    let mut read = crate::qwen::Markup::default();
    (read.shapes[crate::qwen::Shape::Json as usize], read.shapes[crate::qwen::Shape::Spelling as usize]) = (2, 1);
    assert_eq!(markup(&fine, &tools, &read).as_deref(), Some("read as calls: calls as JSON in the wrapper 2, names by their spelling 1"));
}

/// Where `tokens` first loop by `rule`: after how many of them, the period and the count; None if nowhere.
fn first_loop(tokens: &[u32], rule: (usize, usize)) -> Option<(usize, usize, usize)> {
    let mut r = super::repeats::Repeats::new();
    tokens.iter().enumerate().find_map(|(k, &t)| {
        r.push(t);
        r.looped(rule).map(|(period, n)| (k + 1, period, n))
    })
}

#[test]
fn a_loop_is_told_by_its_period_and_its_length() {
    use super::repeats::{LOOP_REPLY, LOOP_THINKING};
    // `start` tokens that do not repeat, then a cycle of `period` tokens `copies` times over.
    let text = |start: u32, period: u32, copies: u32| -> Vec<u32> { (0..start).map(|k| 1000 + k).chain((0..period * copies).map(|k| k % period)).collect() };
    // A loop is found at the token that makes it, by its smallest period: a cycle of 3 is also one of 6, 9 and so on.
    for period in [1, 2, 3, 37, 200] {
        let t = text(50, period, 3000 / period + 4);
        assert_eq!(first_loop(&t, LOOP_THINKING), Some((50 + period as usize + 600, period as usize, 600)), "period {period}");
        assert_eq!(first_loop(&t, LOOP_REPLY), Some((50 + period as usize + 2000, period as usize, 2000)), "period {period}");
    }
    // A period past thinking's longest is a loop of the reply's only, and one past that none.
    let t = text(50, 201, 20);
    assert_eq!((first_loop(&t, LOOP_THINKING), first_loop(&t, LOOP_REPLY)), (None, Some((50 + 201 + 2000, 201, 2000))));
    assert_eq!((first_loop(&text(0, 400, 7), LOOP_REPLY), first_loop(&text(0, 401, 20), LOOP_REPLY)), (Some((2400, 400, 2000)), None));
    // Honest repeats below the counts: one token short; a passage of 200 written three times (two copies after it),
    // and of any length written twice; 40 equal rows of a table; 600 zeros of an array, a loop in thinking only.
    let t = text(10, 5, 130);
    assert_eq!((first_loop(&t[..10 + 5 + 599], LOOP_THINKING), first_loop(&t[..10 + 5 + 600], LOOP_THINKING)), (None, Some((615, 5, 600))));
    assert_eq!(first_loop(&text(0, 200, 3), LOOP_THINKING), None);
    assert_eq!(first_loop(&text(0, 1500, 2), LOOP_REPLY), None);
    let rows: Vec<u32> = "| 0 | 0 | 0 |\n".repeat(40).bytes().map(u32::from).collect();
    assert_eq!(first_loop(&rows, LOOP_THINKING), None);
    let zeros: Vec<u32> = "0, ".repeat(600).bytes().map(u32::from).collect();
    assert_eq!((first_loop(&zeros, LOOP_REPLY), first_loop(&zeros, LOOP_THINKING).map(|l| l.1)), (None, Some(3)));
    // Near-loops: the same line numbered, and a cycle with one token changed in every fifth copy.
    let numbered: Vec<u32> = (0..2000).map(|k| format!("{k}: the same line again\n")).collect::<String>().bytes().map(u32::from).collect();
    assert_eq!(first_loop(&numbered, LOOP_REPLY), None);
    let mut t = text(0, 100, 100);
    (0..t.len()).step_by(500).for_each(|k| t[k + 7] = 5000);
    assert_eq!((first_loop(&t, LOOP_THINKING), first_loop(&t, LOOP_REPLY)), (None, None));
    let mut r = super::repeats::Repeats::new();
    (0..100_000u32).for_each(|k| r.push(k % 7));
    assert_eq!(r.looped(LOOP_REPLY), Some((7, 100_000 - 7)), "a run counts on");
    // What it costs a token where nothing repeats, as `Server::generate` asks: a push and both rules, every count
    // read. 100,000 tokens take far under a second, where one of the model's takes 8 to 25 ms.
    let t0 = std::time::Instant::now();
    let mut r = super::repeats::Repeats::new();
    for k in 0..100_000u32 {
        r.push(k.wrapping_mul(2_654_435_761)); // all of them different
        assert!(r.looped(LOOP_REPLY).is_none() && r.looped(LOOP_THINKING).is_none());
    }
    eprintln!("the guard: {:.2} us a token", t0.elapsed().as_secs_f64() * 10.0);
    assert!(t0.elapsed().as_secs_f64() < 1.0, "{:?}", t0.elapsed());
}

/// Honest text never trips the guard: the tokenizer's fixture (code, docs and Wikipedia as llama.cpp cuts them into
/// Flash-Next's tokens) and the replies of the reader's fixture.
#[test]
fn honest_text_is_no_loop() {
    use super::repeats::{LOOP_REPLY, LOOP_THINKING};
    let b = include_bytes!("../../fixtures/qwen-texts.bin");
    let word = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
    let (mut at, mut texts) = (4, vec![]);
    for _ in 0..word(0) {
        texts.push((0..word(at)).map(|k| word(at + 4 + 4 * k) as u32).collect::<Vec<u32>>());
        at += 4 + 4 * word(at);
    }
    assert!(texts.len() == 329 && at == b.len());
    let Ok(crate::json::Json::Array(replies)) = crate::json::Json::parse(include_str!("../../fixtures/qwen-replies.json")) else { panic!("qwen-replies.json") };
    for r in &replies {
        let Some(crate::json::Json::Array(reply)) = r.get("reply") else { panic!("a reply's tokens") };
        texts.push(reply.iter().map(|t| match t { crate::json::Json::Array(pair) => pair[0].number().unwrap() as u32, _ => panic!("[id, hex]") }).collect());
    }
    for (k, t) in texts.iter().enumerate() {
        assert_eq!((first_loop(t, LOOP_THINKING), first_loop(t, LOOP_REPLY)), (None, None), "text {k}");
    }
}

#[test]
fn a_web_page_is_not_answered() {
    for host in [None, Some("127.0.0.1"), Some("127.0.0.1:8080"), Some("localhost"), Some("localhost:8080"), Some("[::1]"), Some("[::1]:8080")] {
        assert_eq!(foreign(host, None), None, "{host:?}");
    }
    // A name that points at this PC, a name that only begins like its address, a port that is no number.
    for host in ["evil.example", "evil.example:8080", "127.0.0.1.evil.example", "localhost.evil.example:8080", "127.0.0.1:evil.example", "192.168.1.5:8080", "localhost:", ""] {
        assert!(foreign(Some(host), None).is_some(), "{host:?}");
    }
    // Every page has an origin: another site's, a file's or a frame's ("null"), another port's of this PC.
    for origin in ["http://evil.example", "null", "http://127.0.0.1:3000", "http://localhost:8080"] {
        assert!(foreign(Some("127.0.0.1:8080"), Some(origin)).is_some(), "{origin:?}");
    }
}
