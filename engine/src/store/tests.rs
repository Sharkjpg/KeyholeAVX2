use super::smaller;

#[test]
fn a_store_that_cannot_be_locked_takes_less_room() {
    const GB: usize = 1 << 30;
    let (mut tried, mut now) = (vec![], 24 * GB);
    while let Some(less) = smaller(24 * GB, now) {
        tried.push(less / GB);
        now = less;
    }
    assert_eq!(tried, [23, 22, 21, 20, 19, 18]); // down to three quarters of the room asked for
    assert_eq!(smaller(GB, GB), None); // one GB: nothing less to take
    assert_eq!(smaller(GB / 2, GB / 2), None);
}
