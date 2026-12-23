//! The count of live arenas belongs to the whole process, so it is checked in one of its own, where
//! no other test reserves an arena at the same time.

use viberden_host_mem::{FastmemArena, live_arena_count};

#[test]
fn live_arena_count_follows_each_reservation_and_drop() {
    assert_eq!(live_arena_count(), 0);
    let first = FastmemArena::new(18).unwrap();
    let second = FastmemArena::new(18).unwrap();
    assert_eq!(live_arena_count(), 2);
    drop(second);
    assert_eq!(live_arena_count(), 1);
    drop(first);
    assert_eq!(live_arena_count(), 0);
}
