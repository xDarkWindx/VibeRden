//! What goes in comes out, shared parts stay shared, and a file that lies is refused.

#![expect(clippy::unwrap_used, reason = "a test")]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use viberden_state::{SaveState, StateError, StateReader, StateWriter};

#[derive(Debug, Clone, PartialEq, SaveState)]
enum Kind {
    Empty,
    Pair(u32, String),
    Named { at: [u16; 3], more: Option<i64> },
}

#[derive(Debug, Default, SaveState)]
struct Counter {
    value: u64,
    #[state(skip, reason = "only a statistic")]
    seen: u32,
}

#[derive(Clone)]
struct Sink(&'static str);

#[derive(SaveState)]
struct Service {
    kinds: Vec<Kind>,
    by_id: BTreeMap<u32, (bool, f32)>,
    counter: Arc<Mutex<Counter>>,
    ticks: Arc<AtomicU64>,
    #[state(host, reason = "belongs to the program")]
    sink: Sink,
}

fn service(counter: &Arc<Mutex<Counter>>) -> Service {
    Service {
        kinds: vec![
            Kind::Empty,
            Kind::Pair(7, "seven".to_owned()),
            Kind::Named {
                at: [1, 2, 3],
                more: Some(-4),
            },
        ],
        by_id: BTreeMap::from([(1, (true, 0.5)), (9, (false, -2.0))]),
        counter: Arc::clone(counter),
        ticks: Arc::new(AtomicU64::new(11)),
        sink: Sink("old"),
    }
}

fn file_of(values: &[&dyn SaveIt]) -> Vec<u8> {
    let mut w = StateWriter::new();
    for value in values {
        value.save_it(&mut w);
    }
    w.finish()
}

trait SaveIt {
    fn save_it(&self, w: &mut StateWriter);
}
impl<T: SaveState> SaveIt for T {
    fn save_it(&self, w: &mut StateWriter) {
        self.save(w).unwrap();
    }
}

#[test]
fn two_services_that_share_a_part_share_it_again() {
    let counter = Arc::new(Mutex::new(Counter { value: 5, seen: 9 }));
    let (one, two) = (service(&counter), service(&counter));
    let file = file_of(&[&one, &two]);
    let mut r = StateReader::new(&file).unwrap();
    r.give(Sink("new"));
    let (a, b) = (
        Service::load(&mut r).unwrap(),
        Service::load(&mut r).unwrap(),
    );
    r.finish().unwrap();
    assert_eq!(a.kinds, one.kinds);
    assert_eq!(b.by_id, two.by_id);
    assert_eq!(a.sink.0, "new");
    assert!(Arc::ptr_eq(&a.counter, &b.counter));
    assert!(!Arc::ptr_eq(&a.ticks, &b.ticks));
    let counter = a.counter.lock().unwrap();
    assert_eq!((counter.value, counter.seen), (5, 0));
}

#[test]
fn restoring_fills_the_part_that_others_hold() {
    let saved = Arc::new(Mutex::new(Counter { value: 5, seen: 9 }));
    let file = file_of(&[&service(&saved), &service(&saved)]);
    let held = Arc::new(Mutex::new(Counter { value: 1, seen: 2 }));
    let mut there = service(&held);
    let ticks = Arc::clone(&there.ticks);
    ticks.store(0, Ordering::Relaxed);
    let mut r = StateReader::new(&file).unwrap();
    r.give(Sink("new"));
    there.restore(&mut r).unwrap();
    let next = Service::load(&mut r).unwrap();
    assert!(Arc::ptr_eq(&next.counter, &held));
    assert_eq!(ticks.load(Ordering::Relaxed), 11);
    assert_eq!(there.sink.0, "old");
    let held = held.lock().unwrap();
    assert_eq!((held.value, held.seen), (5, 2));
}

#[test]
fn every_shorter_file_is_refused() {
    let counter = Arc::new(Mutex::new(Counter::default()));
    let file = file_of(&[&service(&counter)]);
    for len in 0..file.len() {
        let read = StateReader::new(file.get(..len).unwrap()).and_then(|mut r| {
            r.give(Sink("new"));
            Service::load(&mut r).map(drop)
        });
        assert!(read.is_err(), "{len} of {} bytes were enough", file.len());
    }
}

mod later {
    use viberden_state::SaveState;

    #[derive(Debug, SaveState)]
    pub(super) struct Counter {
        value: u64,
        pub(super) added: u8,
    }
}

#[test]
fn a_type_that_changed_since_is_named() {
    let file = file_of(&[&Counter { value: 5, seen: 9 }]);
    let mut r = StateReader::new(&file).unwrap();
    let err = later::Counter::load(&mut r).map(|c| c.added).unwrap_err();
    assert_eq!(err, StateError::LayoutChanged("Counter".to_owned()));
}

#[test]
fn a_length_beyond_the_file_is_refused_before_any_room_is_made() {
    let mut w = StateWriter::new();
    w.put_len(usize::MAX);
    let file = w.finish();
    let mut r = StateReader::new(&file).unwrap();
    assert!(matches!(
        Vec::<u64>::load(&mut r),
        Err(StateError::TooLong(_))
    ));
}

#[test]
fn a_name_that_the_program_does_not_have_is_refused() {
    let mut w = StateWriter::new();
    w.know_names(&["nvdrv:a", "made up"]);
    "nvdrv:a".save(&mut w).unwrap();
    "made up".save(&mut w).unwrap();
    // The writer refuses as well, before there is a file that nobody can load.
    assert!("of another program".save(&mut w).is_err());
    let file = w.finish();
    let mut r = StateReader::new(&file).unwrap();
    r.know_names(&["nvdrv", "nvdrv:a"]);
    assert_eq!(<&'static str>::load(&mut r).unwrap(), "nvdrv:a");
    assert!(<&'static str>::load(&mut r).is_err());
}

#[test]
fn the_fields_that_are_not_the_same_are_named() {
    let state = |value| {
        let mut w = StateWriter::to_compare();
        7_u64.save(&mut w).unwrap();
        Counter { value, seen: 3 }.save(&mut w).unwrap();
        w
    };
    let file = state(1).finish();
    assert_eq!(state(1).differences(&file), []);
    let found = state(2).differences(&file);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].0.ends_with("Counter.value"), "{found:?}");
    assert_eq!(found[0].1, 1);
    // A state that ends early is not the same either.
    let cut_off = &file[..file.len() - 1];
    assert_eq!(state(1).differences(cut_off), [("the length", 1)]);
}
