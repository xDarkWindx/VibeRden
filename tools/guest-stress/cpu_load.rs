//! Keeps a part of the PC busy, to see what the emulator does when other programs want the processor.
//!
//! `cpu_load <percent> <seconds> [pulse|steady]`, built with `rustc -O`. `steady` has some threads
//! work all the time, `pulse` has one thread for each logical processor work a part of every 7 to
//! 23 ms, out of step with each other. It ends by itself.

use std::hint::black_box;
use std::time::{Duration, Instant};

/// Share of the time, in thousandths, that thread `index` works.
fn share(index: usize, threads: usize, percent: usize, steady: bool) -> usize {
    if steady {
        (threads * percent * 10)
            .saturating_sub(index * 1000)
            .min(1000)
    } else {
        percent * 10
    }
}

fn work(until: Instant, x: &mut u64) {
    while Instant::now() < until {
        for _ in 0..2_000 {
            *x = black_box(x.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1));
        }
    }
}

fn run(share: usize, seed: usize, end: Instant) -> Duration {
    let mut x = seed as u64 + 1;
    let mut busy = Duration::ZERO;
    while Instant::now() < end {
        let now = Instant::now();
        let period = Duration::from_micros(7_000 + (x >> 33) % 16_000);
        let on = period * share as u32 / 1000;
        work((now + on).min(end), &mut x);
        busy += now.elapsed();
        if share < 1000 {
            std::thread::sleep((now + period).saturating_duration_since(Instant::now()));
        }
    }
    busy
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize| args.get(i).and_then(|a| a.parse::<usize>().ok());
    let (Some(percent @ 1..=100), Some(seconds)) = (number(0), number(1)) else {
        eprintln!("cpu_load <percent 1-100> <seconds> [pulse|steady]");
        std::process::exit(2);
    };
    let steady = match args.get(2).map(String::as_str) {
        None | Some("pulse") => false,
        Some("steady") => true,
        Some(other) => {
            eprintln!("unknown shape {other}: pulse or steady");
            std::process::exit(2);
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let start = Instant::now();
    let end = start + Duration::from_secs(seconds as u64);
    let workers: Vec<_> = (0..threads)
        .map(|i| (i, share(i, threads, percent, steady)))
        .filter(|&(_, share)| share > 0)
        .map(|(i, share)| std::thread::spawn(move || run(share, i, end)))
        .collect();
    let busy: Duration = workers
        .into_iter()
        .map(|w| w.join().unwrap_or_default())
        .sum();
    let took = start.elapsed().as_secs_f64() * threads as f64;
    println!(
        "cpu_load: asked {percent}%, busy {:.0}% of {threads} processors",
        busy.as_secs_f64() * 100.0 / took
    );
}
