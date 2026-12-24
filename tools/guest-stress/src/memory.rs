//! Mappings and permissions that change while other cores use the pages beside them, and service
//! sessions opened and closed by many threads.

use core::sync::atomic::{AtomicU64, Ordering::*};

use crate::{Test, fail, running, same_priority, svc};

const HEAP: u64 = 0x200_0000;
const PART: u64 = 0x1_0000;
const PAGE: u64 = 0x1000;
const OWNERS: usize = 10;
const READ_ONLY: u64 = 1;
const READ_WRITE: u64 = 3;
const INFO_STACK_REGION: u64 = 14;
const INFO_STACK_REGION_SIZE: u64 = 15;

static HEAP_BASE: AtomicU64 = AtomicU64::new(0);

pub fn prepare_heap() {
    match svc::set_heap_size(HEAP) {
        Ok(base) => HEAP_BASE.store(base, Relaxed),
        Err(rc) => fail("set_heap_size", rc.into(), HEAP),
    }
}

fn word(addr: u64) -> *mut u64 {
    addr as *mut u64
}

fn fill(base: u64, value: u64) {
    for i in 0..PART / 64 {
        // SAFETY: the part belongs to the calling thread and is mapped for writing.
        unsafe { word(base + i * 64).write_volatile(value ^ i) };
    }
}

fn check(base: u64, value: u64, what: &'static str) {
    for i in 0..PART / 64 {
        // SAFETY: the part belongs to the calling thread and is mapped.
        let got = unsafe { word(base + i * 64).read_volatile() };
        if got != value ^ i {
            fail(what, got, value ^ i);
            return;
        }
    }
}

fn expect(rc: u32, what: &'static str, detail: u64) {
    if rc != 0 {
        fail(what, rc.into(), detail);
    }
}

pub const PAGES: Test = Test {
    name: "pages",
    threads: 20,
    priority: same_priority,
    prepare: || {
        let base = HEAP_BASE.load(Relaxed);
        for id in OWNERS..20 {
            fill(base + id as u64 * PART, id as u64);
        }
    },
    body: |me| {
        let mine = HEAP_BASE.load(Relaxed) + me.id as u64 * PART;
        if me.id >= OWNERS {
            // Never changes, though the pages beside it do.
            while running() {
                check(mine, me.id as u64, "a page beside a mapping changed");
                me.count();
                svc::sleep(0);
            }
            return;
        }
        let region = svc::get_info(INFO_STACK_REGION);
        let middle = region + svc::get_info(INFO_STACK_REGION_SIZE) / 2;
        let mirror = (middle & !(PART - 1)) + me.id as u64 * PART * 2;
        let mut value = me.random();
        fill(mine, value);
        while running() {
            value = me.random();
            fill(mine, value);
            me.step(1, mine);
            let at = me.below(8) as u64 * PAGE;
            expect(
                svc::set_memory_permission(mine + at, PAGE, READ_ONLY),
                "read only",
                at,
            );
            check(mine, value, "lost when the page became read only");
            expect(
                svc::set_memory_permission(mine + at, PAGE, READ_WRITE),
                "read and write",
                at,
            );
            me.step(2, mine);
            expect(svc::set_memory_attribute(mine, PART, 8, 8), "uncached", 0);
            expect(svc::set_memory_attribute(mine, PART, 8, 0), "cached", 0);
            me.step(3, mirror);
            let rc = svc::map_memory(mirror, mine, PART);
            expect(rc, "map_memory", mirror);
            if rc == 0 {
                check(mirror, value, "the mirror shows other bytes");
                value = !value;
                fill(mirror, value);
                expect(
                    svc::unmap_memory(mirror, mine, PART),
                    "unmap_memory",
                    mirror,
                );
            }
            check(mine, value, "a write through the mirror was lost");
            me.count();
            svc::sleep(0);
        }
        check(mine, value, "changed at the end");
    },
    check: |_| {},
};

/// A request without buffers to the service manager; the words after the two of the header.
fn request(session: u32, command: u32, pid: bool, name: &[u8; 8], answer: &mut [u32; 16]) -> u32 {
    let block = svc::tls() as *mut u32;
    let start = if pid { 8 } else { 4 };
    // SAFETY: the first 0x100 bytes of the thread's block are the message.
    unsafe {
        for i in 0..64 {
            block.add(i).write_volatile(0);
        }
        block.write_volatile(4);
        block.add(1).write_volatile(10 | u32::from(pid) << 31);
        if pid {
            block.add(2).write_volatile(1);
        }
        block
            .add(start)
            .write_volatile(u32::from_le_bytes(*b"SFCI"));
        block.add(start + 2).write_volatile(command);
        block.add(start + 4).cast::<[u8; 8]>().write_volatile(*name);
        let rc = svc::send_sync_request(session.into());
        for (i, a) in answer.iter_mut().enumerate() {
            *a = block.add(i).read_volatile();
        }
        rc
    }
}

pub const SERVICES: Test = Test {
    name: "services",
    threads: 16,
    priority: same_priority,
    prepare: crate::nothing,
    body: |me| {
        let mut answer = [0u32; 16];
        while running() {
            me.step(1, 0);
            let session = match svc::connect_to_named_port(b"sm:\0\0\0\0\0") {
                Ok(session) => session,
                Err(rc) => {
                    fail("connect_to_named_port", rc.into(), 0);
                    return;
                }
            };
            me.step(2, session.into());
            expect(
                request(session, 0, true, &[0; 8], &mut answer),
                "register client",
                0,
            );
            for _ in 0..4 {
                me.step(3, session.into());
                let rc = request(session, 1, false, b"time:u\0\0", &mut answer);
                expect(rc, "get service", 0);
                // One moved handle, behind the word that says so.
                let service = answer[3];
                if answer[2] != 1 << 5 || service == 0 {
                    fail("answer without a session", answer[2].into(), service.into());
                    continue;
                }
                expect(
                    svc::close_handle(service.into()),
                    "close service",
                    service.into(),
                );
                me.count();
                me.maybe_rest();
            }
            expect(
                svc::close_handle(session.into()),
                "close session",
                session.into(),
            );
        }
    },
    check: |_| {},
};
