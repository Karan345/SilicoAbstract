# 3.4 False Sharing, Alignment & Cache Coherency

> **Core Concept**: Cache coherency operates on **whole 64-byte cache lines**, never on individual variables. When two CPU cores write to completely unrelated variables (`a` and `b`) that happen to share the same cache line, MESI invalidation ping-pongs the line back and forth across cores—turning ~1 ns L1 hits into tens or hundreds of cycles of coherence traffic and killing multi-core scaling.

---

## Why Independent Variables Still Serialize: The MESI Ping-Pong

Suppose `Core 0` increments `counter_a` in a tight loop while `Core 1` increments `counter_b`. Logically, the two threads share **zero data**. Physically, if `a` and `b` sit side by side in a 16-byte struct, they occupy the **same 64-byte cache line**, and each core's private L1 cache holds a copy of that entire line.

Under an invalidation-based coherence protocol such as **MESI** (*Modified, Exclusive, Shared, Invalid*), a core may only write to a cache line when it owns that line exclusively in the **Modified (`M`)** or **Exclusive (`E`)** state. Here is the exact hardware sequence on a write to `a`:

1. **Store attempt on Core 0**: Core 0 executes a store to `a`, sees its L1 copy is in **Shared (`S`)** (or **Invalid (`I`)**), and stalls because it does not own the line.
2. **Read-For-Ownership (RFO)**: Core 0 broadcasts an RFO / invalidate request onto the interconnect (via bus snoop or shared L3 directory).
3. **Invalidation on Core 1**: Core 1's L1 matches the line's tag and transitions its entire copy—including `b`!—to **Invalid (`I`)**. If Core 1's copy was **Modified (`M`)**, Core 1 must first forward or write back the dirty line so its latest update to `b` is not lost.
4. **Ownership granted**: Core 1 acknowledges, Core 0 moves the line to **Modified (`M`)**, and the store to `a` completes.
5. **The ping-pong**: On the very next instruction, Core 1 tries to store to `b`. Its valid bit for that line is cleared (`I`), so it takes a **write miss**, issues an RFO back to Core 0, forces Core 0 to flush & invalidate, and grabs ownership back—repeating every single iteration!

![False Sharing MESI Ping-Pong vs. 64-Byte Cache-Line Isolation](../assets/false_sharing_mesi.svg)

Instead of ~4-cycle (~1 ns) local L1 hits, every increment pays a full inter-core coherence transaction (**40–200+ cycles** across L3 or cross-socket interconnects):

\\[
\text{Effective Cost/Op} \approx L\_{\text{coherence}} \gg L\_{\text{L1}} \implies \text{Speedup}(2\text{ cores}) < 1\times \text{ (slower than 1 core!)}
\\]

*(Note: **Read-only sharing** is completely free—when Core 0 loads the line first it gets **Exclusive (`E`)**, Core 1's read transitions both copies to **Shared (`S`)**, and both cores hit L1 indefinitely with zero invalidations. False sharing requires **at least one writer**.)*

---

## The Memory-Layout Fix: Pad Each Writer to Its Own Cache Line

To stop false sharing, separate independently mutated fields onto **distinct cache lines** using explicit 64-byte alignment:
- **C++20**: `alignas(64)` on each field (or `alignas(std::hardware_destructive_interference_size)` from `<new>` when targeting portable ABI settings).
- **Rust**: wrap each hot atomic in a `#[repr(align(64))]` newtype (`struct Padded(AtomicU64)`).

*(Hardware note: x86-64 CPUs use 64-byte cache lines, while Apple Silicon M-series and some ARM64 servers use **128-byte** cache lines—or spatial adjacent-line prefetchers on x86 can pull pairs of 64-byte lines! Production crates like `crossbeam_utils::CachePadded` align to 128 bytes on those architectures.)*

---

## C++20 vs. Rust Memory Comparison

> **Predict Before You Read**: Adding `alignas(64)` / `#[repr(align(64))]` inflates our two-counter struct from **16 bytes** to **128 bytes** (`8×` larger in RAM!). Why is intentionally "wasting" 112 bytes of padding actually a massive performance win under multi-threaded writes?

Because those 112 bytes of padding guarantee `(addr(a) / 64) != (addr(b) / 64)`. Core 0 keeps Cache Line 0 permanently in **Modified (`M`)** and Core 1 keeps Cache Line 1 permanently in **Modified (`M`)**—eliminating 100% of cross-core RFO invalidations!

### C++20 (`alignas(64)` Cache-Line Isolation & Two-Thread Verification)

```cpp
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <new>
#include <thread>

struct UnpaddedCounters {
    std::atomic<uint64_t> a{0};
    std::atomic<uint64_t> b{0};
};

struct PaddedCounters {
    alignas(64) std::atomic<uint64_t> a{0};
    alignas(64) std::atomic<uint64_t> b{0};
};

int main() {
    static_assert(sizeof(UnpaddedCounters) == 16);
    static_assert(sizeof(PaddedCounters) == 128);
    static_assert(alignof(PaddedCounters) == 64);
    static_assert(offsetof(PaddedCounters, b) == 64);

    // Align the unpadded instance to 64B so `a` and `b` deterministically share one cache line
    alignas(64) UnpaddedCounters unpadded;
    PaddedCounters padded;

    const auto u_line_a = reinterpret_cast<std::uintptr_t>(&unpadded.a) / 64;
    const auto u_line_b = reinterpret_cast<std::uintptr_t>(&unpadded.b) / 64;
    assert(u_line_a == u_line_b);  // Same 64B cache line -> false sharing!

    const auto p_line_a = reinterpret_cast<std::uintptr_t>(&padded.a) / 64;
    const auto p_line_b = reinterpret_cast<std::uintptr_t>(&padded.b) / 64;
    assert(p_line_a != p_line_b);  // Distinct 64B cache lines -> isolated!

    constexpr uint64_t ITERS = 500'000;
    {
        std::thread t0([&] {
            for (uint64_t i = 0; i < ITERS; ++i)
                padded.a.fetch_add(1, std::memory_order_relaxed);
        });
        std::thread t1([&] {
            for (uint64_t i = 0; i < ITERS; ++i)
                padded.b.fetch_add(1, std::memory_order_relaxed);
        });
        t0.join();
        t1.join();
    }

    assert(padded.a.load() == ITERS);
    assert(padded.b.load() == ITERS);

    std::cout << "C++ Unpadded=" << sizeof(UnpaddedCounters) << "B (same line), "
              << "Padded=" << sizeof(PaddedCounters) << "B (offset b="
              << offsetof(PaddedCounters, b) << "B, isolated)\n";
    return 0;
}
```

### Rust (`#[repr(align(64))]` Newtype Wrapper & Scoped Threads)

```rust
use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

struct UnpaddedCounters {
    a: AtomicU64,
    b: AtomicU64,
}

#[repr(align(64))]
struct Aligned64<T>(T);

#[repr(align(64))]
struct Padded(AtomicU64);

struct PaddedCounters {
    a: Padded,
    b: Padded,
}

fn main() {
    assert_eq!(size_of::<UnpaddedCounters>(), 16);
    assert_eq!(size_of::<PaddedCounters>(), 128);
    assert_eq!(align_of::<PaddedCounters>(), 64);
    assert_eq!(offset_of!(PaddedCounters, b), 64);

    let unpadded = Aligned64(UnpaddedCounters {
        a: AtomicU64::new(0),
        b: AtomicU64::new(0),
    });
    let padded = PaddedCounters {
        a: Padded(AtomicU64::new(0)),
        b: Padded(AtomicU64::new(0)),
    };

    // Unpadded `a` and `b` share the exact same 64B cache line
    let u_line_a = (&unpadded.0.a as *const AtomicU64 as usize) / 64;
    let u_line_b = (&unpadded.0.b as *const AtomicU64 as usize) / 64;
    assert_eq!(u_line_a, u_line_b);

    // Padded `a` and `b` live on guaranteed distinct 64B cache lines
    let p_line_a = (&padded.a.0 as *const AtomicU64 as usize) / 64;
    let p_line_b = (&padded.b.0 as *const AtomicU64 as usize) / 64;
    assert_ne!(p_line_a, p_line_b);

    const ITERS: u64 = 500_000;
    thread::scope(|s| {
        s.spawn(|| {
            for _ in 0..ITERS {
                padded.a.0.fetch_add(1, Ordering::Relaxed);
            }
        });
        s.spawn(|| {
            for _ in 0..ITERS {
                padded.b.0.fetch_add(1, Ordering::Relaxed);
            }
        });
    });

    assert_eq!(padded.a.0.load(Ordering::Relaxed), ITERS);
    assert_eq!(padded.b.0.load(Ordering::Relaxed), ITERS);

    println!(
        "Rust Unpadded={}B (same line), Padded={}B (offset b={}B, isolated)",
        size_of::<UnpaddedCounters>(),
        size_of::<PaddedCounters>(),
        offset_of!(PaddedCounters, b)
    );
}
```

---

## Where This Shows Up in Real Systems

- **Lock-free SPSC Ring Buffers (Ch 1.3 revisited!)**: In high-throughput networking (`io_uring`, DPDK) and audio engines, the producer thread mutates `tail` while the consumer thread mutates `head`. Putting `head` and `tail` on **separate 64/128-byte cache lines** prevents the producer and consumer from invalidating each other's L1 cache on every packet!
- **Per-core metrics & sharded allocators (`jemalloc`, `mimalloc`, Linux `percpu`)**: High-frequency telemetry counters and thread-local allocator bins pad each core's slot to a full cache line so 64 cores increment counters in parallel with zero coherence stalls.
- **LMAX Disruptor & Rust `crossbeam`**: Both explicitly pad sequence cursors (`CachePadded<AtomicUsize>`) to eliminate false sharing across worker threads.
