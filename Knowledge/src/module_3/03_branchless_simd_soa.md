# 3.5 Branch Prediction, SIMD Lanes & SoA Layout

> **Core Concept**: Modern CPUs achieve high throughput through **deep speculation** (pipelined branch prediction) and **wide data parallelism** (256-bit/512-bit SIMD lanes). Unpredictable branches flush 10–20 pipeline stages on every misprediction, while interleaved **Array-of-Structures (AoS)** layouts waste 75% of cache-line bandwidth and block contiguous vector loads. Turning control dependencies into **branchless data dependencies** and flipping hot data to **Structure-of-Arrays (SoA)** unlocks full cache-line utilization and single-instruction SIMD vectorization.

---

## Branch Misprediction: Turning Control Dependencies into Data Dependencies

Consider a tight loop that sums elements above a threshold:

```cpp
if (a[i] > threshold) sum += a[i];
```

Why does this exact same loop run dramatically faster on **sorted** data than on **random/unsorted** data?

- **On sorted data**: The condition `a[i] > threshold` evaluates `false` for a long unbroken run and then `true` for a long unbroken run. The CPU's branch predictor locks onto the pattern and guesses correctly almost 100% of the time, keeping the pipeline completely full.
- **On random data**: The outcome behaves like a coin flip (~50% misprediction rate). Every time the predictor guesses wrong, the CPU must **flush** all speculatively fetched and decoded instructions in flight and restart down the correct path. That recovery costs roughly **10–20 cycles**, completely dominating the tiny 1-cycle addition inside the loop:

\\[
\text{Expected Cost/Iter} = C\_{\text{work}} + p\_{\text{mispredict}} \cdot L\_{\text{flush}} \quad (L\_{\text{flush}} \approx 10\text{–}20\text{ cycles})
\\]

### The Branchless Fix (`cmov` / Vector Blend)

Rewriting the body as `sum += (v > threshold) ? v : 0.0f;` (or `sum += (a[i] > threshold) * a[i];` for integers) turns a **control dependency** into a **data dependency**:

1. The CPU always executes the exact same instruction sequence in the exact same order (typically lowering to a conditional move `cmov` or a SIMD blend instruction such as `vblendvps` / `vandps`).
2. There is no conditional jump to mispredict and **zero pipeline flushes**, so the loop runs at identical speed on sorted and unsorted data.
3. Because control flow no longer diverges per element, the compiler can **auto-vectorize** the loop across multiple SIMD lanes at once.

*(Trade-off — **when branchless backfires**: On highly predictable branches (e.g., 99% taken), a predicted jump costs almost nothing because the core speculates straight ahead, whereas `cmov` creates a data dependency that must wait for both inputs and the condition—and evaluates both arms even when one is expensive (division, cache-missing load, or function call). Worse, for guarded loads like `if (p != nullptr) sum += *p;`, making the dereference unconditional removes the safety guard and segfaults on `nullptr` unless you first redirect null pointers to a valid dummy zero address.)*

---

## AoS vs. SoA: Cache-Line Utilization & 256-Bit SIMD Lanes

Even after eliminating branch flushes, memory layout determines whether the CPU can actually feed its **256-bit AVX2** (8 × `f32`) or **512-bit AVX-512** (16 × `f32`) vector registers at full bandwidth.

Compare storing 1,000,000 particles (`float x, y, z, mass`) in two layouts when a kernel only scales `x` (`x *= s`):

| Metric (Scaling `x` over 1M Particles) | **AoS** (`Particle[N]`) | **SoA** (`xs[N], ys[N], ...`) | Hardware Impact |
| :--- | :--- | :--- | :--- |
| **Stride between consecutive `x` values** | `16 bytes` (4 floats) | `4 bytes` (unit stride) | SoA packs `x` contiguously |
| **`x` values per 64-byte cache line** | `4` of `16` floats (**25%**) | `16` of `16` floats (**100%**) | AoS wastes **75%** of cache bandwidth on unused `y, z, mass` |
| **256-bit SIMD register (`8 × f32`) load** | Needs **gather**, load+shuffle, or masked struct ops | **1 aligned vector load** (`vmovups`/`vmovaps`) | Single `vmulps` scales 8 particles in one instruction |
| **Total memory touched (1M particles)** | **16 MB** (4× cache lines) | **4 MB** (`xs[]` only) | **4× less memory traffic** on a memory-bound loop |

\\[
\text{AoS Traffic (1M particles)} = 10^6 \times 16\text{ B} = 16\text{ MB} \quad \text{vs.} \quad \text{SoA Traffic} = 10^6 \times 4\text{ B} = 4\text{ MB}
\\]

![AoS vs. SoA 64-Byte Cache-Line Utilization, 256-Bit SIMD Lanes, and Branchless Execution](../assets/branchless_simd_soa.svg)

Because a simple scaling kernel does almost zero arithmetic per byte, it is **memory-bandwidth bound**. Streaming **4 MB** instead of **16 MB**—without ever pulling `ys`, `zs`, or `masses` into L1/L2—delivers up to a **4× speedup** before SIMD arithmetic even enters the picture, and unit stride lets the compiler emit a single `vmulps` across all 8 lanes in one cycle.

*(Trade-off — **when AoS beats SoA**: For whole-record random access—reading all four fields `{x, y, z, mass}` of a single random particle `i`—AoS touches **1 cache line** while SoA triggers **4 independent cache misses** across separate arrays where the prefetcher cannot help. Rule of thumb: **AoS wins when the unit of work is the record; SoA wins when it is the column.** If you need both, **AoSoA** packs fixed-width SoA tiles (e.g., 8 particles per tile) to combine SIMD lanes with single-tile locality.)*

---

## C++20 vs. Rust Memory & Kernel Comparison

> **Predict Before You Read**: In the AoS array `std::vector<Particle>`, what is the byte distance between `&p[0].x` and `&p[1].x`? What is the byte distance between `&p.xs[0]` and `&p.xs[1]` in the SoA struct? Why does that 4× difference in stride decide whether the compiler can emit a single contiguous `vmulps`?

In AoS, `&p[1].x - &p[0].x` spans **16 bytes** (`sizeof(Particle)`), interleaving `y`, `z`, and `mass` between every `x`. In SoA, `&p.xs[1] - &p.xs[0]` is **4 bytes** (unit stride), so 8 consecutive `x` values sit back-to-back in a single 32-byte slice ready for one 256-bit SIMD load.

### C++20 (`std::span` Branchless Select & AoS vs. SoA `Particle` Layout)

```cpp
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

float sum_branchy(std::span<const float> a, float threshold) {
    float sum = 0.0f;
    for (float v : a)
        if (v > threshold) sum += v;            // unpredictable on random data
    return sum;
}

float sum_branchless(std::span<const float> a, float threshold) {
    float sum = 0.0f;
    for (float v : a)
        sum += (v > threshold) ? v : 0.0f;      // compiles to blend / cmov (auto-vectorizable)
    return sum;
}

// AoS: x is strided by 16 bytes, with y/z/mass interleaved
struct Particle {
    float x, y, z, mass;
};

void scale_x_aos(std::vector<Particle>& p, float s) {
    for (std::size_t i = 0; i < p.size(); ++i)
        p[i].x *= s;                            // touches 1 of every 4 floats (25% cache line)
}

// SoA: x values are contiguous
struct Particles {
    std::vector<float> xs, ys, zs, masses;
};

void scale_x_soa(Particles& p, float s) {
    for (float& x : p.xs)
        x *= s;                                 // unit stride -> 8-lane vmulps on AVX2
}

int main() {
    static_assert(sizeof(Particle) == 16);

    const std::vector<float> values = {1.0f, 9.0f, 2.0f, 8.0f, 3.0f, 7.0f, 4.0f, 6.0f};
    const float s_branchy = sum_branchy(values, 4.0f);
    const float s_branchless = sum_branchless(values, 4.0f);
    assert(s_branchy == 30.0f);
    assert(s_branchless == s_branchy);

    std::vector<Particle> aos(8);
    Particles soa{std::vector<float>(8), std::vector<float>(8),
                  std::vector<float>(8), std::vector<float>(8)};
    for (std::size_t i = 0; i < 8; ++i) {
        const float xi = static_cast<float>(i + 1);
        aos[i] = Particle{xi, 10.0f, 20.0f, 1.0f};
        soa.xs[i] = xi;
        soa.ys[i] = 10.0f;
        soa.zs[i] = 20.0f;
        soa.masses[i] = 1.0f;
    }

    // Verify physical stride between consecutive x elements in bytes
    const auto aos_x_stride = reinterpret_cast<std::uintptr_t>(&aos[1].x) -
                              reinterpret_cast<std::uintptr_t>(&aos[0].x);
    const auto soa_x_stride = reinterpret_cast<std::uintptr_t>(&soa.xs[1]) -
                              reinterpret_cast<std::uintptr_t>(&soa.xs[0]);
    assert(aos_x_stride == 16);  // 4 floats per stride -> 25% cache-line utilization
    assert(soa_x_stride == 4);   // 1 float per stride  -> 100% cache-line utilization

    scale_x_aos(aos, 2.0f);
    scale_x_soa(soa, 2.0f);
    for (std::size_t i = 0; i < 8; ++i) {
        assert(aos[i].x == soa.xs[i]);
    }

    std::cout << "C++ sum=" << s_branchless
              << ", AoS stride=" << aos_x_stride << "B (25% line), "
              << "SoA stride=" << soa_x_stride << "B (100% line)\n";
    return 0;
}
```

### Rust (`&[f32]` Branchless Select & `#[repr(C)]` AoS vs. SoA Layout)

```rust
use std::mem::size_of;

fn sum_branchy(a: &[f32], threshold: f32) -> f32 {
    let mut sum = 0.0f32;
    for &v in a {
        if v > threshold {
            sum += v; // unpredictable on random data
        }
    }
    sum
}

fn sum_branchless(a: &[f32], threshold: f32) -> f32 {
    let mut sum = 0.0f32;
    for &v in a {
        sum += if v > threshold { v } else { 0.0 }; // lowers to select / SIMD blend
    }
    sum
}

// AoS: x is strided by 16 bytes, with y/z/mass interleaved
#[repr(C)]
struct Particle {
    x: f32,
    y: f32,
    z: f32,
    mass: f32,
}

fn scale_x_aos(p: &mut [Particle], s: f32) {
    for item in p.iter_mut() {
        item.x *= s; // touches 1 of every 4 floats (25% cache line)
    }
}

// SoA: x values are contiguous
struct Particles {
    xs: Vec<f32>,
    ys: Vec<f32>,
    zs: Vec<f32>,
    masses: Vec<f32>,
}

fn scale_x_soa(p: &mut Particles, s: f32) {
    for x in &mut p.xs {
        *x *= s; // unit stride -> 8-lane vmulps on AVX2
    }
}

fn main() {
    assert_eq!(size_of::<Particle>(), 16);

    let values = [1.0f32, 9.0, 2.0, 8.0, 3.0, 7.0, 4.0, 6.0];
    let s_branchy = sum_branchy(&values, 4.0);
    let s_branchless = sum_branchless(&values, 4.0);
    assert_eq!(s_branchy, 30.0);
    assert_eq!(s_branchless, s_branchy);

    let mut aos: Vec<Particle> = (1..=8)
        .map(|i| Particle {
            x: i as f32,
            y: 10.0,
            z: 20.0,
            mass: 1.0,
        })
        .collect();
    let mut soa = Particles {
        xs: (1..=8).map(|i| i as f32).collect(),
        ys: vec![10.0; 8],
        zs: vec![20.0; 8],
        masses: vec![1.0; 8],
    };

    // Verify physical stride between consecutive x elements in bytes
    let aos_x_stride = (&aos[1].x as *const f32 as usize) - (&aos[0].x as *const f32 as usize);
    let soa_x_stride = (&soa.xs[1] as *const f32 as usize) - (&soa.xs[0] as *const f32 as usize);
    assert_eq!(aos_x_stride, 16); // 4 floats per stride -> 25% cache-line utilization
    assert_eq!(soa_x_stride, 4);  // 1 float per stride  -> 100% cache-line utilization

    scale_x_aos(&mut aos, 2.0);
    scale_x_soa(&mut soa, 2.0);
    for i in 0..8 {
        assert_eq!(aos[i].x, soa.xs[i]);
    }
    assert_eq!(soa.ys.len() + soa.zs.len() + soa.masses.len(), 24);

    println!(
        "Rust sum={}, AoS stride={}B (25% line), SoA stride={}B (100% line)",
        s_branchless, aos_x_stride, soa_x_stride
    );
}
```

---

## Where This Shows Up in Real Systems

- **Columnar Analytics & Query Engines (`Apache Arrow`, `DuckDB`, `ClickHouse`, `Parquet`)**: Storing tables in **SoA (columnar)** format rather than row-oriented AoS means scanning a single numeric column achieves 100% cache-line utilization, and branchless SIMD predicate filters (`>` masks) evaluate billions of rows per second at DRAM bandwidth speed.
- **Game Engines & Entity Component Systems (`Bevy`, `EnTT`, Unity DOTS)**: Physics integrators and transform systems store `Positions`, `Velocities`, and `Masses` in parallel SoA arrays so hot frame loops stream only active components through AVX2/NEON lanes without dragging cold metadata (names, textures, AI state) into L1 cache.
- **AI Kernels & GPU Warps (Bridge to Module 4)**: Deep-learning tensor operations (`PyTorch`, `Triton`, CUDA) depend on contiguous unit-stride dimensions for coalesced vector loads—and GPU **warp divergence** (`if` branches splitting 32 SIMT threads) is the exact massively parallel cousin of CPU branch misprediction!
