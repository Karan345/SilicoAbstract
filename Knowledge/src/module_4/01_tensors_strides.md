# 4.1 Contiguous Tensors, Strides & Zero-Copy Views

> **Core Concept**: An N-dimensional tensor in PyTorch, NumPy, `ggml`, or Candle is **never** a nested pointer-to-pointer grid in memory. It is a **flat 1D buffer** paired with lightweight metadata—`(shape, strides, offset)`. That single indirection makes `transpose()`, `slice()`, and `broadcast()` run in \\( O(1) \\) time with **zero memory copies**, while exposing why `is_contiguous()` and `NHWC` (channels-last) strides govern SIMD and Tensor Core throughput.

---

## Flat 1D Storage & The Stride Address Formula

Consider a \\( 2 \times 3 \\) matrix stored contiguously in row-major (**C-contiguous**) order inside a flat 1D buffer `[0, 1, 2, 3, 4, 5]`:

- **Shape**: `(2, 3)`
- **Strides** (in elements): `(3, 1)` — stepping down one row jumps `3` elements; stepping right one column jumps `1` element.
- **Offset**: `0`

Mapping any logical coordinate \\( (r, c) \\) to its physical buffer index is a single dot product:

\\[
\text{index}(r, c) = \text{offset} + r \cdot \text{stride}\_r + c \cdot \text{stride}\_c
\\]

For `(2, 3)` with strides `(3, 1)` and offset `0`, element `(1, 2)` maps to \\( 0 + 1 \cdot 3 + 2 \cdot 1 = 5 \\).

---

## Zero-Copy Views: `transpose()`, `slice()`, and `broadcast()`

Because the physical buffer is decoupled from the `(shape, strides, offset)` view descriptor, three fundamental tensor operations allocate **zero bytes** and copy **zero elements**:

| Operation on `A` (`shape (2, 3)`, `strides (3, 1)`, `offset 0`) | Resulting `shape` | Resulting `strides` | Resulting `offset` | Contiguous? | What Actually Happened |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`A.transpose()`** | `(3, 2)` | `(1, 3)` | `0` | **No** (`F`-contiguous) | Swapped shape & stride axes; inner row step now jumps `3` elements |
| **`A[1:]`** (skip first row) | `(1, 3)` | `(3, 1)` | `3` | **Yes** | Shifted offset by \\( 1 \cdot 3 = 3 \\); remaining row is contiguous |
| **`A[:, 1:3]`** (sub-window) | `(2, 2)` | `(3, 1)` | `1` | **No** | Offset `+1`, same row stride `3`, leaving a 1-element gap between rows |
| **`broadcast_row(b, R)`** (`b` shape `(3,)`) | `(R, 3)` | **`(0, 1)`** | `0` | **No** (aliased) | **Zero stride** (`0`) means *"don't move"*—every row reads the same 3 floats |

### Why `transpose()` Hurts Row-Wise Cache Locality

After `A.transpose()`, the view shares the exact same storage, `is_contiguous()` flips to `False`, and iterating row-by-row visits physical indices `0, 3`, then `1, 4`, then `2, 5`. On a large matrix (say \\( 4096 \times 4096 \\)), jumping `stride_c = 4096` floats (`16 KB`) on every inner step lands on a brand-new cache line per element and defeats hardware prefetching.

- Iterating **column-by-column** over the transposed view is sequential (**F-contiguous** / column-major).
- If downstream kernels require fast row-wise SIMD streaming, calling `.contiguous()` (PyTorch) or `np.ascontiguousarray()` (NumPy) performs an explicit \\( O(n) \\) copy into a fresh buffer with row-major strides `(2, 1)`.
- **`.view()` vs. `.reshape()`**: In PyTorch, `A.transpose(0, 1).view(-1)` raises a `RuntimeError` because `.view()` **guarantees** a zero-copy alias and no single stride can step through `0, 3, 1, 4, 2, 5`. By contrast, `.reshape(-1)` tries a view first and silently falls back to an \\( O(n) \\) `.contiguous()` copy when strides are incompatible—use `.view()` when you demand aliasing and `.reshape()` when you only need the values.

### Zero-Stride Broadcasts & Negative-Stride Reversals

When you add a 1D bias vector `b` of shape `(3,)` to every row of an `(R, 3)` matrix, frameworks do **not** materialize `R` copies of `b` in RAM. Instead, they construct a view of shape `(R, 3)` with **strides `(0, 1)`**:

\\[
\text{index}(r, c) = \text{offset} + r \cdot 0 + c \cdot 1 = \text{offset} + c
\\]

A stride of `0` literally tells the address formula *"do not advance the pointer along this axis."* Because all `R` rows alias the same physical `b[c]`, allowing an in-place `view += 1` would hit each address `R` times—adding `+R` in serial code, losing updates/racing in parallel or SIMD code, and silently mutating `b`. That is why NumPy marks `broadcast_to` **read-only** and PyTorch rejects in-place writes on expanded views with overlapping memory (requiring `.clone()` or `.contiguous()` first).

*(Similarly, a **negative stride** reverses `[10, 20, 30, 40]` in \\( O(1) \\) with zero copies by setting `shape=(4,)`, `stride=(-1,)`, `offset=3` so \\( \text{index}(i) = 3 + i \cdot (-1) \\) reads `40, 30, 20, 10`—how NumPy `a[::-1]` works! PyTorch intentionally disallows negative strides, so `torch.flip` copies and `torch.from_numpy` rejects reversed NumPy arrays until copied.)*

![Zero-Copy Tensor Views (Transpose, Slice, Zero-Stride Broadcast) and NCHW vs NHWC Memory Layout](../assets/tensor_strides_views.svg)

---

## `NHWC` vs. `NCHW`: Why Channels-Last Wins on Tensor Cores & AVX2

For a 4D vision tensor of shape `(Batch N, Height H, Width W, Channels C)`, memory layout dictates whether a per-pixel channel dot-product (such as a \\( 1 \times 1 \\) convolution) hits one cache line or misses on every channel:

- **`NCHW` (channels-first)**: Strides are `(C·H·W, H·W, W, 1)`. The `C` channels belonging to a single pixel `(n, y, x)` sit **`H · W` elements apart** in memory—strided access with poor cache-line utilization.
- **`NHWC` (channels-last)**: Strides are `(H·W·C, W·C, C, 1)`. All `C` channels of pixel `(n, y, x)` sit **adjacent with stride `1`**, turning a pixel's channel dot-product into a single contiguous vector load for **AVX2** or **NVIDIA Tensor Core** GEMM tiles (especially fast when `C` and output channels `K` are multiples of 8).

*(Zero-copy metadata insight: In PyTorch, `memory_format=torch.channels_last` keeps the **logical `(N, C, H, W)` shape** intact and only permutes the **strides** to `(H·W·C, 1, W·C, C)`—proof that memory layout is pure stride math!)*

---

## C++20 vs. Rust Memory Comparison

> **Predict Before You Read**: In `TensorView2D`, calling `slice(0, 2, 1, 3)` on a \\( 2 \times 3 \\) matrix produces a \\( 2 \times 2 \\) view with `stride_r = 3` and `stride_c = 1`, while calling `slice(1, 2, 0, 3)` produces a \\( 1 \times 3 \\) view with `stride_r = 3` and `stride_c = 1`. Why is the `1 × 3` slice **contiguous**, while the `2 × 2` slice is **not**?

When `rows == 1`, the row stride `stride_r` is never added (there is no second row to jump to!), so a `1 × 3` slice with `stride_c == 1` is 100% contiguous. In the `2 × 2` slice, `rows == 2 > 1` and `stride_r == 3 != cols (2)`, leaving an unreferenced 1-element gap in memory between row `0` and row `1`.

### C++20 (`std::span<const T>` Zero-Copy `TensorView2D` & `NHWC`/`NCHW` Strides)

```cpp
#include <array>
#include <cassert>
#include <cstddef>
#include <iostream>
#include <span>
#include <utility>

template <class T>
struct TensorView2D {
    std::span<const T> data;
    std::size_t rows, cols, stride_r, stride_c, offset;

    const T& at(std::size_t r, std::size_t c) const {
        return data[offset + r * stride_r + c * stride_c];
    }

    bool is_contiguous() const {
        if (rows == 0 || cols == 0) return true;
        return (cols <= 1 || stride_c == 1) && (rows <= 1 || stride_r == cols);
    }

    TensorView2D transpose() const {
        auto v = *this;
        std::swap(v.rows, v.cols);
        std::swap(v.stride_r, v.stride_c);
        return v;
    }

    TensorView2D slice(std::size_t r0, std::size_t r1,
                       std::size_t c0, std::size_t c1) const {
        auto v = *this;
        v.rows = r1 - r0;
        v.cols = c1 - c0;
        v.offset += r0 * stride_r + c0 * stride_c;
        return v;
    }

    TensorView2D broadcast_row(std::size_t n) const {  // requires rows == 1
        assert(rows == 1);
        auto v = *this;
        v.rows = n;
        v.stride_r = 0;
        return v;
    }
};

int main() {
    const std::array<int, 6> buf = {0, 1, 2, 3, 4, 5};
    const TensorView2D<int> mat{buf, 2, 3, 3, 1, 0};
    assert(mat.is_contiguous());
    assert(mat.at(1, 2) == 5);

    // 1. O(1) zero-copy transpose: shape (3, 2), strides (1, 3)
    const auto mat_t = mat.transpose();
    assert(!mat_t.is_contiguous());
    assert(mat_t.rows == 3 && mat_t.cols == 2);
    assert(&mat_t.at(2, 1) == &mat.at(1, 2));  // Identical physical address!

    // 2. O(1) zero-copy slices: A[1:] is contiguous, A[:, 1:3] is strided
    const auto row1 = mat.slice(1, 2, 0, 3);
    assert(row1.is_contiguous() && row1.offset == 3 && row1.at(0, 2) == 5);
    const auto sub = mat.slice(0, 2, 1, 3);
    assert(!sub.is_contiguous() && sub.offset == 1 && sub.at(1, 0) == 4);

    // 3. O(1) zero-stride broadcast: all 4 rows alias the same 3 bias elements
    const std::array<int, 3> bias_buf = {10, 20, 30};
    const TensorView2D<int> bias{bias_buf, 1, 3, 3, 1, 0};
    const auto bcast = bias.broadcast_row(4);
    assert(!bcast.is_contiguous() && bcast.stride_r == 0);
    assert(&bcast.at(0, 1) == &bcast.at(3, 1) && bcast.at(3, 1) == 20);

    // 4. 4D channel stride comparison for (N=1, H=32, W=32, C=64)
    constexpr std::size_t H = 32, W = 32;
    constexpr std::size_t nchw_channel_stride = H * W;  // 1024 elements apart
    constexpr std::size_t nhwc_channel_stride = 1;      // contiguous!
    static_assert(nchw_channel_stride == 1024 && nhwc_channel_stride == 1);

    std::cout << "C++ TensorView2D size=" << sizeof(mat) << "B, "
              << "mat_t(2,1)=" << mat_t.at(2, 1) << ", "
              << "NCHW c_stride=" << nchw_channel_stride
              << " vs NHWC c_stride=" << nhwc_channel_stride << "\n";
    return 0;
}
```

### Rust (`&'a [T]` Borrow-Checked Zero-Copy `TensorView2D` & Stride Checks)

```rust
use std::mem::size_of;

#[derive(Clone, Copy)]
struct TensorView2D<'a, T> {
    data: &'a [T],
    rows: usize,
    cols: usize,
    stride_r: usize,
    stride_c: usize,
    offset: usize,
}

impl<'a, T> TensorView2D<'a, T> {
    fn at(&self, r: usize, c: usize) -> &'a T {
        &self.data[self.offset + r * self.stride_r + c * self.stride_c]
    }

    fn is_contiguous(&self) -> bool {
        if self.rows == 0 || self.cols == 0 {
            return true;
        }
        (self.cols <= 1 || self.stride_c == 1) && (self.rows <= 1 || self.stride_r == self.cols)
    }

    fn transpose(&self) -> Self {
        Self {
            rows: self.cols,
            cols: self.rows,
            stride_r: self.stride_c,
            stride_c: self.stride_r,
            ..*self
        }
    }

    fn slice(&self, r0: usize, r1: usize, c0: usize, c1: usize) -> Self {
        Self {
            rows: r1 - r0,
            cols: c1 - c0,
            offset: self.offset + r0 * self.stride_r + c0 * self.stride_c,
            ..*self
        }
    }

    fn broadcast_row(&self, n: usize) -> Self {
        assert_eq!(self.rows, 1);
        Self {
            rows: n,
            stride_r: 0,
            ..*self
        }
    }
}

fn main() {
    let buf = [0, 1, 2, 3, 4, 5];
    let mat = TensorView2D {
        data: &buf,
        rows: 2,
        cols: 3,
        stride_r: 3,
        stride_c: 1,
        offset: 0,
    };
    assert!(mat.is_contiguous());
    assert_eq!(*mat.at(1, 2), 5);

    // 1. O(1) zero-copy transpose: shape (3, 2), strides (1, 3)
    let mat_t = mat.transpose();
    assert!(!mat_t.is_contiguous());
    assert_eq!((mat_t.rows, mat_t.cols), (3, 2));
    assert!(std::ptr::eq(mat_t.at(2, 1), mat.at(1, 2))); // Identical physical address!

    // 2. O(1) zero-copy slices: A[1:] is contiguous, A[:, 1:3] is strided
    let row1 = mat.slice(1, 2, 0, 3);
    assert!(row1.is_contiguous() && row1.offset == 3 && *row1.at(0, 2) == 5);
    let sub = mat.slice(0, 2, 1, 3);
    assert!(!sub.is_contiguous() && sub.offset == 1 && *sub.at(1, 0) == 4);

    // 3. O(1) zero-stride broadcast: all 4 rows alias the same 3 bias elements
    let bias_buf = [10, 20, 30];
    let bias = TensorView2D {
        data: &bias_buf,
        rows: 1,
        cols: 3,
        stride_r: 3,
        stride_c: 1,
        offset: 0,
    };
    let bcast = bias.broadcast_row(4);
    assert!(!bcast.is_contiguous() && bcast.stride_r == 0);
    assert!(std::ptr::eq(bcast.at(0, 1), bcast.at(3, 1)) && *bcast.at(3, 1) == 20);

    // Notice Rust's borrow checker enforces read-only `&[T]` on zero-stride views automatically!
    const H: usize = 32;
    const W: usize = 32;
    let nchw_channel_stride = H * W;
    let nhwc_channel_stride = 1usize;
    assert_eq!((nchw_channel_stride, nhwc_channel_stride), (1024, 1));

    println!(
        "Rust TensorView2D size={}B, mat_t(2,1)={}, NCHW c_stride={} vs NHWC c_stride={}",
        size_of::<TensorView2D<i32>>(),
        mat_t.at(2, 1),
        nchw_channel_stride,
        nhwc_channel_stride
    );
}
```

---

## Where This Shows Up in Real Systems

- **PyTorch (`ATen::TensorImpl`), NumPy (`ndarray`), & Rust `candle`**: Every tensor object stores a pointer to a shared ref-counted `Storage` plus `(sizes, strides, storage_offset)`. That is why `.view()` raises an error on a transposed tensor until you call `.contiguous()` (while `.reshape()` silently copies when strides cannot satisfy the new shape).
- **Zero-Copy Rust Memory Safety on Broadcasts**: Because Rust forbids creating two overlapping `&mut T` references to the same address, a zero-stride broadcast view **cannot** safely expose `&mut T`—its borrow checker catches at compile time the exact aliasing hazard that NumPy guards at runtime with read-only `broadcast_to` flags.
- **Vision & Transformer Inference (`cuDNN`, `oneDNN`, `TensorRT`)**: Converting ResNet/ConvNeXt weights and activations to `channels_last` (`NHWC`) eliminates internal transpose kernels and unlocks 22%+ Tensor Core speedups on GPUs and 26–76% AVX-512/AMX speedups on modern CPUs.
