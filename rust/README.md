# Rust kernels

Rules for moving a numerical loop of GABES to Rust. User request 2027-01-02: agree on
rules first, keep them changeable, and test them on one kernel. Nothing in `gabes` uses
this code yet.

**Fixed.** Python owns the physics, units and settings. A change of values is a user
decision. A kernel must reproduce the saved answers.

**Everything below is a default.** An agent with a better measurement changes the rule in
the same commit and writes the reason here in one line. No other approval or record is
needed. Review after the third kernel; drop a rule that never helped. Keep this page to
one screen.

## ⟦AI⟧ Rules

1. **Measure first.** Record compile time and run time per kernel, and the time the user
   waits. Improve the algorithm in Python before porting it.
2. **Name one goal.** A faster new condition needs only the slowest kernel. A faster first
   graph needs every kernel of that screen, because each one left in Numba still compiles.
3. **Share on second use.** A helper becomes general when a second kernel needs it.
4. **Two crates.** `kernels` has the numerics and no Python. `native` passes arrays and has
   no numerics.
5. **One wide call.** Pass whole arrays, never one call per element. All kernels use the
   typed views in `native/src/view.rs`; checks on lengths and indices come before the loop.
   The link is a C interface through `ctypes`: one file per system serves every Python version.
6. **Few dependencies.** Add a crate only with a reason in its `Cargo.toml`. Versions are
   pinned by `Cargo.lock` and `rust-toolchain.toml`. Build on a local disk.
7. **Same order of operations first.** The first version copies the order of the Numba
   kernel, so a difference in any bit is a mistake to find. Later changes may differ by at
   most 1e-12, with zeros and signs checked. No fused or reordered arithmetic by default.
8. **One layer of threads.** Only `kernels/src/sweep.rs` starts threads. Working memory is
   allocated once per thread.
9. **Delete the twin, but ship first.** The Numba copy goes only when the app and every
   developer get a built library without a Rust compiler, and the user agrees. The plain
   Python reference stays.

## Build and check on Windows

Rust 1.101.0, target `x86_64-pc-windows-gnu`, with `RUSTUP_HOME`, `CARGO_HOME` and
`CARGO_TARGET_DIR` in `C:/cw/rust`. Remove any other MinGW from `PATH`: an older one links
programs that crash.

    cargo test --release
    cargo build --release
    GABES_NATIVE_LIB=C:/cw/rust/target/release/gabes_native.dll python -m pytest -q tests/test_rust_native.py

## ⟦AI⟧ Pilot, 2027-01-02

`_solve_tridiag_sweep`, the weak-probe response of the 24-level atom, was the largest
kernel in compile time (14 of about 36 s) and run time. One computer, Ryzen 7 8700F.

| | Numba | Rust |
|---|---:|---:|
| 401 frequencies, 16 threads | 416 ms | 250 ms |
| one frequency | 13.6 ms | 5.4 ms |
| FWM, new condition | 0.98 s | 0.73 s |
| SABES, new condition | 4.89 s | 4.56 s |
| FWM, first graph without a Numba cache | 38.7 s | 23.1 s |
| SABES, first result without a Numba cache | 43.1 s | 25.0 s |

All 15 saved calls from FWM, its presets and SABES agree in every bit. The library is
0.4 MB and a full build takes 5 s. AVX-512 was slower than AVX2, so it is not used.

What the pilot changed: rules 2, 5 and 9. PyO3 was planned for the Python side. Its
Windows link step failed with the free GNU tools, and it ties a build to Python versions.
The switch touched no numerics, which is what rule 4 is for. Not tested: Linux, the hosted
app, and sharing between kernels (rule 3).
