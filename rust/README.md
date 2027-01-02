# Rust kernels

Rules for moving a numerical loop of GABES to Rust. User request 2027-01-02: agree on
rules first and keep them changeable. All eight kernels of the FWM and SABES first screens
are ported and in use since 2027-01-02. `@njit(native="...")` on the Numba kernel names its
Rust twin. Windows and Linux libraries ship in `gabes/native_lib`; any other system, or a
call the twin does not take, runs the Numba kernel. `GABES_NATIVE_LIB=off` turns Rust off.

**Fixed.** Python owns the physics, units and settings. A change of values is a user
decision. A kernel must reproduce the saved answers.

**Everything below is a default.** An agent with a better measurement changes the rule in
the same commit and writes the reason here in one line. No other approval or record is
needed. Reviewed 2027-01-02 after the eighth kernel; drop a rule that never helped. Keep this
page to one screen.

## ⟦AI⟧ Rules

1. **Measure first.** Record compile time and run time per kernel, and the time the user
   waits. Improve the algorithm in Python before porting it.
2. **Name one goal.** A faster new condition needs only the slowest kernel. A faster first
   graph needs every kernel of that screen, because each one left in Numba still compiles.
3. **Share on second use.** A helper becomes general when a second kernel needs it. `lu.rs`
   serves real and complex matrices in five kernels; `sweep.rs` runs the rows of seven.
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
   `exp`, `ln`, `sinh` and `hypot` come from the system and differ from Numba in the last
   bits, so a kernel that calls them starts at 1e-12.
8. **One layer of threads.** Only `kernels/src/sweep.rs` starts threads. Working memory is
   allocated once per thread. It times the first row and starts a thread only for 0.1 ms of
   work: fixed threads made calls of 0.1 ms two to eight times slower than Numba.
9. **Delete the twin, but ship first.** The Numba copy goes only when the app and every
   developer get a built library without a Rust compiler, and the user agrees. The plain
   Python reference stays.

## Build and check on Windows

Rust 1.101.0, target `x86_64-pc-windows-gnu`, with `RUSTUP_HOME`, `CARGO_HOME` and
`CARGO_TARGET_DIR` in `C:/cw/rust`. Remove any other MinGW from `PATH`: an older one links
programs that crash.

The Linux library is built on Windows with `cargo-zigbuild` and `ziglang` from PyPI in a
separate Python environment; `CARGO_ZIGBUILD_ZIG_PATH` names its `zig.exe`, and its
`Scripts` folder is on `PATH`. After any change in this folder, build and commit both:

    cargo test --release
    python -m gabes_lab.tools.build_native
    python -m pytest -q tests/test_rust_native.py

## ⟦AI⟧ Results, 2027-01-02

One computer, Ryzen 7 8700F, 16 threads. Real calls of FWM, its presets and SABES.

| | Numba | Rust |
|---|---:|---:|
| FWM, first graph without a Numba cache | 32.8 s | 2.0 s |
| SABES, first result without a Numba cache | 38.8 s | 6.4 s |
| FWM, first graph with a cache | 2.5 s | 2.0 s |
| SABES, first result with a cache | 6.7 s | 5.5 s |
| FWM, new condition | 0.9 s | 0.65 s |
| SABES, new condition | 5.0 s | 4.0 s |

| Kernel, largest call | Numba | Rust | Agreement |
|---|---:|---:|---|
| 24-level weak probe, 401 frequencies | 466 ms | 267 ms | every bit, 15 calls |
| 24-level pump state | 1.5 ms | 1.4 ms | every bit, 35 |
| Floquet grid | 5.6 ms | 3.7 ms | every bit, 60 |
| pole: Schur block | 9.3 ms | 7.9 ms | every bit, 60 |
| pole: residues | 14.1 ms | 7.9 ms | every bit, 60 |
| pole: velocity mean | 0.05 ms | 0.5 ms | every bit, 60 |
| pump depletion | 1.3 ms | 2.5 ms | 2.7e-14, 42 |
| gain inference | 0.25 ms | 0.63 ms | 3.8e-15, 6 |

The gain is mostly the compilation that no longer happens (rule 2): with one kernel ported
the first FWM graph still took 23 s. The last three kernels are slower in Rust by about 1 ms
or less per call. The library is 0.8 MB. AVX-512 was slower than AVX2, so it is not used.
PyO3 was dropped: its Windows link step failed with the free GNU tools, and it ties a build
to Python versions.

The full product suite ran once with all eight swapped in: 6584 passed. One test expected
the message of a check that lived inside a Numba loop; the check is now in the wrapper. One
test timed out while a new process compiled Numba and passed alone.
The Linux library has not been run yet.
