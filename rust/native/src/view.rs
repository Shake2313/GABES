//! Typed array views that cross the C interface. Every kernel uses these; the only raw pointers.
use gabes_kernels::complex::C64;
use std::slice::{from_raw_parts, from_raw_parts_mut};

const INT: i64 = 0;
const REAL: i64 = 1;
const COMPLEX: i64 = 2;

/// Mirrors `_View` in `gabes_native.py`: address, number of elements, element kind.
#[repr(C)]
pub struct Input {
    data: *const u8,
    len: usize,
    kind: i64,
}
pub type Output = Input;

pub struct Views(std::slice::Iter<'static, Input>);

/// # Safety
/// `first` points to `count` views of live arrays.
unsafe fn inputs(first: *const Input, count: usize) -> Option<Inputs> {
    (!first.is_null()).then(|| Inputs(Views(unsafe { from_raw_parts(first, count) }.iter())))
}

/// # Safety
/// As `inputs`; each array is writable and not shared.
unsafe fn outputs(first: *const Output, count: usize) -> Option<Outputs> {
    (!first.is_null()).then(|| Outputs(Views(unsafe { from_raw_parts(first, count) }.iter())))
}

impl Views {
    /// The next array if it has the expected kind and alignment.
    fn take<T>(&mut self, kind: i64) -> Option<(*mut T, usize)> {
        let v = self.0.next()?;
        if v.kind != kind {
            return None;
        }
        if v.len == 0 {
            return Some((std::ptr::dangling_mut(), 0));
        }
        let p = v.data as *mut T;
        (!p.is_null() && p.is_aligned()).then_some((p, v.len))
    }

    fn end(&mut self) -> Option<()> {
        self.0.next().is_none().then_some(())
    }
}

pub struct Inputs(Views);
pub struct Outputs(Views);

// The lifetimes end with the call: nothing is stored.
impl Inputs {
    pub fn int(&mut self) -> Option<&'static [i64]> {
        self.0.take(INT).map(|(p, n)| unsafe { from_raw_parts(p, n) })
    }
    pub fn real(&mut self) -> Option<&'static [f64]> {
        self.0.take(REAL).map(|(p, n)| unsafe { from_raw_parts(p, n) })
    }
    pub fn complex(&mut self) -> Option<&'static [C64]> {
        self.0.take(COMPLEX).map(|(p, n)| unsafe { from_raw_parts(p, n) })
    }
    /// A scalar arrives as an array of one.
    pub fn number(&mut self) -> Option<f64> {
        let &[x] = self.real()? else { return None };
        Some(x)
    }
    pub fn size(&mut self) -> Option<usize> {
        let &[x] = self.int()? else { return None };
        x.try_into().ok()
    }
    pub fn end(&mut self) -> Option<()> {
        self.0.end()
    }
}

impl Outputs {
    pub fn int(&mut self) -> Option<&'static mut [i64]> {
        self.0.take(INT).map(|(p, n)| unsafe { from_raw_parts_mut(p, n) })
    }
    pub fn real(&mut self) -> Option<&'static mut [f64]> {
        self.0.take(REAL).map(|(p, n)| unsafe { from_raw_parts_mut(p, n) })
    }
    pub fn complex(&mut self) -> Option<&'static mut [C64]> {
        self.0.take(COMPLEX).map(|(p, n)| unsafe { from_raw_parts_mut(p, n) })
    }
    pub fn end(&mut self) -> Option<()> {
        self.0.end()
    }
}

/// Run a kernel on checked views. 0: done, 1: the arrays do not match the kernel, 2: a panic, which must not reach Python.
///
/// # Safety
/// As `inputs` and `outputs`.
pub unsafe fn run(
    input: *const Input, inputs: usize, output: *const Output, outputs: usize,
    kernel: impl FnOnce(&mut Inputs, &mut Outputs) -> Option<()>,
) -> i32 {
    let call = || kernel(&mut unsafe { self::inputs(input, inputs) }?, &mut unsafe { self::outputs(output, outputs) }?);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
        Ok(Some(())) => 0,
        Ok(None) => 1,
        Err(_) => 2,
    }
}
