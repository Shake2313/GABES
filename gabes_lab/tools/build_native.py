"""Build the Rust kernels for Windows and Linux into ``gabes/native_lib``.

    python -m gabes_lab.tools.build_native

Needs the setup in ``rust/README.md``. ``SOURCE.sha256`` ties the libraries to the source;
``tests/test_rust_native.py`` fails when the source changed without a new build.
"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
RUST, LIBRARIES = ROOT/"rust", ROOT/"gabes"/"native_lib"
#: cargo command, target folder, built file, shipped file
BUILDS = (
    (["build"], "", "gabes_native.dll", "windows-x86_64.dll"),
    # glibc 2.28 (2018) or later.
    (["zigbuild", "--target", "x86_64-unknown-linux-gnu.2.28"], "x86_64-unknown-linux-gnu",
     "libgabes_native.so", "linux-x86_64.so"),
)


def source_hash():
    """Hash of every file that enters the build, with line endings made equal."""
    files = [*RUST.glob("*.toml"), RUST/"Cargo.lock", *RUST.glob("*/Cargo.toml"), *RUST.glob("*/src/**/*.rs")]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(RUST).as_posix()):
        digest.update(path.relative_to(RUST).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def main():
    target, home = Path(os.environ["CARGO_TARGET_DIR"]), os.environ["CARGO_HOME"]
    # Panic messages carry source paths: keep the ones of this computer out.
    folders = {home: "cargo", home.replace("/", "\\"): "cargo", str(RUST): "rust"}
    env = dict(os.environ, RUSTFLAGS=" ".join(f"--remap-path-prefix={a}={b}" for a, b in folders.items()))
    LIBRARIES.mkdir(exist_ok=True)
    for command, folder, built, shipped in BUILDS:
        subprocess.run(["cargo", *command, "--release", "--locked", "--config", 'profile.release.strip="symbols"'],
                       cwd=RUST, env=env, check=True)
        shutil.copyfile(target/folder/"release"/built, LIBRARIES/shipped)
    (LIBRARIES/"SOURCE.sha256").write_text(source_hash() + "\n", encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
