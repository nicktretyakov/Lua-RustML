Lua Integration
Using rlua:

Rust creates Lua functions (e.g., train_model).
Lua runs scripts for genetic optimization and perceptron training.
Results are passed via JSON strings.

Asynchronous and Parallel Processing

tokio: For non-blocking training.
rayon: Parallel iteration over mini-batches.
Multithreading: Spawns threads for Lua execution (simplified in optimized version).

Dependencies
The project relies on the following crates (specified in Cargo.toml):

rlua = "0.19": For embedding Lua in Rust.
tch = "0.16": Rust bindings for PyTorch (requires libtorch installation).
rand = "0.8": For generating random data.
tokio = { version = "1", features = ["full"] }: Asynchronous runtime.
serde = { version = "1", features = ["derive"] }: Serialization.
serde_json = "1": JSON handling.
rayon = "1.5": Parallel iterators (added in optimized version).

External Requirements:

LibTorch (PyTorch C++ backend): Download from PyTorch website and set LIBTORCH environment variable.
CUDA Toolkit (for GPU support): Version compatible with your PyTorch build.

Installation
Prerequisites

Rust Toolchain: Install via rustup. Recommended: Stable channel.
LibTorch:

Download pre-built binaries from PyTorch (e.g., for CPU: libtorch-cxx11-abi-shared-with-deps-2.0.0+cpu.zip).

