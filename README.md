# libinfer

Rust interface to TensorRT engines via [cxx](https://cxx.rs/). Caller provides device memory and CUDA streams.

## Installation

Requirements:
- CUDA and TensorRT installed
- Environment variables:
  - `TENSORRT_LIBRARIES`: path to TensorRT libraries
  - `CUDA_LIBRARIES`: path to CUDA libraries
  - `CUDA_INCLUDE_DIRS`: path to CUDA include directories

```toml
[dependencies]
libinfer = "0.1.0"
```

A Nix flake is provided for development. `nix develop` sets up all dependencies.

## Usage

The API operates on raw CUDA device pointers and streams. The caller is responsible for
device selection, memory allocation, and stream management.

```rust
use cudarc::driver::CudaContext;
use libinfer::{Engine, Input, Options};

// Set the CUDA device before loading the engine
let ctx = CudaContext::new(0).expect("failed to create CUDA context");

let options = Options::new("model.engine".into(), None);
let mut engine = Engine::new(&options).unwrap();

// Query tensor metadata
let inputs = engine.get_input_dims();
let outputs = engine.get_output_dims();

// Allocate device memory, run inference
let stream = ctx.new_stream().unwrap();
// ... allocate each input buffer for inputs[i].batch.opt rows and each
// output buffer for outputs[i].batch.max rows ...

let bound: Vec<Input> = input_ptrs
    .iter()
    .zip(&inputs)
    .map(|(&ptr, info)| Input { ptr, batch: info.batch.opt })
    .collect();
let out_batches = engine
    .infer(&bound, &output_ptrs, stream.cu_stream())
    .unwrap();
```

Inputs and output pointers must match the order returned by `get_input_dims()` / `get_output_dims()`. Each `Input` carries its device pointer and its leading dimension, which must lie within that input's `TensorInfo::batch` range. `infer` returns the leading dimension of each output.

## Examples

```
cargo run --example basic -- --path /path/to/model.engine
cargo run --example benchmark -- --path /path/to/model.engine
cargo run --example dynamic -- --path /path/to/model.engine
cargo run --release --example bench_cuda_graphs -- --path test/bench_deep_mlp.engine
```

`bench_cuda_graphs` runs the deep MLP written by `test/generate_models.py`. Build its engine with:

```bash
trtexec --onnx=test/bench_deep_mlp.onnx --saveEngine=test/bench_deep_mlp.engine \
    --minShapes=input:1x512 --optShapes=input:16x512 --maxShapes=input:64x512
```

## Testing

Tests require a CUDA-capable GPU. Generate test models and build TensorRT engines:

```bash
python3 test/generate_models.py

trtexec --onnx=test/test_dynamic.onnx --saveEngine=test/test_dynamic.engine \
    --minShapes=input:1x4 --optShapes=input:4x4 --maxShapes=input:8x4

trtexec --onnx=test/test_multi_input.onnx --saveEngine=test/test_multi_input.engine \
    --minShapes=input_a:1x3,input_b:1x5 --optShapes=input_a:4x3,input_b:4x5 \
    --maxShapes=input_a:8x3,input_b:8x5

trtexec --onnx=test/test_mixed_batch.onnx --saveEngine=test/test_mixed_batch.engine \
    --minShapes=rows:1x3,index:1 --optShapes=rows:2x3,index:4 \
    --maxShapes=rows:4x3,index:8
```

Then run:

```
cargo test
```

## Caveats

- `Engine` is `Send` but not `Sync`. `infer` takes `&mut self`. For concurrent inference on the same model, create separate `Engine` instances.
- The caller must ensure the CUDA context outlives the engine, particularly when cudarc's event tracking is disabled.
- Only the batch dimension is dynamic. Non-batch dynamic shapes are yet not supported.
- Engine files are not portable across TensorRT versions or GPU architectures. Rebuild from ONNX for each target.

## Credits

C++ code originally based on [tensorrt-cpp-api](https://github.com/cyrusbehr/tensorrt-cpp-api).
