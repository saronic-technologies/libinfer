use approx::assert_relative_eq;
use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};
use libinfer::{BatchDims, Engine, Input, Options, TensorDataType};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn test_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("test")
}

fn cuda_ctx() -> Arc<CudaContext> {
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    unsafe { ctx.disable_event_tracking() };
    ctx
}

fn load_engine(name: &str, ctx: &Arc<CudaContext>) -> Engine {
    let _ = ctx; // ensure CUDA context is current
    let path = test_dir().join(name);
    let options = Options {
        path: path.to_string_lossy().to_string(),
    };
    Engine::new(&options).expect("failed to load engine")
}

fn bind(ptr: u64, batch: u32) -> Input {
    Input { ptr, batch }
}

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn bytes_to_f32(v: &[u8]) -> Vec<f32> {
    v.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

// --- Shared logger ---

#[test]
fn test_multiple_engines_no_duplicate_logger_warning() {
    use std::io::Read;
    use std::os::unix::io::FromRawFd;

    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
    let read_fd = fds[0];
    let write_fd = fds[1];

    let old_stderr = unsafe { libc::dup(2) };
    assert!(old_stderr >= 0);
    assert_eq!(unsafe { libc::dup2(write_fd, 2) }, 2);

    let ctx = cuda_ctx();
    let _engine1 = load_engine("test_dynamic.engine", &ctx);
    let _engine2 = load_engine("test_multi_input.engine", &ctx);
    let _engine3 = load_engine("test_dynamic.engine", &ctx);

    assert_eq!(unsafe { libc::dup2(old_stderr, 2) }, 2);
    unsafe {
        libc::close(old_stderr);
        libc::close(write_fd);
    }

    let mut captured = String::new();
    let mut reader = unsafe { std::fs::File::from_raw_fd(read_fd) };
    reader.read_to_string(&mut captured).ok();

    assert!(
        !captured.contains("logger passed into createInferRuntime differs"),
        "duplicate logger warning detected in stderr:\n{captured}"
    );
}

// --- Error handling ---

#[test]
fn test_load_nonexistent_path() {
    let ctx = cuda_ctx();
    let _ = &ctx;
    let options = Options {
        path: "/nonexistent/path/model.engine".to_string(),
    };
    assert!(Engine::new(&options).is_err());
}

#[test]
fn test_load_invalid_engine() {
    let ctx = cuda_ctx();
    let _ = &ctx;
    let path = test_dir().join("test_dynamic.onnx"); // valid file, not a TRT engine
    let options = Options {
        path: path.to_string_lossy().to_string(),
    };
    assert!(Engine::new(&options).is_err());
}

#[test]
fn test_load_dynamic_non_batch_dim() {
    let ctx = cuda_ctx();
    let _ = &ctx;
    let path = test_dir().join("test_dynamic_feature.engine");
    let options = Options {
        path: path.to_string_lossy().to_string(),
    };
    let err = Engine::new(&options).err().expect("engine loaded");
    assert!(
        err.what().contains("dynamic non-batch dimension"),
        "{}",
        err.what()
    );
}

#[test]
fn test_wrong_num_inputs() {
    let ctx = cuda_ctx();
    let mut engine = load_engine("test_multi_input.engine", &ctx);
    let stream = ctx.new_stream().expect("failed to create stream");

    let buf = stream.alloc_zeros::<u8>(3 * 4).expect("alloc failed");
    let mut out_buf = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");

    let (ip, _) = buf.device_ptr(&stream);
    let (op, _) = out_buf.device_ptr_mut(&stream);

    // engine expects 2 inputs, pass 1
    let result = engine.infer(&[bind(ip, 1)], &[op], stream.cu_stream());
    assert!(result.is_err());
}

#[test]
fn test_wrong_num_outputs() {
    let ctx = cuda_ctx();
    let mut engine = load_engine("test_dynamic.engine", &ctx);
    let stream = ctx.new_stream().expect("failed to create stream");

    let buf = stream.alloc_zeros::<u8>(4 * 4).expect("alloc failed");
    let mut out_a = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");
    let mut out_b = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");

    let (ip, _) = buf.device_ptr(&stream);
    let (op_a, _) = out_a.device_ptr_mut(&stream);
    let (op_b, _) = out_b.device_ptr_mut(&stream);

    // engine expects 1 output, pass 2
    let result = engine.infer(&[bind(ip, 1)], &[op_a, op_b], stream.cu_stream());
    assert!(result.is_err());
}

#[test]
fn test_batch_size_below_min() {
    let ctx = cuda_ctx();
    let mut engine = load_engine("test_dynamic.engine", &ctx);
    let stream = ctx.new_stream().expect("failed to create stream");

    let buf = stream.alloc_zeros::<u8>(4 * 4).expect("alloc failed");
    let mut out_buf = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");

    let (ip, _) = buf.device_ptr(&stream);
    let (op, _) = out_buf.device_ptr_mut(&stream);

    // min batch is 1, pass 0
    let result = engine.infer(&[bind(ip, 0)], &[op], stream.cu_stream());
    assert!(result.is_err());
}

#[test]
fn test_batch_size_above_max() {
    let ctx = cuda_ctx();
    let mut engine = load_engine("test_dynamic.engine", &ctx);
    let stream = ctx.new_stream().expect("failed to create stream");

    let buf = stream.alloc_zeros::<u8>(9 * 4 * 4).expect("alloc failed");
    let mut out_buf = stream.alloc_zeros::<u8>(9 * 2 * 4).expect("alloc failed");

    let (ip, _) = buf.device_ptr(&stream);
    let (op, _) = out_buf.device_ptr_mut(&stream);

    // max batch is 8, pass 9
    let result = engine.infer(&[bind(ip, 9)], &[op], stream.cu_stream());
    assert!(result.is_err());
}

// --- Dynamic batch tests (test_dynamic.engine) ---
// Model: output = relu(input @ W + B)
// W = [[1,0],[0,1],[1,1],[0,0]], B = [0.5, -0.5]
// input [1,2,3,4] -> matmul [4,5] -> add [4.5, 4.5] -> relu [4.5, 4.5]

#[test]
fn test_dynamic_batch_dims() {
    let ctx = cuda_ctx();
    let engine = load_engine("test_dynamic.engine", &ctx);
    let batch = engine.get_input_dims()[0].batch;
    assert_eq!(
        batch,
        BatchDims {
            min: 1,
            opt: 4,
            max: 8
        }
    );

    assert_eq!(engine.get_num_inputs(), 1);
    assert_eq!(engine.get_num_outputs(), 1);

    let inputs = engine.get_input_dims();
    assert_eq!(inputs[0].name, "input");
    assert_eq!(inputs[0].dims, &[4]);
    assert_eq!(inputs[0].dtype, TensorDataType::FP32);
    assert_eq!(inputs[0].byte_size(), 4 * 4);

    let outputs = engine.get_output_dims();
    assert_eq!(outputs[0].name, "output");
    assert_eq!(outputs[0].dims, &[2]);
    assert_eq!(outputs[0].dtype, TensorDataType::FP32);
    assert_eq!(outputs[0].byte_size(), 2 * 4);
    assert_eq!(engine.get_output_len(), 2);

    let mem = engine.memory();
    println!(
        "test_dynamic.engine memory: activation_scratch={} streamable_weights={} resident_weights={} streaming_scratch={}",
        mem.activation_scratch,
        mem.streamable_weights,
        mem.resident_weights,
        mem.streaming_scratch,
    );
}

#[test]
fn test_dynamic_batch_single() {
    let ctx = cuda_ctx();
    let mut engine = load_engine("test_dynamic.engine", &ctx);
    let stream = ctx.new_stream().expect("failed to create stream");

    // batch=1, input=[1, 2, 3, 4] -> expected output=[4.5, 4.5]
    let input = f32_to_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let input_buf = stream.clone_htod(&input).expect("H2D failed");
    let mut output_buf = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");

    {
        let (ip, _) = input_buf.device_ptr(&stream);
        let (op, _) = output_buf.device_ptr_mut(&stream);
        engine
            .infer(&[bind(ip, 1)], &[op], stream.cu_stream())
            .expect("inference failed");
    }

    let output = bytes_to_f32(&stream.clone_dtoh(&output_buf).expect("D2H failed"));
    assert_relative_eq!(output[0], 4.5, epsilon = 1e-3);
    assert_relative_eq!(output[1], 4.5, epsilon = 1e-3);
}

#[test]
fn test_dynamic_batch_multiple() {
    let ctx = cuda_ctx();
    let mut engine = load_engine("test_dynamic.engine", &ctx);
    let stream = ctx.new_stream().expect("failed to create stream");

    // batch=3: three copies of [1, 2, 3, 4] -> each should produce [4.5, 4.5]
    let single = [1.0f32, 2.0, 3.0, 4.0];
    let input = f32_to_bytes(&single.repeat(3));
    let input_buf = stream.clone_htod(&input).expect("H2D failed");
    let mut output_buf = stream.alloc_zeros::<u8>(3 * 2 * 4).expect("alloc failed");

    {
        let (ip, _) = input_buf.device_ptr(&stream);
        let (op, _) = output_buf.device_ptr_mut(&stream);
        engine
            .infer(&[bind(ip, 3)], &[op], stream.cu_stream())
            .expect("inference failed");
    }

    let output = bytes_to_f32(&stream.clone_dtoh(&output_buf).expect("D2H failed"));
    assert_eq!(output.len(), 6);
    for chunk in output.as_chunks::<2>().0 {
        assert_relative_eq!(chunk[0], 4.5, epsilon = 1e-3);
        assert_relative_eq!(chunk[1], 4.5, epsilon = 1e-3);
    }
}

// --- Multi-input tests (test_multi_input.engine) ---
// Model: output = concat(input_a, input_b) @ W
// W sums first 3 elements into output[0], last 5 into output[1]
// input_a=[1,2,3], input_b=[1,1,1,1,1] -> output=[6, 5]

#[test]
fn test_multi_input_metadata() {
    let ctx = cuda_ctx();
    let engine = load_engine("test_multi_input.engine", &ctx);

    assert_eq!(engine.get_num_inputs(), 2);
    assert_eq!(engine.get_num_outputs(), 1);

    let inputs = engine.get_input_dims();
    assert_eq!(inputs[0].name, "input_a");
    assert_eq!(inputs[0].dims, &[3]);
    assert_eq!(inputs[0].dtype, TensorDataType::FP32);
    assert_eq!(inputs[1].name, "input_b");
    assert_eq!(inputs[1].dims, &[5]);
    assert_eq!(inputs[1].dtype, TensorDataType::FP32);

    let outputs = engine.get_output_dims();
    assert_eq!(outputs[0].name, "output");
    assert_eq!(outputs[0].dims, &[2]);
    assert_eq!(outputs[0].dtype, TensorDataType::FP32);
    assert_eq!(engine.get_output_len(), 2);

    for input in &inputs {
        assert_eq!(
            input.batch,
            BatchDims {
                min: 1,
                opt: 4,
                max: 8
            }
        );
    }

    let mem = engine.memory();
    println!(
        "test_multi_input.engine memory: activation_scratch={} streamable_weights={} resident_weights={} streaming_scratch={}",
        mem.activation_scratch,
        mem.streamable_weights,
        mem.resident_weights,
        mem.streaming_scratch,
    );
}

#[test]
fn test_multi_input_inference() {
    let ctx = cuda_ctx();
    let mut engine = load_engine("test_multi_input.engine", &ctx);
    let stream = ctx.new_stream().expect("failed to create stream");

    // input_a=[1,2,3], input_b=[1,1,1,1,1] -> output=[6, 5]
    let input_a = f32_to_bytes(&[1.0, 2.0, 3.0]);
    let input_b = f32_to_bytes(&[1.0, 1.0, 1.0, 1.0, 1.0]);

    let buf_a = stream.clone_htod(&input_a).expect("H2D failed");
    let buf_b = stream.clone_htod(&input_b).expect("H2D failed");
    let mut output_buf = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");

    {
        let (pa, _) = buf_a.device_ptr(&stream);
        let (pb, _) = buf_b.device_ptr(&stream);
        let (op, _) = output_buf.device_ptr_mut(&stream);
        engine
            .infer(&[bind(pa, 1), bind(pb, 1)], &[op], stream.cu_stream())
            .expect("inference failed");
    }

    let output = bytes_to_f32(&stream.clone_dtoh(&output_buf).expect("D2H failed"));
    assert_relative_eq!(output[0], 6.0, epsilon = 1e-3);
    assert_relative_eq!(output[1], 5.0, epsilon = 1e-3);
}

#[test]
fn test_multi_input_batch() {
    let ctx = cuda_ctx();
    let mut engine = load_engine("test_multi_input.engine", &ctx);
    let stream = ctx.new_stream().expect("failed to create stream");

    // batch=2:
    // row 0: input_a=[1,2,3], input_b=[1,1,1,1,1] -> [6, 5]
    // row 1: input_a=[0,0,0], input_b=[2,2,2,2,2] -> [0, 10]
    let input_a = f32_to_bytes(&[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]);
    let input_b = f32_to_bytes(&[1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0]);

    let buf_a = stream.clone_htod(&input_a).expect("H2D failed");
    let buf_b = stream.clone_htod(&input_b).expect("H2D failed");
    let mut output_buf = stream.alloc_zeros::<u8>(2 * 2 * 4).expect("alloc failed");

    {
        let (pa, _) = buf_a.device_ptr(&stream);
        let (pb, _) = buf_b.device_ptr(&stream);
        let (op, _) = output_buf.device_ptr_mut(&stream);
        engine
            .infer(&[bind(pa, 2), bind(pb, 2)], &[op], stream.cu_stream())
            .expect("inference failed");
    }

    let output = bytes_to_f32(&stream.clone_dtoh(&output_buf).expect("D2H failed"));
    assert_eq!(output.len(), 4);
    // row 0
    assert_relative_eq!(output[0], 6.0, epsilon = 1e-3);
    assert_relative_eq!(output[1], 5.0, epsilon = 1e-3);
    // row 1
    assert_relative_eq!(output[2], 0.0, epsilon = 1e-3);
    assert_relative_eq!(output[3], 10.0, epsilon = 1e-3);
}

// --- Mixed batch tests (test_mixed_batch.engine) ---
// Model: picked = sum(gather(rows, index), axis=1), doubled = rows * 2
// rows (n, 3) in [1, 4], index (m,) in [1, 8]

fn i64_to_bytes(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|i| i.to_le_bytes()).collect()
}

#[test]
fn test_mixed_batch_metadata() {
    let ctx = cuda_ctx();
    let engine = load_engine("test_mixed_batch.engine", &ctx);

    let inputs = engine.get_input_dims();
    assert_eq!(inputs[0].name, "rows");
    assert_eq!(
        inputs[0].batch,
        BatchDims {
            min: 1,
            opt: 2,
            max: 4
        }
    );
    assert_eq!(inputs[1].name, "index");
    assert_eq!(inputs[1].dtype, TensorDataType::INT64);
    assert_eq!(
        inputs[1].batch,
        BatchDims {
            min: 1,
            opt: 4,
            max: 8
        }
    );

    let outputs = engine.get_output_dims();
    assert_eq!(outputs[0].name, "picked");
    assert_eq!(
        outputs[0].batch,
        BatchDims {
            min: 1,
            opt: 4,
            max: 8
        }
    );
    assert_eq!(outputs[1].name, "doubled");
    assert_eq!(
        outputs[1].batch,
        BatchDims {
            min: 1,
            opt: 2,
            max: 4
        }
    );
}

#[test]
fn test_mixed_batch_inference() {
    let ctx = cuda_ctx();
    let mut engine = load_engine("test_mixed_batch.engine", &ctx);
    let stream = ctx.new_stream().expect("failed to create stream");

    let rows = f32_to_bytes(&[1.0, 2.0, 3.0, 10.0, 20.0, 30.0]);
    let index = i64_to_bytes(&[1, 0, 1]);
    let rows_buf = stream.clone_htod(&rows).expect("H2D failed");
    let index_buf = stream.clone_htod(&index).expect("H2D failed");
    let mut picked_buf = stream.alloc_zeros::<u8>(3 * 4).expect("alloc failed");
    let mut doubled_buf = stream.alloc_zeros::<u8>(2 * 3 * 4).expect("alloc failed");

    let out_batches = {
        let (rp, _) = rows_buf.device_ptr(&stream);
        let (ip, _) = index_buf.device_ptr(&stream);
        let (pp, _) = picked_buf.device_ptr_mut(&stream);
        let (dp, _) = doubled_buf.device_ptr_mut(&stream);
        engine
            .infer(&[bind(rp, 2), bind(ip, 3)], &[pp, dp], stream.cu_stream())
            .expect("inference failed")
    };
    assert_eq!(out_batches, &[3, 2]);

    let picked = bytes_to_f32(&stream.clone_dtoh(&picked_buf).expect("D2H failed"));
    for (got, want) in picked.iter().zip([60.0, 6.0, 60.0]) {
        assert_relative_eq!(*got, want, epsilon = 1e-3);
    }
    let doubled = bytes_to_f32(&stream.clone_dtoh(&doubled_buf).expect("D2H failed"));
    for (got, want) in doubled.iter().zip([2.0, 4.0, 6.0, 20.0, 40.0, 60.0]) {
        assert_relative_eq!(*got, want, epsilon = 1e-3);
    }
}

#[test]
fn test_mixed_batch_checks_each_input_range() {
    let ctx = cuda_ctx();
    let mut engine = load_engine("test_mixed_batch.engine", &ctx);
    let stream = ctx.new_stream().expect("failed to create stream");

    let rows_buf = stream.alloc_zeros::<u8>(5 * 3 * 4).expect("alloc failed");
    let index_buf = stream.alloc_zeros::<u8>(9 * 8).expect("alloc failed");
    let mut picked_buf = stream.alloc_zeros::<u8>(9 * 4).expect("alloc failed");
    let mut doubled_buf = stream.alloc_zeros::<u8>(5 * 3 * 4).expect("alloc failed");

    let (rp, _) = rows_buf.device_ptr(&stream);
    let (ip, _) = index_buf.device_ptr(&stream);
    let (pp, _) = picked_buf.device_ptr_mut(&stream);
    let (dp, _) = doubled_buf.device_ptr_mut(&stream);
    let outs = [pp, dp];

    assert!(engine
        .infer(&[bind(rp, 5), bind(ip, 1)], &outs, stream.cu_stream())
        .is_err());
    assert!(engine
        .infer(&[bind(rp, 1), bind(ip, 9)], &outs, stream.cu_stream())
        .is_err());
}
