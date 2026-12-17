use approx::assert_relative_eq;
use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};
use libinfer::{BatchDims, Engine, Input, Options, TensorDataType};
use serial_test::{parallel, serial};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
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
    let options = Options::new(path.to_string_lossy().to_string(), None);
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
#[parallel]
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
#[parallel]
fn test_load_nonexistent_path() {
    let ctx = cuda_ctx();
    let _ = &ctx;
    let options = Options::new("/nonexistent/path/model.engine".to_string(), None);
    assert!(Engine::new(&options).is_err());
}

#[test]
#[parallel]
fn test_load_invalid_engine() {
    let ctx = cuda_ctx();
    let _ = &ctx;
    let path = test_dir().join("test_dynamic.onnx"); // valid file, not a TRT engine
    let options = Options::new(path.to_string_lossy().to_string(), None);
    assert!(Engine::new(&options).is_err());
}

#[test]
#[parallel]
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
#[parallel]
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
#[parallel]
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
#[parallel]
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
#[parallel]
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
#[parallel]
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
#[parallel]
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
#[parallel]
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
#[parallel]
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
#[parallel]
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
#[parallel]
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
#[parallel]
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
#[parallel]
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

// --- CUDA graph tests ---
// These tests prove that graph replay produces bit-identical results to
// the normal enqueueV3 path, and that pointer changes trigger recapture
// rather than silently writing to stale addresses.

fn load_engine_with_graphs(name: &str) -> Engine {
    let path = test_dir().join(name);
    let options = Options::new(path.to_string_lossy().to_string(), Some(0));
    Engine::new(&options).expect("failed to load engine")
}

#[test]
#[serial]
fn test_cuda_graph_matches_baseline() {
    let ctx = cuda_ctx();
    let stream = ctx.new_stream().expect("failed to create stream");

    let input = f32_to_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let input_buf = stream.clone_htod(&input).expect("H2D failed");

    // Baseline: no graphs
    let mut baseline_engine = load_engine("test_dynamic.engine", &ctx);
    let mut baseline_out = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");
    {
        let (ip, _) = input_buf.device_ptr(&stream);
        let (op, _) = baseline_out.device_ptr_mut(&stream);
        baseline_engine
            .infer(&[bind(ip, 1)], &[op], stream.cu_stream())
            .expect("baseline inference failed");
    }
    let baseline = bytes_to_f32(&stream.clone_dtoh(&baseline_out).expect("D2H failed"));

    // Graph path: capture pass then replay pass
    let mut graph_engine = load_engine_with_graphs("test_dynamic.engine");
    let mut graph_out = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");
    let (ip, _) = input_buf.device_ptr(&stream);
    let (op, _) = graph_out.device_ptr_mut(&stream);

    for pass in ["capture", "replay"] {
        stream.memset_zeros(&mut graph_out).expect("memset failed");
        graph_engine
            .infer(&[bind(ip, 1)], &[op], stream.cu_stream())
            .unwrap_or_else(|e| panic!("{pass} failed: {e}"));

        let result = bytes_to_f32(&stream.clone_dtoh(&graph_out).expect("D2H failed"));
        assert_eq!(
            result, baseline,
            "graph {pass} output differs from baseline: {result:?} vs {baseline:?}"
        );
    }
}

#[test]
#[serial]
fn test_cuda_graph_matches_baseline_batched() {
    let ctx = cuda_ctx();
    let stream = ctx.new_stream().expect("failed to create stream");

    let single = [1.0f32, 2.0, 3.0, 4.0];
    let input = f32_to_bytes(&single.repeat(3));
    let input_buf = stream.clone_htod(&input).expect("H2D failed");

    let mut baseline_engine = load_engine("test_dynamic.engine", &ctx);
    let mut baseline_out = stream.alloc_zeros::<u8>(3 * 2 * 4).expect("alloc failed");
    {
        let (ip, _) = input_buf.device_ptr(&stream);
        let (op, _) = baseline_out.device_ptr_mut(&stream);
        baseline_engine
            .infer(&[bind(ip, 3)], &[op], stream.cu_stream())
            .expect("baseline failed");
    }
    let baseline = bytes_to_f32(&stream.clone_dtoh(&baseline_out).expect("D2H failed"));

    let mut graph_engine = load_engine_with_graphs("test_dynamic.engine");
    let mut graph_out = stream.alloc_zeros::<u8>(3 * 2 * 4).expect("alloc failed");
    let (ip, _) = input_buf.device_ptr(&stream);
    let (op, _) = graph_out.device_ptr_mut(&stream);

    for pass in ["capture", "replay"] {
        stream.memset_zeros(&mut graph_out).expect("memset failed");
        graph_engine
            .infer(&[bind(ip, 3)], &[op], stream.cu_stream())
            .unwrap_or_else(|e| panic!("{pass} failed: {e}"));

        let result = bytes_to_f32(&stream.clone_dtoh(&graph_out).expect("D2H failed"));
        assert_eq!(
            result, baseline,
            "graph {pass} (batch=3) differs from baseline: {result:?} vs {baseline:?}"
        );
    }
}

#[test]
#[serial]
fn test_cuda_graph_multiple_batch_sizes() {
    let ctx = cuda_ctx();
    let stream = ctx.new_stream().expect("failed to create stream");

    let single = [1.0f32, 2.0, 3.0, 4.0];
    let input = f32_to_bytes(&single.repeat(8));
    let input_buf = stream.clone_htod(&input).expect("H2D failed");

    // Collect baselines for each batch size
    let mut baseline_engine = load_engine("test_dynamic.engine", &ctx);
    let mut baseline_out = stream.alloc_zeros::<u8>(8 * 2 * 4).expect("alloc failed");
    let (ip, _) = input_buf.device_ptr(&stream);
    let (bop, _) = baseline_out.device_ptr_mut(&stream);

    let mut baselines = HashMap::new();
    for &bs in &[1u32, 4, 8] {
        baseline_engine
            .infer(&[bind(ip, bs)], &[bop], stream.cu_stream())
            .expect("baseline failed");
        let out = bytes_to_f32(&stream.clone_dtoh(&baseline_out).expect("D2H failed"));
        baselines.insert(bs, out[..bs as usize * 2].to_vec());
    }

    // Graph engine: first pass captures, second replays
    let mut graph_engine = load_engine_with_graphs("test_dynamic.engine");
    let mut graph_out = stream.alloc_zeros::<u8>(8 * 2 * 4).expect("alloc failed");
    let (gop, _) = graph_out.device_ptr_mut(&stream);

    for &bs in &[1u32, 4, 8, 1, 4, 8] {
        graph_engine
            .infer(&[bind(ip, bs)], &[gop], stream.cu_stream())
            .unwrap_or_else(|e| panic!("batch_size={bs} failed: {e}"));

        let result = bytes_to_f32(&stream.clone_dtoh(&graph_out).expect("D2H failed"));
        let result = &result[..bs as usize * 2];
        let expected = &baselines[&bs];
        assert_eq!(
            result,
            expected.as_slice(),
            "batch_size={bs} graph output differs from baseline"
        );
    }
}

fn run_batches(engine: &mut Engine, ctx: &Arc<CudaContext>, batches: &[u32]) {
    let stream = ctx.new_stream().expect("failed to create stream");
    let input_buf = stream.alloc_zeros::<u8>(8 * 4 * 4).expect("alloc failed");
    let mut out_buf = stream.alloc_zeros::<u8>(8 * 2 * 4).expect("alloc failed");
    let (ip, _) = input_buf.device_ptr(&stream);
    let (op, _) = out_buf.device_ptr_mut(&stream);
    for &bs in batches {
        engine
            .infer(&[bind(ip, bs)], &[op], stream.cu_stream())
            .unwrap_or_else(|e| panic!("batch_size={bs} failed: {e}"));
    }
}

#[test]
#[serial]
fn test_stats_count_graph_cache_activity() {
    let ctx = cuda_ctx();
    let path = test_dir().join("test_dynamic.engine");
    let mut engine = Engine::new(&Options::new(path.to_string_lossy().to_string(), Some(1)))
        .expect("failed to load engine");

    run_batches(&mut engine, &ctx, &[1, 1, 4, 1]);

    let stats = engine.stats();
    assert_eq!(stats.graph_launches, 1);
    assert_eq!(stats.plain_enqueues, 3);
    assert_eq!(stats.captures, 3);
    assert_eq!(stats.capture_failures, 0);
    assert_eq!(stats.evictions, 2);
    assert_eq!(stats.cached_graphs, 1);
    assert!(stats.capture_host_ns_max > 0);
    assert!(stats.capture_host_ns_total >= stats.capture_host_ns_max);
    assert!(stats.failures.is_empty());
}

#[test]
#[parallel]
fn test_stats_count_plain_shape_changes() {
    let ctx = cuda_ctx();
    let mut engine = load_engine("test_dynamic.engine", &ctx);

    run_batches(&mut engine, &ctx, &[1, 1, 4, 4, 1]);

    let stats = engine.stats();
    assert_eq!(stats.plain_enqueues, 5);
    assert_eq!(stats.shape_changes, 3);
    assert_eq!(stats.graph_launches, 0);
    assert_eq!(stats.captures, 0);
}

#[test]
#[serial]
fn test_cuda_graph_pointer_invalidation() {
    let ctx = cuda_ctx();
    let mut engine = load_engine_with_graphs("test_dynamic.engine");
    let stream = ctx.new_stream().expect("failed to create stream");

    let input_data = f32_to_bytes(&[1.0, 2.0, 3.0, 4.0]);

    // First allocation captures a graph targeting buf1
    let input_buf1 = stream.clone_htod(&input_data).expect("H2D failed");
    let mut output_buf1 = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");
    {
        let (ip, _) = input_buf1.device_ptr(&stream);
        let (op, _) = output_buf1.device_ptr_mut(&stream);
        engine
            .infer(&[bind(ip, 1)], &[op], stream.cu_stream())
            .expect("capture failed");
    }

    // Second allocation lands at different device addresses
    let input_buf2 = stream.clone_htod(&input_data).expect("H2D failed");
    let mut output_buf2 = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");

    // Verify output_buf2 starts at zero (so a stale graph would be caught)
    let zeros = bytes_to_f32(&stream.clone_dtoh(&output_buf2).expect("D2H failed"));
    assert_eq!(zeros, vec![0.0, 0.0], "output_buf2 should start zeroed");

    {
        let (ip, _) = input_buf2.device_ptr(&stream);
        let (op, _) = output_buf2.device_ptr_mut(&stream);
        engine
            .infer(&[bind(ip, 1)], &[op], stream.cu_stream())
            .expect("recapture failed");
    }

    // If recapture happened, output_buf2 has the correct result.
    // If it didn't, the graph wrote to output_buf1 and buf2 is still zero.
    let result = bytes_to_f32(&stream.clone_dtoh(&output_buf2).expect("D2H failed"));
    assert_relative_eq!(result[0], 4.5, epsilon = 1e-3);
    assert_relative_eq!(result[1], 4.5, epsilon = 1e-3);

    stream.memset_zeros(&mut output_buf2).expect("memset failed");
    {
        let (ip, _) = input_buf2.device_ptr(&stream);
        let (op, _) = output_buf2.device_ptr_mut(&stream);
        engine
            .infer(&[bind(ip, 1)], &[op], stream.cu_stream())
            .expect("replay failed");
    }
    assert_eq!(engine.stats().graph_launches, 1);
    let result = bytes_to_f32(&stream.clone_dtoh(&output_buf2).expect("D2H failed"));
    assert_relative_eq!(result[0], 4.5, epsilon = 1e-3);
    assert_relative_eq!(result[1], 4.5, epsilon = 1e-3);
}

#[test]
#[serial]
fn test_cuda_graph_skips_capture_on_legacy_stream() {
    let ctx = cuda_ctx();
    let mut engine = load_engine_with_graphs("test_dynamic.engine");
    let stream = ctx.new_stream().expect("failed to create stream");

    let input_buf = stream
        .clone_htod(&f32_to_bytes(&[1.0, 2.0, 3.0, 4.0]))
        .expect("H2D failed");
    let mut output_buf = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");
    stream.synchronize().expect("sync failed");

    for _ in 0..2 {
        let (ip, _) = input_buf.device_ptr(&stream);
        let (op, _) = output_buf.device_ptr_mut(&stream);
        engine
            .infer(&[bind(ip, 1)], &[op], null_mut())
            .expect("legacy stream inference failed");
    }

    let stats = engine.stats();
    assert_eq!(stats.captures, 0);
    assert_eq!(stats.plain_enqueues, 2);
    assert!(!stats.capture_disabled);
    let result = bytes_to_f32(&stream.clone_dtoh(&output_buf).expect("D2H failed"));
    assert_relative_eq!(result[0], 4.5, epsilon = 1e-3);
    assert_relative_eq!(result[1], 4.5, epsilon = 1e-3);
}

#[test]
#[serial]
fn test_cuda_graph_inside_caller_capture() {
    let ctx = cuda_ctx();
    let mut engine = load_engine_with_graphs("test_dynamic.engine");
    let stream = ctx.new_stream().expect("failed to create stream");

    let input_buf = stream
        .clone_htod(&f32_to_bytes(&[1.0, 2.0, 3.0, 4.0]))
        .expect("H2D failed");
    let mut output_buf = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");
    let (ip, _) = input_buf.device_ptr(&stream);
    let (op, _) = output_buf.device_ptr_mut(&stream);

    engine
        .infer(&[bind(ip, 1)], &[op], stream.cu_stream())
        .expect("warm inference failed");
    stream.memset_zeros(&mut output_buf).expect("memset failed");
    stream.synchronize().expect("sync failed");
    let launches_before = engine.stats().graph_launches;

    stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .expect("begin capture failed");
    engine
        .infer_async(&[bind(ip, 1)], &[op], stream.cu_stream())
        .expect("inference inside caller capture failed");
    let graph = stream
        .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
        .expect("end capture failed")
        .expect("caller capture produced no graph");

    assert_eq!(engine.stats().graph_launches, launches_before);
    let zeros = bytes_to_f32(&stream.clone_dtoh(&output_buf).expect("D2H failed"));
    assert_eq!(zeros, vec![0.0, 0.0], "capture must not run the network");

    graph.launch().expect("caller graph launch failed");
    let result = bytes_to_f32(&stream.clone_dtoh(&output_buf).expect("D2H failed"));
    assert_relative_eq!(result[0], 4.5, epsilon = 1e-3);
    assert_relative_eq!(result[1], 4.5, epsilon = 1e-3);
}

#[test]
#[serial]
fn test_cuda_graph_multi_input() {
    let ctx = cuda_ctx();
    let stream = ctx.new_stream().expect("failed to create stream");

    let input_a = f32_to_bytes(&[1.0, 2.0, 3.0]);
    let input_b = f32_to_bytes(&[1.0, 1.0, 1.0, 1.0, 1.0]);
    let buf_a = stream.clone_htod(&input_a).expect("H2D failed");
    let buf_b = stream.clone_htod(&input_b).expect("H2D failed");

    // Baseline
    let mut baseline_engine = load_engine("test_multi_input.engine", &ctx);
    let mut baseline_out = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");
    {
        let (pa, _) = buf_a.device_ptr(&stream);
        let (pb, _) = buf_b.device_ptr(&stream);
        let (op, _) = baseline_out.device_ptr_mut(&stream);
        baseline_engine
            .infer(&[bind(pa, 1), bind(pb, 1)], &[op], stream.cu_stream())
            .expect("baseline failed");
    }
    let baseline = bytes_to_f32(&stream.clone_dtoh(&baseline_out).expect("D2H failed"));

    // Graph path
    let mut graph_engine = load_engine_with_graphs("test_multi_input.engine");
    let mut graph_out = stream.alloc_zeros::<u8>(2 * 4).expect("alloc failed");
    let (pa, _) = buf_a.device_ptr(&stream);
    let (pb, _) = buf_b.device_ptr(&stream);
    let (op, _) = graph_out.device_ptr_mut(&stream);

    for pass in ["capture", "replay"] {
        graph_engine
            .infer(&[bind(pa, 1), bind(pb, 1)], &[op], stream.cu_stream())
            .unwrap_or_else(|e| panic!("{pass} failed: {e}"));

        let result = bytes_to_f32(&stream.clone_dtoh(&graph_out).expect("D2H failed"));
        assert_eq!(
            result, baseline,
            "graph {pass} (multi-input) differs from baseline: {result:?} vs {baseline:?}"
        );
    }
}

#[test]
#[serial]
fn test_cuda_graph_recaptures_when_one_input_batch_changes() {
    let ctx = cuda_ctx();
    let mut engine = load_engine_with_graphs("test_mixed_batch.engine");
    let stream = ctx.new_stream().expect("failed to create stream");

    let rows = f32_to_bytes(&[1.0, 2.0, 3.0, 10.0, 20.0, 30.0]);
    let index = i64_to_bytes(&[0, 1, 1]);
    let rows_buf = stream.clone_htod(&rows).expect("H2D failed");
    let index_buf = stream.clone_htod(&index).expect("H2D failed");
    let mut picked_buf = stream.alloc_zeros::<u8>(3 * 4).expect("alloc failed");
    let mut doubled_buf = stream.alloc_zeros::<u8>(2 * 3 * 4).expect("alloc failed");

    // Pointers stay fixed across calls, so only the batches distinguish the
    // cache entries. Outputs are zeroed before each call so a replayed stale
    // graph shows up as rows written past the requested batch.
    let cases: [(u32, u32, &[f32], &[f32]); 3] = [
        (2, 3, &[6.0, 60.0, 60.0], &[2.0, 4.0, 6.0, 20.0, 40.0, 60.0]),
        (2, 1, &[6.0, 0.0, 0.0], &[2.0, 4.0, 6.0, 20.0, 40.0, 60.0]),
        (1, 1, &[6.0, 0.0, 0.0], &[2.0, 4.0, 6.0, 0.0, 0.0, 0.0]),
    ];
    for (n, m, want_picked, want_doubled) in cases {
        stream.memset_zeros(&mut picked_buf).expect("memset failed");
        stream
            .memset_zeros(&mut doubled_buf)
            .expect("memset failed");
        let out_batches = {
            let (rp, _) = rows_buf.device_ptr(&stream);
            let (ip, _) = index_buf.device_ptr(&stream);
            let (pp, _) = picked_buf.device_ptr_mut(&stream);
            let (dp, _) = doubled_buf.device_ptr_mut(&stream);
            engine
                .infer(&[bind(rp, n), bind(ip, m)], &[pp, dp], stream.cu_stream())
                .expect("inference failed")
        };
        assert_eq!(out_batches, &[m, n]);

        let picked = bytes_to_f32(&stream.clone_dtoh(&picked_buf).expect("D2H failed"));
        let doubled = bytes_to_f32(&stream.clone_dtoh(&doubled_buf).expect("D2H failed"));
        assert_eq!(picked, want_picked, "picked for rows={n} index={m}");
        assert_eq!(doubled, want_doubled, "doubled for rows={n} index={m}");
    }
}

/// A/B the graph path against the baseline on a real rfdetr engine.
///
/// This is the only engine in `test/` that reports auxiliary streams, so it is
/// the only one that exercises the non-blocking aux stream install. The toy
/// engines are single-chain and TensorRT gives them zero aux streams, which
/// means they cannot reach that code path at all.
#[test]
#[serial]
fn test_cuda_graph_rfdetr_aux_streams() {
    let ctx = cuda_ctx();
    let stream = ctx.new_stream().expect("failed to create stream");

    let engine_path = test_dir().join("rfdetr_eo_10d_784_b2.engine");
    if !engine_path.exists() {
        eprintln!("skipping test_cuda_graph_rfdetr_aux_streams: engine not present");
        return;
    }

    let mut baseline_engine = {
        let opts = Options::new(engine_path.to_string_lossy().to_string(), None);
        Engine::new(&opts).expect("failed to load baseline rfdetr engine")
    };

    // If this fires the engine was recooked without aux stream fan-out and the
    // test no longer covers what it claims to.
    assert!(
        baseline_engine.get_num_aux_streams() > 0,
        "rfdetr engine reports no auxiliary streams, so this test is vacuous"
    );

    let input_info = &baseline_engine.get_input_dims()[0];
    let batch = input_info.batch.min;
    let input_data = match input_info.dtype == TensorDataType::FP32 {
        true => f32_to_bytes(
            &(0..input_info.elem_count() * batch as usize)
                .map(|i| (i % 256) as f32 / 255.0)
                .collect::<Vec<_>>(),
        ),
        false => (0..input_info.byte_size() * batch as usize)
            .map(|i| (i % 256) as u8)
            .collect(),
    };
    let output_bytes: usize = baseline_engine
        .get_output_dims()
        .iter()
        .map(|t| t.byte_size() * t.batch.max as usize)
        .sum();
    let input_buf = stream.clone_htod(&input_data).expect("H2D failed");

    let mut baseline_out = stream
        .alloc_zeros::<u8>(output_bytes)
        .expect("alloc failed");
    {
        let (ip, _) = input_buf.device_ptr(&stream);
        let (op, _) = baseline_out.device_ptr_mut(&stream);
        baseline_engine
            .infer(&[bind(ip, batch)], &[op], stream.cu_stream())
            .expect("baseline rfdetr inference failed");
    }
    let baseline = bytes_to_f32(&stream.clone_dtoh(&baseline_out).expect("D2H failed"));
    assert!(
        baseline.iter().all(|v| v.is_finite()),
        "baseline output is not finite"
    );
    assert!(
        baseline.iter().any(|&v| v != 0.0),
        "baseline output is all zeros, so the comparison would be vacuous"
    );

    let mut graph_engine = {
        let opts = Options::new(engine_path.to_string_lossy().to_string(), Some(4));
        Engine::new(&opts).expect("failed to load graph rfdetr engine")
    };
    assert!(graph_engine.get_num_aux_streams() > 0);

    let mut graph_out = stream
        .alloc_zeros::<u8>(output_bytes)
        .expect("alloc failed");
    let (ip, _) = input_buf.device_ptr(&stream);
    let (op, _) = graph_out.device_ptr_mut(&stream);

    // First pass captures, second replays. Both must match the baseline.
    for pass in ["capture", "replay"] {
        stream.memset_zeros(&mut graph_out).expect("memset failed");
        graph_engine
            .infer(&[bind(ip, batch)], &[op], stream.cu_stream())
            .unwrap_or_else(|e| panic!("rfdetr graph {pass} failed: {e}"));

        let result = bytes_to_f32(&stream.clone_dtoh(&graph_out).expect("D2H failed"));
        assert_eq!(
            result.len(),
            baseline.len(),
            "rfdetr graph {pass} output length differs from baseline"
        );
        assert!(
            result.iter().all(|v| v.is_finite()),
            "rfdetr graph {pass} output is not finite"
        );

        let max_diff = baseline
            .iter()
            .zip(result.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff == 0.0,
            "rfdetr graph {pass} differs from baseline: max_diff={max_diff}"
        );
    }

    let stats = graph_engine.stats();
    assert_eq!(stats.captures, 1);
    assert_eq!(stats.capture_failures, 0);
    assert_eq!(stats.cached_graphs, 1);
    assert_eq!(stats.graph_launches, 1);
    assert_eq!(stats.plain_enqueues, 1);
    assert!(stats.failures.is_empty(), "{:?}", stats.failures);
}
