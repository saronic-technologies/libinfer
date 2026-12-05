//! # libinfer
//!
//! Rust interface to TensorRT engines. Caller provides device memory
//! and CUDA streams.

use cudarc::driver::sys::{CUdeviceptr, CUstream};
use cxx::{Exception, UniquePtr};

#[cxx::bridge]
mod ffi {
    #[derive(Debug, Clone)]
    enum TensorDataType {
        UINT8,
        FP32,
        INT64,
        BOOL,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct BatchDims {
        min: u32,
        opt: u32,
        max: u32,
    }

    #[derive(Debug, Clone)]
    struct TensorInfo {
        name: String,
        dims: Vec<u32>,
        dtype: TensorDataType,
        batch: BatchDims,
    }

    #[derive(Debug, Clone, Copy)]
    struct Input {
        ptr: u64,
        batch: u32,
    }

    #[derive(Debug, Clone)]
    struct Options {
        path: String,
    }

    /// Per-engine device memory breakdown.
    ///
    /// Covers memory the TensorRT runtime tracks explicitly for a single
    /// engine and execution context on the default optimization profile.
    /// Does not include weight allocations the runtime makes outside the
    /// streaming accounting, CUDA context overhead, or memory held by
    /// other subsystems such as cv-cuda or NVENC. Use a driver-level
    /// query for the full device total.
    #[derive(Debug, Clone, Copy)]
    struct EngineMemory {
        /// Activation and scratch buffer bytes required per execution
        /// context.
        activation_scratch: u64,

        /// Weight bytes marked streamable at engine build time. Zero
        /// unless weight streaming was enabled during build.
        streamable_weights: u64,

        /// Weight bytes currently budgeted to reside on the device.
        /// Equals `streamable_weights` when streaming is disabled.
        resident_weights: u64,

        /// Additional per-execution-context scratch required while
        /// weight streaming is active. Zero when streaming is disabled.
        streaming_scratch: u64,
    }

    unsafe extern "C++" {
        include!("libinfer/src/engine.h");

        type Engine;

        fn load_engine(options: &Options) -> Result<UniquePtr<Engine>>;

        fn get_input_dims(self: &Engine) -> Vec<TensorInfo>;
        fn get_output_dims(self: &Engine) -> Vec<TensorInfo>;
        fn get_output_len(self: &Engine) -> u32;
        fn get_num_inputs(self: &Engine) -> usize;
        fn get_num_outputs(self: &Engine) -> usize;
        fn get_memory_breakdown(self: &Engine) -> EngineMemory;

        /// # Safety
        ///
        /// Pointers and stream must be valid. Device memory must be large
        /// enough for the shapes the input batches produce.
        unsafe fn infer(
            self: Pin<&mut Engine>,
            inputs: &[Input],
            outputs: &[u64],
            stream: u64,
        ) -> Result<Vec<u32>>;

        /// # Safety
        ///
        /// Same as `infer`. Caller must synchronize the stream before
        /// reading outputs.
        unsafe fn infer_async(
            self: Pin<&mut Engine>,
            inputs: &[Input],
            outputs: &[u64],
            stream: u64,
        ) -> Result<Vec<u32>>;
    }
}

pub use ffi::{BatchDims, EngineMemory, Input, Options, TensorDataType, TensorInfo};

impl TensorDataType {
    /// Size in bytes of a single element of this type.
    pub fn byte_size(&self) -> usize {
        if *self == TensorDataType::FP32 {
            4
        } else if *self == TensorDataType::INT64 {
            8
        } else {
            1
        }
    }
}

impl TensorInfo {
    /// Total number of elements per sample (excludes batch dimension).
    pub fn elem_count(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    /// Total byte size per sample.
    pub fn byte_size(&self) -> usize {
        self.elem_count() * self.dtype.byte_size()
    }
}

unsafe impl Send for ffi::Engine {}

/// TensorRT inference engine.
pub struct Engine {
    inner: UniquePtr<ffi::Engine>,
}

impl Engine {
    /// Load a TensorRT engine. The caller must ensure the correct CUDA
    /// device is current before calling this, and that the CUDA context
    /// outlives the engine.
    pub fn new(options: &Options) -> Result<Self, Exception> {
        let inner = ffi::load_engine(options)?;
        Ok(Self { inner })
    }

    /// Run inference synchronously. Returns the leading dimension of each
    /// output.
    pub fn infer(
        &mut self,
        inputs: &[Input],
        outputs: &[CUdeviceptr],
        stream: CUstream,
    ) -> Result<Vec<u32>, Exception> {
        unsafe { self.inner.pin_mut().infer(inputs, outputs, stream as u64) }
    }

    /// Enqueue inference and return immediately. Returns the leading
    /// dimension of each output.
    pub fn infer_async(
        &mut self,
        inputs: &[Input],
        outputs: &[CUdeviceptr],
        stream: CUstream,
    ) -> Result<Vec<u32>, Exception> {
        unsafe {
            self.inner
                .pin_mut()
                .infer_async(inputs, outputs, stream as u64)
        }
    }

    /// Get input tensor metadata.
    pub fn get_input_dims(&self) -> Vec<TensorInfo> {
        self.inner.get_input_dims().into_iter().collect()
    }

    /// Get output tensor metadata.
    pub fn get_output_dims(&self) -> Vec<TensorInfo> {
        self.inner.get_output_dims().into_iter().collect()
    }

    /// Number of input tensors.
    pub fn get_num_inputs(&self) -> usize {
        self.inner.get_num_inputs()
    }

    /// Number of output tensors.
    pub fn get_num_outputs(&self) -> usize {
        self.inner.get_num_outputs()
    }

    /// Output length (elements) of the first output tensor.
    pub fn get_output_len(&self) -> u32 {
        self.inner.get_output_len()
    }

    /// Device memory breakdown for this engine.
    pub fn memory(&self) -> EngineMemory {
        self.inner.get_memory_breakdown()
    }
}

unsafe impl Send for Engine {}
