#pragma once

#include "NvInfer.h"
#include <cstdlib>
#include <cuda_runtime.h>
#include <memory>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>
#include <string>
#include <vector>

#include "rust/cxx.h"

struct EngineMemory;
struct EngineStats;
struct Input;
struct Options;
struct TensorInfo;
enum class TensorDataType : uint8_t;
enum class FailureSite : uint8_t;

class Logger : public nvinfer1::ILogger {
public:
  nvinfer1::ILogger::Severity reportableSeverity =
      nvinfer1::ILogger::Severity::kWARNING;

  explicit Logger();

  void log(nvinfer1::ILogger::Severity severity,
           const char *msg) noexcept override {
    if (severity > reportableSeverity) {
      return;
    }
    switch (severity) {
    case nvinfer1::ILogger::Severity::kINTERNAL_ERROR:
      spdlog::critical(msg);
      break;
    case nvinfer1::ILogger::Severity::kERROR:
      spdlog::error(msg);
      break;
    case nvinfer1::ILogger::Severity::kWARNING:
      spdlog::warn(msg);
      break;
    case nvinfer1::ILogger::Severity::kINFO:
      spdlog::info(msg);
      break;
    default:
      spdlog::debug(msg);
      break;
    }
  }
};

class Engine {
public:
  Engine(const Options &options);
  ~Engine();

  void load();

  // Enqueue inference with caller-provided device pointers, stream, and a
  // leading dimension per input. Synchronizes the stream before returning.
  // Returns the leading dimension of each output.
  rust::Vec<uint32_t> infer(rust::Slice<const Input> inputs,
                            rust::Slice<const uint64_t> outputs,
                            uint64_t stream);

  // Same as infer() but does not synchronize. Caller is responsible.
  rust::Vec<uint32_t> infer_async(rust::Slice<const Input> inputs,
                                  rust::Slice<const uint64_t> outputs,
                                  uint64_t stream);

  rust::Vec<TensorInfo> get_input_dims() const;
  rust::Vec<TensorInfo> get_output_dims() const;
  uint32_t get_output_len() const;
  size_t get_num_inputs() const;
  size_t get_num_outputs() const;
  // Number of user-owned non-blocking auxiliary streams handed to
  // TensorRT. Zero when the engine does not fan out.
  size_t get_num_aux_streams() const;
  EngineMemory get_memory_breakdown() const;
  EngineStats get_stats() const;

private:
  struct TensorMetadata {
    std::string name;
    nvinfer1::TensorIOMode ioMode;
    nvinfer1::DataType dataType;
    size_t dataTypeSize;
    nvinfer1::Dims dims;
    int32_t minBatch = 0;
    int32_t optBatch = 0;
    int32_t maxBatch = 0;
  };

  void resolve_output_batches();

  std::vector<uint32_t> enqueue(rust::Slice<const Input> inputs,
                                rust::Slice<const uint64_t> outputs,
                                cudaStream_t stream);

  // Replaces TensorRT's internal auxiliary streams with non-blocking
  // streams we own. Must run before any enqueue.
  void install_aux_streams();

  bool enqueueV3(cudaStream_t stream);
  void enqueueOrThrow(const std::vector<uint32_t> &batches,
                      cudaStream_t stream);
  bool capture(rust::Slice<const Input> inputs,
               rust::Slice<const uint64_t> outputs,
               const std::vector<uint32_t> &batches, cudaStream_t stream);
  void recordFailure(FailureSite site, cudaError_t code);

  std::vector<TensorMetadata> mTensorMetadata;
  std::vector<uint32_t> mOutputLengths;

  std::unique_ptr<nvinfer1::IRuntime> mRuntime;
  std::unique_ptr<nvinfer1::ICudaEngine> mEngine;
  std::unique_ptr<nvinfer1::IExecutionContext> mContext;
  Logger mLogger;

  const std::string kEnginePath;
  int32_t mCudaGraphCacheSize; // <0 disabled, 0 unlimited, >0 max entries

  struct CachedGraph {
    cudaGraphExec_t exec;
    std::vector<uint64_t> inputPtrs;
    std::vector<uint32_t> inputBatches;
    std::vector<uint64_t> outputPtrs;
    uint64_t lastUsed;

    bool matches(rust::Slice<const Input> inputs,
                 rust::Slice<const uint64_t> outputs) const;
  };

  std::vector<CachedGraph> mGraphCache;
  uint64_t mGraphCacheTick = 0;
  std::vector<uint32_t> mLastEnqueuedBatches;

  struct FailureCount {
    FailureSite site;
    int32_t cudaError;
    uint64_t count;
  };

  uint64_t mGraphLaunches = 0;
  uint64_t mPlainEnqueues = 0;
  uint64_t mCaptures = 0;
  uint64_t mCaptureFailures = 0;
  uint64_t mEvictions = 0;
  uint64_t mCaptureHostNsTotal = 0;
  uint64_t mCaptureHostNsMax = 0;
  uint64_t mShapeChanges = 0;
  std::vector<FailureCount> mFailures;

  std::vector<cudaStream_t> mAuxStreams;
};

std::unique_ptr<Engine> load_engine(const Options &options);
