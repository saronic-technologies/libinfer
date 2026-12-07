#pragma once

#include "NvInfer.h"
#include <cstdlib>
#include <cuda_runtime.h>
#include <memory>
#include <optional>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>
#include <string>
#include <vector>

#include "rust/cxx.h"

struct EngineMemory;
struct Input;
struct Options;
struct TensorInfo;
enum class TensorDataType : uint8_t;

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
  explicit Engine(const Options &options);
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
  EngineMemory get_memory_breakdown() const;

private:
  struct TensorMetadata {
    std::string name;
    nvinfer1::TensorIOMode ioMode{};
    nvinfer1::DataType dataType{};
    TensorDataType dtype{};
    size_t dataTypeSize = 0;
    nvinfer1::Dims dims{};
    int32_t minBatch = 0;
    int32_t optBatch = 0;
    int32_t maxBatch = 0;
  };

  void resolve_output_batches();

  std::vector<uint32_t> enqueue(rust::Slice<const Input> inputs,
                                rust::Slice<const uint64_t> outputs,
                                cudaStream_t stream);

  std::vector<TensorMetadata> mTensorMetadata;
  std::vector<uint32_t> mOutputLengths;

  std::unique_ptr<nvinfer1::IRuntime> mRuntime;
  std::unique_ptr<nvinfer1::ICudaEngine> mEngine;
  std::unique_ptr<nvinfer1::IExecutionContext> mContext;

  cudaEvent_t mEnqueued = nullptr;
  std::optional<cudaStream_t> mLastStream;

  const std::string kEnginePath;
};

std::unique_ptr<Engine> load_engine(const Options &options);
