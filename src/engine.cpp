#include "engine.h"

#include <NvInferPlugin.h>
#include <NvInferPluginUtils.h>
#include <NvInferRuntimeBase.h>
#include <algorithm>
#include <cctype>
#include <fstream>
#include <mutex>
#include <sstream>

#include "libinfer/src/lib.rs.h"

using namespace nvinfer1;

static Logger &getGlobalLogger() {
  static Logger *instance = new Logger();
  return *instance;
}

static size_t getDataTypeSize(DataType dt) {
  switch (dt) {
  case DataType::kFLOAT:
    return 4;
  case DataType::kUINT8:
    return 1;
  case DataType::kINT64:
    return 8;
  case DataType::kBOOL:
    return 1;
  default:
    throw std::runtime_error("Unsupported tensor data type");
  }
}

static TensorDataType toTensorDataType(DataType dt) {
  switch (dt) {
  case DataType::kFLOAT:
    return TensorDataType::FP32;
  case DataType::kUINT8:
    return TensorDataType::UINT8;
  case DataType::kINT64:
    return TensorDataType::INT64;
  case DataType::kBOOL:
    return TensorDataType::BOOL;
  default:
    throw std::runtime_error("Unsupported tensor data type");
  }
}

static void checkCudaErrorCode(cudaError_t code) {
  if (code != 0) {
    std::string errMsg =
        "CUDA operation failed with code: " + std::to_string(code) + "(" +
        cudaGetErrorName(code) + "), with message: " + cudaGetErrorString(code);
    throw std::runtime_error(errMsg);
  }
}

std::unique_ptr<Engine> load_engine(const Options &options) {
  auto engine = std::make_unique<Engine>(options);
  engine->load();
  return engine;
}

static bool isLogLevel(const std::string &s) {
  return s == "off" || s == "error" || s == "warn" || s == "info" ||
         s == "debug" || s == "trace";
}

// The RUST_LOG level for the libinfer target, lowercased. A libinfer
// directive takes precedence over a bare global level, and a bare libinfer
// directive means trace. Empty when neither is present.
static std::string rustLogLevel() {
  const char *env = getenv("RUST_LOG");
  if (env == nullptr) {
    return "";
  }
  std::string global;
  std::string target;
  std::stringstream spec(env);
  std::string directive;
  while (std::getline(spec, directive, ',')) {
    std::transform(directive.begin(), directive.end(), directive.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    const auto eq = directive.find('=');
    if (eq == std::string::npos) {
      if (isLogLevel(directive)) {
        global = directive;
      } else if (directive == "libinfer") {
        target = "trace";
      }
    } else if (directive.substr(0, eq) == "libinfer") {
      target = directive.substr(eq + 1);
    }
  }
  return target.empty() ? global : target;
}

Logger::Logger() {
  const std::string level = rustLogLevel();
  if (level == "off") {
    reportableSeverity = Severity::kINTERNAL_ERROR;
  } else if (level == "error") {
    reportableSeverity = Severity::kERROR;
  } else if (level == "info") {
    reportableSeverity = Severity::kINFO;
  } else if (level == "debug" || level == "trace") {
    reportableSeverity = Severity::kVERBOSE;
  }
}

static void init_globals() {
  spdlog::set_pattern("%+", spdlog::pattern_time_type::utc);
  spdlog::set_default_logger(spdlog::stderr_color_mt("libinfer"));

  const std::string level = rustLogLevel();
  if (level == "off") {
    spdlog::set_level(spdlog::level::off);
  } else if (level == "error") {
    spdlog::set_level(spdlog::level::err);
  } else if (level == "info") {
    spdlog::set_level(spdlog::level::info);
  } else if (level == "debug" || level == "trace") {
    spdlog::set_level(spdlog::level::debug);
  } else {
    spdlog::set_level(spdlog::level::warn);
  }

  if (!initLibNvInferPlugins(&getGlobalLogger(), "")) {
    throw std::runtime_error("Failed to initialize TensorRT plugins");
  }
}

static Dims inputProfileShape(const ICudaEngine &engine, const char *name,
                              OptProfileSelector selector) {
  const Dims shape = engine.getProfileShape(name, 0, selector);
  if (shape.nbDims < 1 || shape.d[0] < 0) {
    throw std::runtime_error("Input has no leading batch dimension: " +
                             std::string(name));
  }
  return shape;
}

Engine::Engine(const Options &options) : kEnginePath(options.path) {
  static std::once_flag globals_init;
  std::call_once(globals_init, init_globals);
}

Engine::~Engine() {
  if (mEnqueued != nullptr) {
    cudaEventDestroy(mEnqueued);
  }
}

void Engine::load() {
  std::ifstream file(kEnginePath, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    throw std::runtime_error("Could not open engine file: " + kEnginePath);
  }

  std::streamsize size = file.tellg();
  file.seekg(0, std::ios::beg);
  if (file.fail()) {
    throw std::runtime_error("Failed to seek in engine file: " + kEnginePath);
  }

  std::vector<char> buffer(size);
  if (!file.read(buffer.data(), size)) {
    throw std::runtime_error("Unable to read engine file: " + kEnginePath);
  }

  mRuntime = std::unique_ptr<IRuntime>{createInferRuntime(getGlobalLogger())};
  if (!mRuntime) {
    throw std::runtime_error("Runtime not initialized");
  }

  // Caller is responsible for setting the CUDA device via CudaContext
  // before constructing the engine.
  mEngine = std::unique_ptr<ICudaEngine>(
      mRuntime->deserializeCudaEngine(buffer.data(), buffer.size()));
  if (!mEngine) {
    throw std::runtime_error("Engine deserialization failed: " + kEnginePath);
  }

  mContext =
      std::unique_ptr<IExecutionContext>(mEngine->createExecutionContext());
  if (!mContext) {
    throw std::runtime_error("Could not create execution context: " +
                             kEnginePath);
  }

  checkCudaErrorCode(
      cudaEventCreateWithFlags(&mEnqueued, cudaEventDisableTiming));

  mOutputLengths.clear();
  mTensorMetadata.clear();
  mTensorMetadata.reserve(mEngine->getNbIOTensors());

  for (int i = 0; i < mEngine->getNbIOTensors(); ++i) {
    const auto tensorName = mEngine->getIOTensorName(i);
    const auto tensorType = mEngine->getTensorIOMode(tensorName);
    const auto tensorShape = mEngine->getTensorShape(tensorName);
    const auto tensorDataType = mEngine->getTensorDataType(tensorName);

    TensorMetadata metadata;
    metadata.name = std::string(tensorName);
    metadata.ioMode = tensorType;
    metadata.dataType = tensorDataType;
    metadata.dtype = toTensorDataType(tensorDataType);
    metadata.dataTypeSize = getDataTypeSize(tensorDataType);
    metadata.dims = tensorShape;

    for (int j = 1; j < tensorShape.nbDims; ++j) {
      if (tensorShape.d[j] < 0) {
        throw std::runtime_error("Tensor '" + metadata.name + "' in " +
                                 kEnginePath +
                                 " has a dynamic non-batch dimension");
      }
    }

    if (tensorType == TensorIOMode::kINPUT) {
      metadata.minBatch =
          inputProfileShape(*mEngine, tensorName, OptProfileSelector::kMIN)
              .d[0];
      metadata.optBatch =
          inputProfileShape(*mEngine, tensorName, OptProfileSelector::kOPT)
              .d[0];
      metadata.maxBatch =
          inputProfileShape(*mEngine, tensorName, OptProfileSelector::kMAX)
              .d[0];
    } else if (tensorType == TensorIOMode::kOUTPUT) {
      uint32_t outputLen = 1;
      for (int j = 1; j < tensorShape.nbDims; ++j) {
        outputLen *= tensorShape.d[j];
      }
      mOutputLengths.push_back(outputLen);
    } else {
      throw std::runtime_error(
          "Error, IO Tensor is neither an input or output!");
    }
    mTensorMetadata.push_back(std::move(metadata));
  }

  resolve_output_batches();
}

void Engine::resolve_output_batches() {
  const OptProfileSelector selectors[] = {OptProfileSelector::kMIN,
                                          OptProfileSelector::kOPT,
                                          OptProfileSelector::kMAX};
  for (const auto selector : selectors) {
    for (const auto &meta : mTensorMetadata) {
      if (meta.ioMode != TensorIOMode::kINPUT) {
        continue;
      }
      const Dims shape =
          inputProfileShape(*mEngine, meta.name.c_str(), selector);
      if (!mContext->setInputShape(meta.name.c_str(), shape)) {
        throw std::runtime_error("Failed to set profile shape for input: " +
                                 meta.name);
      }
    }
    for (auto &meta : mTensorMetadata) {
      if (meta.ioMode != TensorIOMode::kOUTPUT) {
        continue;
      }
      const Dims shape = mContext->getTensorShape(meta.name.c_str());
      if (shape.nbDims < 1 || shape.d[0] < 0) {
        throw std::runtime_error(
            "Output leading dimension does not follow from input shapes: " +
            meta.name);
      }
      switch (selector) {
      case OptProfileSelector::kMIN:
        meta.minBatch = shape.d[0];
        break;
      case OptProfileSelector::kOPT:
        meta.optBatch = shape.d[0];
        break;
      case OptProfileSelector::kMAX:
        meta.maxBatch = shape.d[0];
        break;
      }
    }
  }
}

std::vector<uint32_t> Engine::enqueue(rust::Slice<const Input> inputs,
                                      rust::Slice<const uint64_t> outputs,
                                      cudaStream_t stream) {
  if (inputs.size() != get_num_inputs()) {
    throw std::runtime_error("Expected " + std::to_string(get_num_inputs()) +
                             " inputs, got " + std::to_string(inputs.size()));
  }
  if (outputs.size() != get_num_outputs()) {
    throw std::runtime_error("Expected " + std::to_string(get_num_outputs()) +
                             " output pointers, got " +
                             std::to_string(outputs.size()));
  }

  size_t inputIdx = 0;
  size_t outputIdx = 0;

  for (size_t i = 0; i < mTensorMetadata.size(); ++i) {
    const auto &meta = mTensorMetadata[i];

    if (meta.ioMode == TensorIOMode::kINPUT) {
      const uint32_t batch = inputs[inputIdx].batch;
      if (batch < static_cast<uint32_t>(meta.minBatch)) {
        throw std::runtime_error(
            "Batch size " + std::to_string(batch) + " for '" + meta.name +
            "' is less than minimum: " + std::to_string(meta.minBatch));
      }
      if (batch > static_cast<uint32_t>(meta.maxBatch)) {
        throw std::runtime_error(
            "Batch size " + std::to_string(batch) + " for '" + meta.name +
            "' is greater than maximum: " + std::to_string(meta.maxBatch));
      }
      Dims inputDims = meta.dims;
      inputDims.d[0] = batch;
      if (!mContext->setInputShape(meta.name.c_str(), inputDims)) {
        throw std::runtime_error("Failed to set input shape for tensor: " +
                                 meta.name);
      }
      if (!mContext->setTensorAddress(
              meta.name.c_str(),
              reinterpret_cast<void *>(inputs[inputIdx].ptr))) {
        throw std::runtime_error("Unable to set tensor address for: " +
                                 meta.name);
      }
      inputIdx++;
    } else {
      if (!mContext->setTensorAddress(
              meta.name.c_str(),
              reinterpret_cast<void *>(outputs[outputIdx]))) {
        throw std::runtime_error("Unable to set tensor address for: " +
                                 meta.name);
      }
      outputIdx++;
    }
  }

  if (!mContext->allInputDimensionsSpecified()) {
    throw std::runtime_error("Error, not all required dimensions specified.");
  }

  std::vector<uint32_t> outputBatches;
  outputBatches.reserve(outputs.size());
  for (const auto &meta : mTensorMetadata) {
    if (meta.ioMode != TensorIOMode::kOUTPUT) {
      continue;
    }
    const Dims shape = mContext->getTensorShape(meta.name.c_str());
    if (shape.nbDims < 1 || shape.d[0] < 0) {
      throw std::runtime_error("Unresolved shape for output tensor: " +
                               meta.name);
    }
    if (shape.d[0] > meta.maxBatch) {
      throw std::runtime_error(
          "Output '" + meta.name + "' leading dimension " +
          std::to_string(shape.d[0]) +
          " exceeds reported maximum: " + std::to_string(meta.maxBatch));
    }
    outputBatches.push_back(static_cast<uint32_t>(shape.d[0]));
  }

  if (mLastStream && *mLastStream != stream) {
    checkCudaErrorCode(cudaStreamWaitEvent(stream, mEnqueued, 0));
  }
  if (!mContext->enqueueV3(stream)) {
    throw std::runtime_error("Inference execution failed");
  }
  checkCudaErrorCode(cudaEventRecord(mEnqueued, stream));
  mLastStream = stream;
  return outputBatches;
}

rust::Vec<uint32_t> Engine::infer(rust::Slice<const Input> inputs,
                                  rust::Slice<const uint64_t> outputs,
                                  uint64_t stream) {
  auto outputBatches = infer_async(inputs, outputs, stream);
  checkCudaErrorCode(
      cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
  return outputBatches;
}

rust::Vec<uint32_t> Engine::infer_async(rust::Slice<const Input> inputs,
                                        rust::Slice<const uint64_t> outputs,
                                        uint64_t stream) {
  const auto outputBatches =
      enqueue(inputs, outputs, reinterpret_cast<cudaStream_t>(stream));
  rust::Vec<uint32_t> rv;
  rv.reserve(outputBatches.size());
  for (const auto b : outputBatches) {
    rv.push_back(b);
  }
  return rv;
}

rust::Vec<TensorInfo> Engine::get_input_dims() const {
  rust::Vec<TensorInfo> result;
  for (const auto &meta : mTensorMetadata) {
    if (meta.ioMode == TensorIOMode::kINPUT) {
      TensorInfo info{};
      info.name = meta.name;
      for (int j = 1; j < meta.dims.nbDims; ++j) {
        info.dims.push_back(static_cast<uint32_t>(meta.dims.d[j]));
      }
      info.dtype = meta.dtype;
      info.batch.min = static_cast<uint32_t>(meta.minBatch);
      info.batch.opt = static_cast<uint32_t>(meta.optBatch);
      info.batch.max = static_cast<uint32_t>(meta.maxBatch);
      result.push_back(std::move(info));
    }
  }
  return result;
}

rust::Vec<TensorInfo> Engine::get_output_dims() const {
  rust::Vec<TensorInfo> result;
  for (const auto &meta : mTensorMetadata) {
    if (meta.ioMode == TensorIOMode::kOUTPUT) {
      TensorInfo info{};
      info.name = meta.name;
      for (int j = 1; j < meta.dims.nbDims; ++j) {
        info.dims.push_back(static_cast<uint32_t>(meta.dims.d[j]));
      }
      info.dtype = meta.dtype;
      info.batch.min = static_cast<uint32_t>(meta.minBatch);
      info.batch.opt = static_cast<uint32_t>(meta.optBatch);
      info.batch.max = static_cast<uint32_t>(meta.maxBatch);
      result.push_back(std::move(info));
    }
  }
  return result;
}

uint32_t Engine::get_output_len() const {
  return mOutputLengths.empty() ? 0 : mOutputLengths[0];
}

size_t Engine::get_num_inputs() const {
  size_t count = 0;
  for (const auto &meta : mTensorMetadata) {
    if (meta.ioMode == TensorIOMode::kINPUT) {
      count++;
    }
  }
  return count;
}

size_t Engine::get_num_outputs() const {
  size_t count = 0;
  for (const auto &meta : mTensorMetadata) {
    if (meta.ioMode == TensorIOMode::kOUTPUT) {
      count++;
    }
  }
  return count;
}

EngineMemory Engine::get_memory_breakdown() const {
  // getStreamableWeightsSize returns 0 for engines not built with
  // BuilderFlag::kWEIGHT_STREAMING. Calling the V2 budget or scratch queries
  // on such an engine logs a TRT API-usage error. Skip them when streaming
  // is disabled.
  uint64_t streamable =
      static_cast<uint64_t>(mEngine->getStreamableWeightsSize());
  uint64_t resident_weights = 0;
  uint64_t streaming_scratch = 0;
  if (streamable > 0) {
    resident_weights =
        static_cast<uint64_t>(mEngine->getWeightStreamingBudgetV2());
    streaming_scratch =
        static_cast<uint64_t>(mEngine->getWeightStreamingScratchMemorySize());
  }

  return EngineMemory{
      static_cast<uint64_t>(mEngine->getDeviceMemorySizeV2()),
      streamable,
      resident_weights,
      streaming_scratch,
  };
}
