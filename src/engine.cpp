#include "engine.h"

#include <NvInferPlugin.h>
#include <NvInferPluginUtils.h>
#include <NvInferRuntimeBase.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <mutex>
#include <sstream>

#include "libinfer/src/lib.rs.h"

using namespace nvinfer1;

static Logger &getGlobalLogger() {
  static Logger instance;
  return instance;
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

template <typename T> static void resize(rust::Vec<T> &v, size_t len) {
  v.reserve(len);
  while (v.size() < len) {
    v.push_back(T{});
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

static void init_logger() {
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

constexpr uint32_t kMaxConsecutiveCaptureFailures = 3;

static bool streamIsCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  checkCudaErrorCode(cudaStreamIsCapturing(stream, &status));
  return status != cudaStreamCaptureStatusNone;
}

static std::string describeBatches(const std::vector<uint32_t> &batches) {
  std::string out;
  for (size_t i = 0; i < batches.size(); ++i) {
    if (i > 0) {
      out += 'x';
    }
    out += std::to_string(batches[i]);
  }
  return out;
}

bool Engine::CachedGraph::matches(rust::Slice<const Input> inputs,
                                  rust::Slice<const uint64_t> outputs) const {
  if (inputs.size() != inputPtrs.size() ||
      outputs.size() != outputPtrs.size()) {
    return false;
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].ptr != inputPtrs[i] || inputs[i].batch != inputBatches[i]) {
      return false;
    }
  }
  return std::equal(outputs.begin(), outputs.end(), outputPtrs.begin());
}

Engine::Engine(const Options &options)
    : kEnginePath(options.path),
      mCudaGraphCacheSize(options.cuda_graph_cache_size) {
  static std::once_flag logger_init;
  std::call_once(logger_init, init_logger);
}

Engine::~Engine() {
  for (auto &entry : mGraphCache) {
    cudaGraphExecDestroy(entry.exec);
  }
  mGraphCache.clear();

  // Tear the execution context down before the auxiliary streams it holds
  // pointers to, so TensorRT never sees a destroyed stream.
  mContext.reset();

  for (cudaStream_t auxStream : mAuxStreams) {
    cudaStreamDestroy(auxStream);
  }
  mAuxStreams.clear();
}

void Engine::load() {
  initLibNvInferPlugins(&mLogger, "");

  std::ifstream file(kEnginePath, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    throw std::runtime_error("Could not open engine file");
  }

  std::streamsize size = file.tellg();
  file.seekg(0, std::ios::beg);
  if (file.fail()) {
    throw std::runtime_error("Failed to seek in engine file");
  }

  std::vector<char> buffer(size);
  if (!file.read(buffer.data(), size)) {
    throw std::runtime_error("Unable to read engine file");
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
    throw std::runtime_error("Engine deserialization failed");
  }

  mContext =
      std::unique_ptr<IExecutionContext>(mEngine->createExecutionContext());
  if (!mContext) {
    throw std::runtime_error("Could not create execution context");
  }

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
    metadata.dataTypeSize = getDataTypeSize(tensorDataType);
    metadata.dims = tensorShape;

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

  // A graph freezes shape tensor values, which the cache key does not cover.
  if (mCudaGraphCacheSize >= 0) {
    for (int i = 0; i < mEngine->getNbIOTensors(); ++i) {
      const char *name = mEngine->getIOTensorName(i);
      if (mEngine->isShapeInferenceIO(name)) {
        spdlog::warn("Disabling CUDA graphs: '{}' is a shape tensor", name);
        mCudaGraphCacheSize = -1;
        break;
      }
    }
  }

  install_aux_streams();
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

void Engine::install_aux_streams() {
  const int32_t nbAuxStreams = mEngine->getNbAuxStreams();
  if (nbAuxStreams <= 0) {
    return;
  }

  // TensorRT creates its own auxiliary streams as blocking streams, which
  // implicitly synchronize with the legacy default stream. enqueueV3 inserts
  // event syncs between the main stream and those aux streams, so a graph
  // capture spans them. Any legacy stream activity anywhere in the process
  // then invalidates the capture with cudaErrorStreamCaptureImplicit, and
  // TensorRT surfaces that as a Myelin check failure. Owning the streams and
  // creating them non-blocking removes the legacy stream dependency.
  mAuxStreams.reserve(static_cast<size_t>(nbAuxStreams));
  for (int32_t i = 0; i < nbAuxStreams; ++i) {
    cudaStream_t auxStream = nullptr;
    checkCudaErrorCode(
        cudaStreamCreateWithFlags(&auxStream, cudaStreamNonBlocking));
    mAuxStreams.push_back(auxStream);
  }

  spdlog::debug("Created {} non-blocking auxiliary streams",
                mAuxStreams.size());
}

bool Engine::enqueueV3(cudaStream_t stream) {
  if (!mAuxStreams.empty()) {
    mContext->setAuxStreams(mAuxStreams.data(),
                            static_cast<int32_t>(mAuxStreams.size()));
  }
  return mContext->enqueueV3(stream);
}

size_t Engine::get_num_aux_streams() const { return mAuxStreams.size(); }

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

  std::vector<uint32_t> batches;
  batches.reserve(inputs.size());
  for (const auto &input : inputs) {
    batches.push_back(input.batch);
  }

  if (mCudaGraphCacheSize >= 0 && !streamIsCapturing(stream)) {
    for (auto &entry : mGraphCache) {
      if (entry.matches(inputs, outputs)) {
        entry.lastUsed = ++mGraphCacheTick;
        const cudaError_t status = cudaGraphLaunch(entry.exec, stream);
        if (status != cudaSuccess) {
          cudaGetLastError();
          recordFailure(FailureSite::GraphLaunch, status);
          checkCudaErrorCode(status);
        }
        mGraphLaunches++;
        return outputBatches;
      }
    }

    if (stream != nullptr && stream != cudaStreamLegacy &&
        mConsecutiveCaptureFailures < kMaxConsecutiveCaptureFailures) {
      capture(inputs, outputs, batches, stream);
      return outputBatches;
    }
  }

  enqueueOrThrow(batches, stream);
  return outputBatches;
}

void Engine::enqueueOrThrow(const std::vector<uint32_t> &batches,
                            cudaStream_t stream) {
  if (batches != mLastEnqueuedBatches) {
    mShapeChanges++;
  }
  mLastEnqueuedBatches = batches;
  if (!enqueueV3(stream)) {
    recordFailure(FailureSite::Enqueue, cudaGetLastError());
    throw std::runtime_error("Inference execution failed");
  }
  mPlainEnqueues++;
}

void Engine::capture(rust::Slice<const Input> inputs,
                     rust::Slice<const uint64_t> outputs,
                     const std::vector<uint32_t> &batches,
                     cudaStream_t stream) {
  const auto started = std::chrono::steady_clock::now();

  // Warm-up: flush deferred shape updates before capturing. TRT does
  // CPU-side shape work on the first enqueueV3 after a shape change.
  // Capturing that is unsafe.
  // The warm-up output is this call's result, so the new graph is not launched.
  enqueueOrThrow(batches, stream);
  const cudaError_t syncStatus = cudaStreamSynchronize(stream);
  if (syncStatus != cudaSuccess) {
    cudaGetLastError();
    recordFailure(FailureSite::Enqueue, syncStatus);
    checkCudaErrorCode(syncStatus);
  }

  bool failed = false;
  cudaError_t status =
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graphExec = nullptr;
  if (status == cudaSuccess) {
    const bool enqueueOk = enqueueV3(stream);
    status = cudaStreamEndCapture(stream, &graph);
    if (status == cudaSuccess && !enqueueOk) {
      status = cudaGetLastError();
      failed = true;
    }
  }
  if (status == cudaSuccess && !failed) {
    status = cudaGraphInstantiate(&graphExec, graph, 0);
  }
  failed = failed || status != cudaSuccess;
  if (graph != nullptr) {
    cudaGraphDestroy(graph);
  }

  mCaptures++;
  const uint64_t elapsed = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - started)
          .count());
  mCaptureHostNsTotal += elapsed;
  mCaptureHostNsMax = std::max(mCaptureHostNsMax, elapsed);

  // A failed capture leaves its error latched on this thread, where the next
  // runtime launch would report it as its own. Clear it. The warm-up already
  // produced this call's result, and the next miss captures again.
  cudaGetLastError();
  if (failed) {
    mCaptureFailures++;
    mConsecutiveCaptureFailures++;
    recordFailure(FailureSite::Capture, status);
    spdlog::warn("CUDA graph capture failed for batches={}: {}",
                 describeBatches(batches), cudaGetErrorName(status));
    if (mConsecutiveCaptureFailures == kMaxConsecutiveCaptureFailures) {
      spdlog::warn("Stopping CUDA graph capture after {} consecutive failures",
                   kMaxConsecutiveCaptureFailures);
    }
    return;
  }
  mConsecutiveCaptureFailures = 0;

  if (mCudaGraphCacheSize > 0 &&
      mGraphCache.size() >= static_cast<size_t>(mCudaGraphCacheSize)) {
    auto lru = std::min_element(
        mGraphCache.begin(), mGraphCache.end(),
        [](const auto &a, const auto &b) { return a.lastUsed < b.lastUsed; });
    spdlog::debug("Evicting CUDA graph for batches={}",
                  describeBatches(lru->inputBatches));
    cudaGraphExecDestroy(lru->exec);
    mGraphCache.erase(lru);
    mEvictions++;
  }

  CachedGraph cached;
  cached.exec = graphExec;
  for (const auto &input : inputs) {
    cached.inputPtrs.push_back(input.ptr);
  }
  cached.inputBatches = batches;
  cached.outputPtrs.assign(outputs.begin(), outputs.end());
  cached.lastUsed = ++mGraphCacheTick;
  mGraphCache.push_back(std::move(cached));
}

void Engine::recordFailure(FailureSite site, cudaError_t code) {
  const int32_t cudaError = static_cast<int32_t>(code);
  for (auto &failure : mFailures) {
    if (failure.site == site && failure.cudaError == cudaError) {
      failure.count++;
      return;
    }
  }
  mFailures.push_back(FailureCount{site, cudaError, 1});
}

EngineStats Engine::get_stats() const {
  EngineStats stats{};
  stats.graph_launches = mGraphLaunches;
  stats.plain_enqueues = mPlainEnqueues;
  stats.captures = mCaptures;
  stats.capture_failures = mCaptureFailures;
  stats.capture_disabled =
      mConsecutiveCaptureFailures >= kMaxConsecutiveCaptureFailures;
  stats.evictions = mEvictions;
  stats.cached_graphs = mGraphCache.size();
  stats.capture_host_ns_total = mCaptureHostNsTotal;
  stats.capture_host_ns_max = mCaptureHostNsMax;
  stats.shape_changes = mShapeChanges;
  for (const auto &failure : mFailures) {
    stats.failures.push_back(
        EnqueueFailure{failure.site, failure.cudaError, failure.count});
  }
  return stats;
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
      resize(info.dims, 0);
      for (int j = 1; j < meta.dims.nbDims; ++j) {
        info.dims.push_back(static_cast<uint32_t>(meta.dims.d[j]));
      }
      info.dtype = toTensorDataType(meta.dataType);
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
      resize(info.dims, 0);
      for (int j = 1; j < meta.dims.nbDims; ++j) {
        info.dims.push_back(static_cast<uint32_t>(meta.dims.d[j]));
      }
      info.dtype = toTensorDataType(meta.dataType);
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
