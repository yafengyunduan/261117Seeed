#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kERROR) {
            std::snprintf(error.data(), error.size(), "%s", message);
        }
    }
    std::array<char, 1024> error{};
};

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

struct TensorRTSession {
    explicit TensorRTSession(int device) : device(device) {}
    ~TensorRTSession() {
        if (!stream) return;
        cudaSetDevice(device);
        cudaStreamSynchronize(stream);
        for (void* buffer : buffers) {
            if (buffer) cudaFree(buffer);
        }
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        cudaStreamDestroy(stream);
    }

    int binding(const char* name, bool input, nvinfer1::DataType type, std::initializer_list<int> shape) {
        const int index = engine->getBindingIndex(name);
        if (index < 0 || engine->bindingIsInput(index) != input
            || engine->getBindingDataType(index) != type
            || engine->getBindingFormat(index) != nvinfer1::TensorFormat::kLINEAR
            || engine->getLocation(index) != nvinfer1::TensorLocation::kDEVICE) {
            throw std::runtime_error(std::string("Unexpected TensorRT binding: ") + name);
        }
        const auto dims = engine->getBindingDimensions(index);
        if (dims.nbDims != static_cast<int>(shape.size())) {
            throw std::runtime_error(std::string("Unexpected TensorRT rank: ") + name);
        }
        int axis = 0;
        for (int size : shape) {
            if (dims.d[axis++] != size) {
                throw std::runtime_error(std::string("Unexpected TensorRT shape: ") + name);
            }
        }
        return index;
    }

    void allocate(int index, size_t bytes) {
        check_cuda(cudaMalloc(&buffers[index], bytes), "cudaMalloc");
    }

    void open_engine(const char* path) {
        check_cuda(cudaSetDevice(device), "cudaSetDevice");
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
        gpu = properties.name;
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto size = file.tellg();
        if (size <= 0) throw std::runtime_error("Cannot read TensorRT engine");
        std::vector<char> data(static_cast<size_t>(size));
        file.seekg(0);
        if (!file.read(data.data(), size)) throw std::runtime_error("Cannot read TensorRT engine");

        if (!initLibNvInferPlugins(&logger, "")) throw std::runtime_error("Cannot initialize TensorRT plugins");
        runtime.reset(nvinfer1::createInferRuntime(logger));
        if (!runtime) throw std::runtime_error("Cannot create TensorRT runtime");
        engine.reset(runtime->deserializeCudaEngine(data.data(), data.size()));
        if (!engine) throw std::runtime_error(std::string("Cannot deserialize TensorRT engine: ") + logger.error.data());
        if (engine->getNbBindings() != 3 || engine->hasImplicitBatchDimension()) {
            throw std::runtime_error("Expected a TensorRT engine with three explicit bindings");
        }
        context.reset(engine->createExecutionContext());
        if (!context) throw std::runtime_error("Cannot create TensorRT execution context");
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
        check_cuda(cudaEventCreate(&begin), "cudaEventCreate");
        check_cuda(cudaEventCreate(&end), "cudaEventCreate");
    }

    void upload(int index, const void* data, size_t bytes) {
        check_cuda(cudaMemcpyAsync(buffers[index], data, bytes, cudaMemcpyHostToDevice, stream), "copy input to GPU");
    }

    void enqueue() {
        check_cuda(cudaEventRecord(begin, stream), "record inference start");
        if (!context->enqueueV2(buffers.data(), stream, nullptr)) {
            throw std::runtime_error(std::string("TensorRT enqueue failed: ") + logger.error.data());
        }
        check_cuda(cudaEventRecord(end, stream), "record inference end");
    }

    void download(int index, void* data, size_t bytes) {
        check_cuda(cudaMemcpyAsync(data, buffers[index], bytes, cudaMemcpyDeviceToHost, stream), "copy output to host");
    }

    void finish(float* gpu_ms) {
        check_cuda(cudaStreamSynchronize(stream), "synchronize TensorRT inference");
        check_cuda(cudaEventElapsedTime(gpu_ms, begin, end), "measure TensorRT inference");
    }

    int device;
    std::string gpu;
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    std::array<void*, 3> buffers{};
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};
};

struct Detector : TensorRTSession {
    using TensorRTSession::TensorRTSession;

    void open(const char* path) {
        open_engine(path);
        input = binding("images", true, nvinfer1::DataType::kFLOAT, {1, 3, 384, 640});
        boxes = binding("output0", false, nvinfer1::DataType::kFLOAT, {1, 300, 38});
        masks = binding("output1", false, nvinfer1::DataType::kFLOAT, {1, 32, 96, 160});
        allocate(input, image_bytes);
        allocate(boxes, box_bytes);
        allocate(masks, mask_bytes);
    }

    void infer(const float* image, float* detections, float* prototypes, float* gpu_ms) {
        check_cuda(cudaSetDevice(device), "cudaSetDevice");
        upload(input, image, image_bytes);
        enqueue();
        download(boxes, detections, box_bytes);
        download(masks, prototypes, mask_bytes);
        finish(gpu_ms);
    }

    static constexpr size_t image_bytes = 3 * 384 * 640 * sizeof(float);
    static constexpr size_t box_bytes = 300 * 38 * sizeof(float);
    static constexpr size_t mask_bytes = 32 * 96 * 160 * sizeof(float);
    int input{}, boxes{}, masks{};
};

struct TextRecognition : TensorRTSession {
    using TensorRTSession::TensorRTSession;

    void open(const char* path) {
        open_engine(path);
        input = binding("x", true, nvinfer1::DataType::kFLOAT, {1, 3, 48, -1});
        scores = binding("scores", false, nvinfer1::DataType::kFLOAT, {1, -1, 1});
        ids = binding("token_ids", false, nvinfer1::DataType::kINT32, {1, -1, 1});
        const auto min = engine->getProfileDimensions(input, 0, nvinfer1::OptProfileSelector::kMIN);
        const auto max = engine->getProfileDimensions(input, 0, nvinfer1::OptProfileSelector::kMAX);
        if (min.nbDims != 4 || max.nbDims != 4 || min.d[3] != 320 || max.d[3] != 640) {
            throw std::runtime_error("Expected OCR width profile 320..640");
        }
        max_steps = set_width(640);
        allocate(input, 3 * 48 * 640 * sizeof(float));
        allocate(scores, max_steps * sizeof(float));
        allocate(ids, max_steps * sizeof(int32_t));
    }

    int set_width(int width) {
        if (width < 320 || width > 640) throw std::runtime_error("OCR input width outside 320..640");
        if (width == input_width) return steps;
        if (!context->setBindingDimensions(input, nvinfer1::Dims4{1, 3, 48, width})) {
            throw std::runtime_error("Cannot set OCR input width");
        }
        const auto probabilities = context->getBindingDimensions(scores);
        const auto indices = context->getBindingDimensions(ids);
        if (probabilities.nbDims != 3 || indices.nbDims != 3 || probabilities.d[1] <= 0
            || probabilities.d[1] != indices.d[1] || (max_steps && probabilities.d[1] > max_steps)) {
            throw std::runtime_error("Unexpected OCR output dimensions");
        }
        input_width = width;
        steps = probabilities.d[1];
        return steps;
    }

    int infer(const float* image, int width, int32_t* indices, float* probabilities, float* gpu_ms) {
        check_cuda(cudaSetDevice(device), "cudaSetDevice");
        const int count = set_width(width);
        upload(input, image, 3 * 48 * width * sizeof(float));
        enqueue();
        download(ids, indices, count * sizeof(int32_t));
        download(scores, probabilities, count * sizeof(float));
        finish(gpu_ms);
        return count;
    }

    int input{}, scores{}, ids{}, input_width{}, steps{}, max_steps{};
};

}  // namespace

extern "C" void* rebot_yolo_open(const char* path, int device, char* error, size_t size) {
    try {
        auto detector = std::make_unique<Detector>(device);
        detector->open(path);
        return detector.release();
    } catch (const std::exception& exc) {
        std::snprintf(error, size, "%s", exc.what());
        return nullptr;
    }
}

extern "C" int rebot_yolo_infer(void* handle, const float* image, float* boxes, float* masks,
                               float* gpu_ms, char* error, size_t size) {
    auto* detector = static_cast<Detector*>(handle);
    try {
        detector->infer(image, boxes, masks, gpu_ms);
        return 1;
    } catch (const std::exception& exc) {
        cudaStreamSynchronize(detector->stream);
        std::snprintf(error, size, "%s", exc.what());
        return 0;
    }
}

extern "C" void rebot_yolo_close(void* handle) {
    delete static_cast<Detector*>(handle);
}

extern "C" const char* rebot_yolo_gpu_name(void* handle) {
    return static_cast<Detector*>(handle)->gpu.c_str();
}

extern "C" int rebot_yolo_trt_version() {
    return getInferLibVersion();
}

extern "C" void* rebot_ocr_open(const char* path, int device, int* max_steps, char* error, size_t size) {
    try {
        auto session = std::make_unique<TextRecognition>(device);
        session->open(path);
        *max_steps = session->max_steps;
        return session.release();
    } catch (const std::exception& exc) {
        std::snprintf(error, size, "%s", exc.what());
        return nullptr;
    }
}

extern "C" int rebot_ocr_infer(void* handle, const float* image, int width, int32_t* indices, float* probabilities,
                              float* gpu_ms, char* error, size_t size) {
    auto* session = static_cast<TextRecognition*>(handle);
    try {
        return session->infer(image, width, indices, probabilities, gpu_ms);
    } catch (const std::exception& exc) {
        cudaStreamSynchronize(session->stream);
        std::snprintf(error, size, "%s", exc.what());
        return 0;
    }
}

extern "C" void rebot_ocr_close(void* handle) {
    delete static_cast<TextRecognition*>(handle);
}

extern "C" const char* rebot_ocr_gpu_name(void* handle) {
    return static_cast<TextRecognition*>(handle)->gpu.c_str();
}
