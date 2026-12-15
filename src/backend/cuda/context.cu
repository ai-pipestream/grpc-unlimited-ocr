#include "backend/cuda/context.h"
#include "backend/cuda/context_impl.h"

#include <cuda_bf16.h>

#include <stdexcept>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace uocr::cuda {
namespace {
void acquired(const std::shared_ptr<OwnershipTestState>& test, int resource) {
  if (!test) return;
  ++test->acquired[resource];
  if (test->fail_after > 0 && --test->fail_after == 0) throw std::bad_alloc();
}
void released(const std::shared_ptr<OwnershipTestState>& test, int resource, bool success) noexcept {
  if (test && success) ++test->released[resource];
}
std::size_t element_bytes(DType t) {
  switch (t) {
    case DType::kI8: return 1;
    case DType::kBF16: return 2;
    case DType::kF32: return 4;
    case DType::kI64: return 8;
  }
  return 1;
}
}  // namespace

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
  }
}

void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string(static_cast<int>(status)));
  }
}

int device_count() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

DeviceInfo device_info(int index) {
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, index), "cudaGetDeviceProperties");
  check(cudaSetDevice(index), "cudaSetDevice");
  std::size_t free_b = 0, total_b = 0;
  check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
  DeviceInfo info{prop.name, prop.major, prop.minor, free_b, total_b};
  cudaMemPool_t pool;
  check(cudaDeviceGetDefaultMemPool(&pool, index), "cudaDeviceGetDefaultMemPool");
  check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &info.pool_reserved_bytes), "pool reserved");
  check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &info.pool_used_bytes), "pool used");
  return info;
}

Context::Context(int device, std::shared_ptr<OwnershipTestState> test) : impl_(std::make_unique<Impl>()) {
  impl_->test = std::move(test);
  impl_->device = device;
  check(cudaSetDevice(device), "cudaSetDevice");
  check(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking), "cudaStreamCreate");
  acquired(impl_->test, 0);
  check(cublasCreate(&impl_->blas), "cublasCreate");
  acquired(impl_->test, 1);
  check(cublasSetStream(impl_->blas, impl_->stream), "cublasSetStream");
  // Plain fp32 GEMMs stay fp32: no TF32 shortcut on the attention products.
  check(cublasSetMathMode(impl_->blas, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
  check(cublasLtCreate(&impl_->lt), "cublasLtCreate");
  acquired(impl_->test, 2);
  check(cudaMalloc(&impl_->workspace, impl_->workspace_bytes), "cudaMalloc workspace");
  acquired(impl_->test, 3);
  // cuBLAS gets a fixed workspace so its calls can be captured in a graph.
  check(cudaMalloc(&impl_->blas_workspace, impl_->workspace_bytes), "cudaMalloc cuBLAS workspace");
  acquired(impl_->test, 4);
  check(cublasSetWorkspace(impl_->blas, impl_->blas_workspace, impl_->workspace_bytes), "cublasSetWorkspace");
}

Context::Impl::~Impl() noexcept {
  if (stream) (void)cudaStreamSynchronize(stream);
  if (blas) released(test, 1, cublasDestroy(blas) == CUBLAS_STATUS_SUCCESS);
  if (lt) released(test, 2, cublasLtDestroy(lt) == CUBLAS_STATUS_SUCCESS);
  if (blas_workspace) released(test, 4, cudaFree(blas_workspace) == cudaSuccess);
  if (workspace) released(test, 3, cudaFree(workspace) == cudaSuccess);
  if (stream) released(test, 0, cudaStreamDestroy(stream) == cudaSuccess);
}
Context::~Context() = default;

bool Context::capture_active_for_testing() const {
  cudaStreamCaptureStatus status;
  check(cudaStreamIsCapturing(impl_->stream, &status), "cudaStreamIsCapturing");
  return status != cudaStreamCaptureStatusNone;
}

void Context::synchronize() const { check(cudaStreamSynchronize(impl_->stream), "cudaStreamSynchronize"); }

void Context::fail_allocation_after_for_testing(std::int64_t count) const noexcept {
  impl_->allocation_failure_countdown.store(count);
}

void Context::abort_capture() const noexcept {
  cudaStreamCaptureStatus status;
  if (cudaStreamIsCapturing(impl_->stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
    cudaGraph_t graph = nullptr;
    (void)cudaStreamEndCapture(impl_->stream, &graph);
    if (graph) (void)cudaGraphDestroy(graph);
  }
}

bool Context::integrated() const {
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, impl_->device), "cudaGetDeviceProperties");
  return prop.integrated != 0;
}

void Context::require_headroom(std::uint64_t bytes) const {
  // Finish queued frees and release unused pool reservations before admission.
  // Live model and captured-graph allocations remain owned and untouched.
  synchronize();
  cudaMemPool_t pool;
  check(cudaDeviceGetDefaultMemPool(&pool, impl_->device), "cudaDeviceGetDefaultMemPool");
  check(cudaMemPoolTrimTo(pool, 0), "cudaMemPoolTrimTo");
  const auto info = device_info(impl_->device);
  if (info.free_bytes < bytes)
    throw std::runtime_error("CUDA model has insufficient free workspace headroom");
  if (!integrated()) return;
  // Container cgroup v2 mounts expose the effective limit at their root.
  // 'max' and absent files do not impose an additional known limit.
  std::ifstream limit_file("/sys/fs/cgroup/memory.max");
  std::ifstream current_file("/sys/fs/cgroup/memory.current");
  std::uint64_t limit = 0, current = 0;
  if ((limit_file >> limit) && (current_file >> current) &&
      (current >= limit || bytes > limit - current))
    throw std::runtime_error("CUDA integrated GPU container has insufficient shared-memory workspace headroom");
}

struct Graph::Impl {
  std::shared_ptr<OwnershipTestState> test;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  cudaStream_t stream = nullptr;
  ~Impl() noexcept {
    if (exec) released(test, 6, cudaGraphExecDestroy(exec) == cudaSuccess);
    if (graph) released(test, 5, cudaGraphDestroy(graph) == cudaSuccess);
  }
};

Graph::Graph(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Graph::~Graph() = default;

void Graph::launch() const { check(cudaGraphLaunch(impl_->exec, impl_->stream), "cudaGraphLaunch"); }

void Context::begin_capture() const {
  check(cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
}

std::unique_ptr<Graph> Context::end_capture() const {
  auto g = std::make_unique<Graph::Impl>();
  g->test = impl_->test;
  g->stream = impl_->stream;
  check(cudaStreamEndCapture(impl_->stream, &g->graph), "cudaStreamEndCapture");
  acquired(g->test, 5);
  check(cudaGraphInstantiate(&g->exec, g->graph, 0), "cudaGraphInstantiate");
  acquired(g->test, 6);
  return std::make_unique<Graph>(std::move(g));
}

PinnedBuffer::PinnedBuffer(std::size_t bytes) : bytes_(bytes) {
  check(cudaHostAlloc(&data_, bytes, cudaHostAllocDefault), "cudaHostAlloc");
}

PinnedBuffer::~PinnedBuffer() {
  if (data_ != nullptr) cudaFreeHost(data_);
}

void copy_to_device(const Context& ctx, void* device_dst, const PinnedBuffer& src, std::size_t bytes) {
  check(cudaMemcpyAsync(device_dst, src.data(), bytes, cudaMemcpyHostToDevice, ctx.impl().stream), "copy_to_device");
}

void copy_to_host(const Context& ctx, PinnedBuffer& dst, const void* device_src, std::size_t bytes) {
  check(cudaMemcpyAsync(dst.data(), device_src, bytes, cudaMemcpyDeviceToHost, ctx.impl().stream), "copy_to_host");
}

Array::Array(const Context& ctx, DType type, std::int64_t count) : ctx_(&ctx), count_(count), type_(type) {
  const std::size_t bytes = static_cast<std::size_t>(count) * element_bytes(type);
  auto remaining = ctx.impl().allocation_failure_countdown.load();
  while (remaining >= 0) {
    if (remaining == 0) throw std::bad_alloc();
    if (ctx.impl().allocation_failure_countdown.compare_exchange_weak(remaining, remaining - 1)) break;
  }
  if (bytes > 0) check(cudaMallocAsync(&data_, bytes, ctx.impl().stream), "cudaMallocAsync");
}

Array::~Array() {
  if (data_ != nullptr) cudaFreeAsync(data_, ctx_->impl().stream);
}

Array::Array(Array&& o) noexcept
    : ctx_(o.ctx_), data_(std::exchange(o.data_, nullptr)), count_(std::exchange(o.count_, 0)), type_(o.type_) {}

Array& Array::operator=(Array&& o) noexcept {
  if (this != &o) {
    if (data_ != nullptr) cudaFreeAsync(data_, ctx_->impl().stream);
    ctx_ = o.ctx_;
    data_ = std::exchange(o.data_, nullptr);
    count_ = std::exchange(o.count_, 0);
    type_ = o.type_;
  }
  return *this;
}

float* Array::f32() const {
  if (type_ != DType::kF32) throw std::logic_error("Array: not fp32");
  return static_cast<float*>(data_);
}

std::int64_t* Array::i64() const {
  if (type_ != DType::kI64) throw std::logic_error("Array: not int64");
  return static_cast<std::int64_t*>(data_);
}

void Array::upload(const std::int64_t* host, std::int64_t count, std::int64_t offset) {
  if (offset < 0 || offset + count > count_) throw std::out_of_range("Array::upload past the end");
  auto stream = ctx_->impl().stream;
  check(cudaMemcpyAsync(i64() + offset, host, static_cast<std::size_t>(count) * 8, cudaMemcpyHostToDevice, stream),
        "upload i64");
  check(cudaStreamSynchronize(stream), "upload sync");
}

std::int8_t* Array::i8() const {
  if (type_ != DType::kI8) throw std::logic_error("Array: not int8");
  return static_cast<std::int8_t*>(data_);
}

void Array::upload(const std::int8_t* host, std::int64_t count, std::int64_t offset) {
  if (offset < 0 || offset + count > count_) throw std::out_of_range("Array::upload past the end");
  auto stream = ctx_->impl().stream;
  check(cudaMemcpyAsync(i8() + offset, host, static_cast<std::size_t>(count), cudaMemcpyHostToDevice, stream),
        "upload i8");
  check(cudaStreamSynchronize(stream), "upload sync");
}

std::uint16_t* Array::bf16() const {
  if (type_ != DType::kBF16) throw std::logic_error("Array: not bf16");
  return static_cast<std::uint16_t*>(data_);
}

void Array::upload(const float* host, std::int64_t count, std::int64_t offset) {
  if (offset < 0 || offset + count > count_) throw std::out_of_range("Array::upload past the end");
  auto stream = ctx_->impl().stream;
  if (type_ == DType::kF32) {
    check(cudaMemcpyAsync(f32() + offset, host, static_cast<std::size_t>(count) * 4, cudaMemcpyHostToDevice, stream),
          "upload f32");
    check(cudaStreamSynchronize(stream), "upload sync");
    return;
  }
  std::vector<__nv_bfloat16> staged(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) staged[static_cast<std::size_t>(i)] = __float2bfloat16_rn(host[i]);
  check(cudaMemcpyAsync(bf16() + offset, staged.data(), static_cast<std::size_t>(count) * 2, cudaMemcpyHostToDevice,
                        stream),
        "upload bf16");
  check(cudaStreamSynchronize(stream), "upload sync");
}

std::vector<float> Array::download() const {
  if (type_ == DType::kI64 || type_ == DType::kI8) throw std::logic_error("Array::download: integer arrays are not widened");
  auto stream = ctx_->impl().stream;
  std::vector<float> out(static_cast<std::size_t>(count_));
  if (type_ == DType::kF32) {
    check(cudaMemcpyAsync(out.data(), data_, out.size() * 4, cudaMemcpyDeviceToHost, stream), "download f32");
    check(cudaStreamSynchronize(stream), "download sync");
    return out;
  }
  std::vector<__nv_bfloat16> staged(out.size());
  check(cudaMemcpyAsync(staged.data(), data_, out.size() * 2, cudaMemcpyDeviceToHost, stream), "download bf16");
  check(cudaStreamSynchronize(stream), "download sync");
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = __bfloat162float(staged[i]);
  return out;
}

void Array::zero() {
  check(cudaMemsetAsync(data_, 0, static_cast<std::size_t>(count_) * element_bytes(type_),
                        ctx_->impl().stream),
        "zero");
}

}  // namespace uocr::cuda
