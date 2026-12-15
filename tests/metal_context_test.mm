#include "backend/metal/context_impl.h"
#include "backend/metal/ops.h"
#include "check.h"

using namespace uocr;

void command_failure_notification() {
  static int notifications = 0;
  const metal::Context ctx(0, 4096, []() noexcept { ++notifications; });
  metal::Array output(ctx, metal::DType::kF32, 1);
  require_throws([&] { metal::Array too_big(ctx, metal::DType::kF32, 4096); }, "cap rejection");
  ctx.impl().test_allocations_before_failure = 0;
  require_throws([&] { metal::Array failed(ctx, metal::DType::kF32, 1); }, "allocation failure");
  bool missing = false;
  try {
    metal::dispatch(ctx, "missing_test_kernel", 1, {output.f32()}, {});
  } catch (const std::runtime_error& e) {
    missing = std::string(e.what()).find("missing_test_kernel") != std::string::npos;
  }
  require(missing && ctx.impl().command == nil, "missing kernel named before opening an encoder");
  require(notifications == 0 && !ctx.impl().failure, "request errors do not trigger shutdown");

  const float value = 0.25f;
  metal::Array source(ctx, metal::DType::kF32, 1);
  source.upload(&value, 1);
  metal::copy(ctx, output.f32(), source.f32(), 1);
  require(output.download()[0] == value, "valid command after rejected requests");
  metal::copy(ctx, output.f32(), source.f32(), 1);
  id<MTLCommandBuffer> pending = ctx.impl().command;
  source = {};
  require(!ctx.impl().retired.empty() && notifications == 0, "pending storage retained before completion");
  ctx.impl().test_fail_next_completion = true;
  require_throws([&] { ctx.synchronize(); }, "command completion failure surfaced");
  require(pending.status == MTLCommandBufferStatusCompleted && ctx.impl().command == nil &&
              ctx.impl().retired.empty() && ctx.allocated_bytes() == sizeof(float),
          "real work drained and retired buffers released despite injected status");
  require(ctx.impl().failure && notifications == 1, "permanent failure notifies the server");
  const auto count = ctx.kernel_dispatches();
  require_throws([&] { metal::quick_gelu(ctx, output.f32(), 1); }, "failed queue refuses further commands");
  require_throws([&] { ctx.synchronize(); }, "failed queue stays poisoned");
  require(ctx.kernel_dispatches() == count && notifications == 1, "no redispatch or duplicate notification");
}

void rejected_binding_recovery() {
  const metal::Context ctx(0, 4096), other(0, 4096);
  const float value = 0.25f;
  metal::Array source(ctx, metal::DType::kF32, 1), output(ctx, metal::DType::kF32, 1);
  metal::Array foreign(other, metal::DType::kF32, 1);
  source.upload(&value, 1);
  require_throws([&] { metal::copy(ctx, output.f32(), foreign.f32(), 1); }, "cross-context pointer rejected");
  require(ctx.impl().command == nil, "rejection did not open a command encoder");
  metal::copy(ctx, output.f32(), source.f32(), 1);
  id<MTLCommandBuffer> pending = ctx.impl().command;
  require_throws([&] { metal::copy(ctx, output.f32(), source.f32() + 1, 1); }, "one-past-end slice rejected");
  require(ctx.impl().command == pending, "rejection preserves earlier pending work");
  metal::copy(ctx, output.f32(), source.f32(), 1);
  require(output.download()[0] == value, "valid dispatch recovers after pointer rejection");
  require(pending.status == MTLCommandBufferStatusCompleted && !ctx.impl().failure,
          "pointer rejection did not poison command execution");
  // Also leave valid work pending after a rejected call: scope destruction
  // must safely complete it without an unfinished encoder.
  metal::copy(ctx, output.f32(), source.f32(), 1);
  require_throws([&] { metal::copy(ctx, output.f32(), foreign.f32(), 1); }, "pending cross-context rejection");
}

int main() {
  if (metal::device_count() == 0) return skip("no Metal device");
  return run_tests([] {
    command_failure_notification();
    rejected_binding_recovery();
    const metal::Context ctx(0, 4096);
    require_throws([&] { metal::Array invalid(ctx, static_cast<metal::DType>(255), 1); },
                   "unknown dtype rejected before allocation");
    require(ctx.allocated_bytes() == 0, "invalid dtype did not allocate");
    metal::Array output(ctx, metal::DType::kF32, 128);
    output.zero();
    id<MTLCommandBuffer> pending;
    {
      metal::Array temporary(ctx, metal::DType::kF32, 128);
      const std::vector<float> values(128, 0.25f);
      temporary.upload(values.data(), 128);
      metal::copy(ctx, output.f32(), temporary.f32(), 128);
      pending = ctx.impl().command;
      // Inject a sticky error while encoded work still references temporary.
      ctx.impl().failure = std::make_exception_ptr(std::runtime_error("injected failure"));
    }
    require(ctx.allocated_bytes() == 1024, "pending storage retained despite failure");
    require_throws([&] { ctx.synchronize(); }, "sticky failure reported after draining");
    require(pending.status == MTLCommandBufferStatusCompleted, "pending work completed before retirement");
    require(ctx.impl().command == nil && ctx.impl().retired.empty(), "pending storage drained");
    require(ctx.allocated_bytes() == 512, "retired allocation released after completion");
    for (int i = 0; i < 128; ++i) require(output.f32()[i] == 0.25f, "retired buffer remained valid");
    require_throws([&] { ctx.synchronize(); }, "failure remains sticky");
  });
}
