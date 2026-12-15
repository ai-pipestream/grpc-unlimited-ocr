#include <array>
#include <atomic>

#include "backend/intel/native/context_cleanup.h"
#include "intel_numeric_checks.h"
using namespace uocr::intel_testing;

namespace {
void cleanup_failures() {
  using uocr::intel_native::ContextCleanup;
  static int notifications = 0;
  const auto notify = []() noexcept { ++notifications; };
  const auto ok = [] {};
  const auto fail = [] { throw std::runtime_error("injected cleanup failure"); };
  std::atomic<std::uint64_t> allocated{512};
  ContextCleanup first(notify);
  first.release(ok, ok, allocated, 64);
  first.require_healthy();
  require(allocated == 448 && notifications == 0, "successful release refunds its charge without shutdown");

  bool freed = false;
  first.release(fail, [&] { freed = true; }, allocated, 64);
  require(!freed && allocated == 448 && notifications == 1, "failed wait retains busy storage and notifies");
  require_throws([&] { first.require_healthy(); }, "failed wait permanently disables context");
  first.release(ok, fail, allocated, 64);
  first.release(ok, ok, allocated, 64);
  require(allocated == 384 && notifications == 1, "later cleanup continues without repeated notification");
  require_throws([&] { first.require_healthy(); }, "later successful cleanup does not restore readiness");

  ContextCleanup second(notify);
  second.release(ok, fail, allocated, 64);
  require(allocated == 384 && notifications == 2, "failed free retains charge and notifies once per context");
  require_throws([&] { second.require_healthy(); }, "failed free permanently disables context");
  ContextCleanup standalone(nullptr);
  standalone.release(ok, fail, allocated, 64);
  require_throws([&] { standalone.require_healthy(); }, "cleanup fails closed without a server callback");
}
}  // namespace

int main() {
  return run_tests([] {
    cleanup_failures();
    const std::array<float, 2> finite{1, 2};
    require(finite_relative_error(finite, finite) == 0, "finite equality");
    for (float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
      const std::array<float, 2> corrupt{1, value};
      require_throws([&] { finite_relative_error(corrupt, finite); }, "nonfinite candidate mutation rejected");
      require_throws([&] { finite_relative_error(finite, corrupt); }, "nonfinite reference mutation rejected");
      require_throws([&] { mask_absolute_error(corrupt, finite); }, "nonfinite unmasked mutation rejected");
    }
    const std::array<float, 1> short_input{1};
    require_throws([&] { finite_relative_error(short_input, finite); }, "short candidate rejected");
    require_throws([&] { finite_relative_error(finite, short_input); }, "short reference rejected");
    require_throws([&] { mask_absolute_error(short_input, finite); }, "short mask rejected");
    const std::array<float, 2> mask{1, -std::numeric_limits<float>::infinity()};
    require(mask_absolute_error(mask, mask) == 0, "negative infinity mask sentinel accepted");
    const std::array<float, 2> positive{1, std::numeric_limits<float>::infinity()},
        nan{1, std::numeric_limits<float>::quiet_NaN()};
    require_throws([&] { mask_absolute_error(positive, mask); }, "wrong infinity sign rejected");
    require_throws([&] { mask_absolute_error(nan, mask); }, "NaN masked mutation rejected");
    require_throws([&] { mask_absolute_error(positive, positive); }, "infinite reference is not finite score");
  });
}
