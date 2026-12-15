#pragma once

#include <atomic>
#include <stdexcept>

#include "backend/intel/native/context.h"

namespace uocr::intel_native {

// Keep the destructor failure policy testable without a SYCL device.
class ContextCleanup {
 public:
  explicit ContextCleanup(Context::FailureHandler on_failure) : on_failure_(on_failure) {}

  void require_healthy() const {
    if (failed_.load()) throw std::runtime_error("Intel device cleanup failed; context cannot be reused");
  }

  // Even after a failure, other arrays still need their own cleanup attempt.
  // Never free potentially busy memory or refund a failed release.
  template <class Wait, class Free>
  void release(Wait wait, Free free_memory, std::atomic<std::uint64_t>& allocated, std::uint64_t bytes) noexcept {
    try {
      wait();
      free_memory();
      allocated.fetch_sub(bytes);
    } catch (...) {
      if (!failed_.exchange(true) && on_failure_) on_failure_();
    }
  }

 private:
  std::atomic<bool> failed_{false};
  const Context::FailureHandler on_failure_;
};

}  // namespace uocr::intel_native
