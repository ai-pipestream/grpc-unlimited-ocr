// grpc-unlimited-ocr: the gRPC collector. Loads the model once, then
// serves ParseDocument and GetServiceInfo on GRPC_UOCR_LISTEN_ADDRESS
// (default 0.0.0.0:50073). Diskless while parsing: pages, tensors and
// output stay in memory; only the read-only models directory is read.

#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <memory>
#include <print>
#include <stdexcept>
#include <thread>

#include <grpcpp/ext/proto_server_reflection_plugin.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/health_check_service_interface.h>

#include "service/config.h"
#include "service/model_engine.h"
#include "service/unlimited_ocr_service.h"

namespace {

// The handler only writes a byte to a pipe: grpc::Server::Shutdown is not
// async-signal-safe, so a thread does the real shutdown.
int g_shutdown_pipe[2] = {-1, -1};
std::atomic<bool> g_engine_failed{false};

void handle_shutdown(int /*signum*/) {
  const int saved_errno = errno;
  const char one = 1;
  while (::write(g_shutdown_pipe[1], &one, 1) < 0 && errno == EINTR) {}
  errno = saved_errno;
}

void engine_failed() noexcept {
  // Never block the decoding thread on its own RPC completing.
  g_engine_failed = true;
  handle_shutdown(0);
}

void install_shutdown_pipe() {
  // Install before starting any threads. A full pipe already contains a
  // shutdown request, so neither the signal nor the engine needs to wait.
  if (::pipe(g_shutdown_pipe) != 0 || ::fcntl(g_shutdown_pipe[0], F_SETFD, FD_CLOEXEC) < 0 ||
      ::fcntl(g_shutdown_pipe[1], F_SETFD, FD_CLOEXEC) < 0 || ::fcntl(g_shutdown_pipe[1], F_SETFL, O_NONBLOCK) < 0)
    throw std::runtime_error("cannot create the shutdown pipe");
  struct sigaction action = {};
  action.sa_handler = handle_shutdown;
  ::sigaction(SIGINT, &action, nullptr);
  ::sigaction(SIGTERM, &action, nullptr);
  ::signal(SIGPIPE, SIG_IGN);
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  try {
    install_shutdown_pipe();
    const uocr::service::Config config = uocr::service::load_config_from_env();
    const auto t0 = std::chrono::steady_clock::now();
    const auto engine = uocr::service::load_model_engine(config, engine_failed);
    std::println("model loaded from {} on {} ({}) in {:.1f} s", config.models_dir, engine->info().device,
                 config.weight_format, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    uocr::service::UnlimitedOcrServiceImpl service(config, *engine);
    grpc::EnableDefaultHealthCheckService(true);
    grpc::reflection::InitProtoReflectionServerBuilderPlugin();
    grpc::ServerBuilder builder;
    builder.AddListeningPort(config.listen_address, grpc::InsecureServerCredentials());
    builder.SetMaxReceiveMessageSize(static_cast<int>(config.max_page_bytes + 1024 * 1024));
    builder.RegisterService(&service);
    const std::unique_ptr<grpc::Server> server = builder.BuildAndStart();
    if (server == nullptr) {
      std::println(stderr, "cannot listen on {}", config.listen_address);
      return 1;
    }
    std::thread shutdown_thread([&server] {
      char byte = 0;
      while (::read(g_shutdown_pipe[0], &byte, 1) < 0 && errno == EINTR) {}
      if (auto* health = server->GetHealthCheckService()) health->SetServingStatus(false);
      if (g_engine_failed) std::fputs("Permanent engine failure, shutting down for restart\n", stderr);
      server->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(10));
    });
    std::println("grpc-unlimited-ocr listening on {} (backend {}, window {} pages, {} document(s) in flight)",
                 config.listen_address, config.backend, config.page_window, config.documents_in_flight);
    server->Wait();
    handle_shutdown(0);
    shutdown_thread.join();
    std::println("documents ok {}, failed {}", service.documents_ok.load(), service.documents_failed.load());
    return g_engine_failed ? 1 : 0;
  } catch (const std::exception& error) {
    std::println(stderr, "startup failed: {}", error.what());
    return 1;
  }
}
