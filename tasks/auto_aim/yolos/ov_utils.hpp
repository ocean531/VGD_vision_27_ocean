#ifndef AUTO_AIM__YOLOS__OV_UTILS_HPP
#define AUTO_AIM__YOLOS__OV_UTILS_HPP

#include <algorithm>
#include <openvino/openvino.hpp>
#include <string>
#include <thread>

#include "tools/logger.hpp"

namespace auto_aim
{
inline ov::CompiledModel compile_model_optimized(
  ov::Core & core, const std::shared_ptr<ov::Model> & model, const std::string & device,
  ov::hint::PerformanceMode perf_mode)
{
  try {
    core.set_property(ov::cache_dir("ov_cache"));
  } catch (const std::exception &) {
  }

  ov::AnyMap config;
  config.emplace(ov::hint::performance_mode(perf_mode));

  if (device == "CPU") {
    try {
      auto cpu_config = config;
      cpu_config.emplace(ov::hint::scheduling_core_type(ov::hint::SchedulingCoreType::PCORE_ONLY));
      cpu_config.emplace(ov::hint::enable_cpu_pinning(true));
      if (perf_mode == ov::hint::PerformanceMode::THROUGHPUT) {
        // 2 streams with bounded threads balances cache locality and power on hybrid CPUs
        const auto hw = static_cast<int32_t>(std::thread::hardware_concurrency());
        const auto threads = std::clamp<int32_t>(hw > 0 ? hw / 2 : 8, 4, 8);
        cpu_config.emplace(ov::num_streams(2));
        cpu_config.emplace(ov::inference_num_threads(threads));
      }
      return core.compile_model(model, device, cpu_config);
    } catch (const std::exception & e) {
      tools::logger()->debug("[OpenVINO] CPU P-core hint fallback: {}", e.what());
    }
  } else if (device.rfind("GPU", 0) == 0) {
    try {
      auto gpu_config = config;
      gpu_config.emplace(ov::hint::inference_precision(ov::element::f16));
      return core.compile_model(model, device, gpu_config);
    } catch (const std::exception & e) {
      tools::logger()->warn(
        "[OpenVINO] GPU compile failed ({}), falling back to CPU P-cores!", e.what());
      return compile_model_optimized(core, model, "CPU", perf_mode);
    }
  }

  return core.compile_model(model, device, config);
}
}  // namespace auto_aim

#endif  // AUTO_AIM__YOLOS__OV_UTILS_HPP
