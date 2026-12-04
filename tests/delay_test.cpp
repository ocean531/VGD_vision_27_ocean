#include <atomic>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <thread>

#include "io/gimbal/gimbal.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"

const std::string keys =
  "{help h usage ? | | 输出命令行参数说明}"
  "{@config-path   | | yaml配置文件路径 }";

using namespace std::chrono_literals;

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>("@config-path");
  if (cli.has("help") || !cli.has("@config-path")) {
    cli.printMessage();
    return 0;
  }

  tools::Exiter exiter;
  io::Cboard cboard(config_path);

  std::atomic<bool> s_pressed{false};

  std::thread keyboard_thread([&] {
    char c;
    while (!exiter.exit()) {
      c = static_cast<char>(std::getchar());
      if (c == 's' || c == 'S') s_pressed = true;
    }
  });

  while (!exiter.exit()) {
    if (s_pressed.exchange(false)) {
      tools::logger()->info("Pressed s, sending special command");
      cboard.send(true, true, 0, 0, 0, 0, 0, 0);
    } else {
      cboard.send(true, false, 0, 0, 0, 0, 0, 0);
    }

    std::this_thread::sleep_for(9ms);
  }

  cboard.send(false, false, 0, 0, 0, 0, 0, 0);

  keyboard_thread.join();
  return 0;
}