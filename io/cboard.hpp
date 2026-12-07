#ifndef IO__CBOARD_HPP
#define IO__CBOARD_HPP

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "io/command.hpp"
#include "io/socketcan.hpp"
#include "tools/logger.hpp"

#include "tasks/auto_aim/planner/planner.hpp"

namespace io
{
enum Mode
{
  idle,
  auto_aim,
  small_buff,
  big_buff,
  outpost
};
const std::vector<std::string> MODES = {"idle", "auto_aim", "small_buff", "big_buff", "outpost"};

// 哨兵专有
enum ShootMode
{
  left_shoot,
  right_shoot,
  both_shoot
};
const std::vector<std::string> SHOOT_MODES = {"left_shoot", "right_shoot", "both_shoot"};

class CBoard
{
public:
  std::atomic<double> bullet_speed;
  std::atomic<Mode> mode;
  std::atomic<ShootMode> shoot_mode;
  std::atomic<double> ft_angle;  //无人机专有

  CBoard(const std::string & config_path);
  ~CBoard();

  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp);
  Eigen::Quaterniond latest_q() const;

  void send(Command command) const;
  void send(auto_aim::Plan plan) const;
  void send(
    bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
    float pitch_acc) const;
private:
  struct IMUData
  {
    Eigen::Quaterniond q;
    std::chrono::steady_clock::time_point timestamp;
  };

  static constexpr std::size_t MAX_IMU_BUFFER_SIZE = 5000;

  // 必须在SocketCAN之前初始化，否则callback先运行可能导致未定义行为或死锁
  std::atomic<bool> quit_{false};
  mutable std::mutex imu_mutex_;
  std::condition_variable imu_cv_;
  std::deque<IMUData> imu_buffer_;
  std::string rx_interface_, tx_interface_, tx_interface_2_, rx_interface_2_;
  int quaternion_canid_, bullet_speed_canid_, send_canid_, send_canid_2_;
  SocketCAN can_;
  std::unique_ptr<SocketCAN> tx_can_;
  std::unique_ptr<SocketCAN> tx_can_2_;
  std::unique_ptr<SocketCAN> rx_can_2_;
  SocketCAN * tx_1_ = &can_;
  SocketCAN * tx_2_ = &can_;

  void callback(const can_frame & frame);

  std::string read_yaml(const std::string & config_path);
};

}  // namespace io

#endif  // IO__CBOARD_HPP