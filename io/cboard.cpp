#include "cboard.hpp"

#include <algorithm>

#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace io
{
CBoard::CBoard(const std::string & config_path)
: bullet_speed(0),
  mode(Mode::idle),
  shoot_mode(ShootMode::left_shoot),
  ft_angle(0),
  can_(read_yaml(config_path), std::bind(&CBoard::callback, this, std::placeholders::_1))
// 注意: callback的运行会早于Cboard构造函数的完成
{
  auto noop_rx = [](const can_frame &) {};
  auto bind_rx = std::bind(&CBoard::callback, this, std::placeholders::_1);

  if (!tx_interface_.empty() && tx_interface_ != rx_interface_) {
    const bool also_rx = (rx_interface_2_ == tx_interface_);
    tx_can_ = std::make_unique<SocketCAN>(
      tx_interface_, also_rx ? std::function<void(const can_frame &)>(bind_rx) : noop_rx);
    tx_1_ = tx_can_.get();
    tx_2_ = tx_can_.get();
  }

  if (!tx_interface_2_.empty()) {
    if (tx_interface_2_ == rx_interface_) {
      tx_2_ = &can_;
    } else if (tx_interface_2_ == tx_interface_ && tx_can_) {
      tx_2_ = tx_can_.get();
    } else {
      const bool also_rx = (rx_interface_2_ == tx_interface_2_);
      tx_can_2_ = std::make_unique<SocketCAN>(
        tx_interface_2_, also_rx ? std::function<void(const can_frame &)>(bind_rx) : noop_rx);
      tx_2_ = tx_can_2_.get();
    }
  }

  if (
    !rx_interface_2_.empty() && rx_interface_2_ != rx_interface_ &&
    rx_interface_2_ != tx_interface_ && rx_interface_2_ != tx_interface_2_) {
    rx_can_2_ = std::make_unique<SocketCAN>(rx_interface_2_, bind_rx);
  }

  tools::logger()->info(
    "[CBoard] rx={}, rx2={}, tx1={}, tx2={}, waiting for q...", rx_interface_,
    rx_interface_2_.empty() ? "none" : rx_interface_2_,
    tx_interface_.empty() ? rx_interface_ : tx_interface_,
    tx_interface_2_.empty() ? (tx_interface_.empty() ? rx_interface_ : tx_interface_)
                            : tx_interface_2_);
  std::unique_lock<std::mutex> lock(imu_mutex_);
  imu_cv_.wait(lock, [this] { return quit_.load() || imu_buffer_.size() >= 2; });
  tools::logger()->info("[CBoard] Opened.");
}

CBoard::~CBoard()
{
  quit_ = true;
  imu_cv_.notify_all();
}

Eigen::Quaterniond CBoard::imu_at(std::chrono::steady_clock::time_point timestamp)
{
  IMUData data_ahead;
  IMUData data_behind;
  {
    std::unique_lock<std::mutex> lock(imu_mutex_);
    imu_cv_.wait(lock, [this, timestamp] {
      return quit_.load() || (imu_buffer_.size() >= 2 && imu_buffer_.back().timestamp >= timestamp);
    });

    if (imu_buffer_.empty()) {
      return Eigen::Quaterniond::Identity();
    }
    if (quit_.load() && imu_buffer_.back().timestamp < timestamp) {
      return imu_buffer_.back().q.normalized();
    }

    if (timestamp <= imu_buffer_.front().timestamp) {
      return imu_buffer_.front().q.normalized();
    }

    auto it = std::lower_bound(
      imu_buffer_.begin(), imu_buffer_.end(), timestamp,
      [](const IMUData & data, const std::chrono::steady_clock::time_point & ts) {
        return data.timestamp < ts;
      });

    if (it == imu_buffer_.begin()) {
      return it->q.normalized();
    }

    data_ahead = *(it - 1);
    data_behind = *it;
  }

  Eigen::Quaterniond q_a = data_ahead.q.normalized();
  Eigen::Quaterniond q_b = data_behind.q.normalized();
  auto t_a = data_ahead.timestamp;
  auto t_b = data_behind.timestamp;
  auto t_c = timestamp;
  std::chrono::duration<double> t_ab = t_b - t_a;
  std::chrono::duration<double> t_ac = t_c - t_a;

  if (t_ab.count() <= 0.0) {
    return q_b;
  }

  // 四元数插值
  auto k = std::clamp(t_ac / t_ab, 0.0, 1.0);
  Eigen::Quaterniond q_c = q_a.slerp(k, q_b).normalized();

  return q_c;
}

Eigen::Quaterniond CBoard::latest_q() const
{
  std::lock_guard<std::mutex> lock(imu_mutex_);
  if (imu_buffer_.empty()) {
    return Eigen::Quaterniond::Identity();
  }
  return imu_buffer_.back().q.normalized();
}

namespace
{
int16_t pack_scaled_int16(double value)
{
  if (!std::isfinite(value)) return 0;
  double scaled = std::clamp(value * 1e4, -32768.0, 32767.0);
  return static_cast<int16_t>(std::llround(scaled));
}
}  // namespace

void CBoard::send(Command command) const
{
  can_frame frame{};
  frame.can_id = send_canid_;
  frame.can_dlc = 8;
  frame.data[0] = (command.control) ? 1 : 0;
  frame.data[1] = (command.shoot) ? 1 : 0;
  int16_t yaw_i16 = pack_scaled_int16(command.yaw);
  int16_t pitch_i16 = pack_scaled_int16(command.pitch);
  int16_t dist_i16 = pack_scaled_int16(command.horizon_distance);
  frame.data[2] = yaw_i16 >> 8;
  frame.data[3] = yaw_i16;
  frame.data[4] = pitch_i16 >> 8;
  frame.data[5] = pitch_i16;
  frame.data[6] = dist_i16 >> 8;
  frame.data[7] = dist_i16;

  try {
    tx_1_->write(&frame);
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }
}

void CBoard::send(auto_aim::Plan plan) const
{
  send(
    plan.control, plan.fire, plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel,
    plan.pitch_acc);
}

void CBoard::send(
  bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
  float pitch_acc) const
{
  can_frame frame{};
  frame.can_id = send_canid_;
  frame.can_dlc = 8;
  frame.data[0] = (control) ? 1 : 0;
  frame.data[1] = (fire) ? 1 : 0;
  int16_t yaw_i16 = pack_scaled_int16(yaw);
  int16_t pitch_i16 = pack_scaled_int16(pitch);
  frame.data[2] = yaw_i16 >> 8;
  frame.data[3] = yaw_i16;
  frame.data[4] = pitch_i16 >> 8;
  frame.data[5] = pitch_i16;
  frame.data[6] = 0;
  frame.data[7] = 0;
  try {
    tx_1_->write(&frame);
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }

  if (send_canid_2_ < 0) return;

  can_frame frame2{};
  frame2.can_id = send_canid_2_;
  frame2.can_dlc = 8;
  int16_t yv_i16 = pack_scaled_int16(yaw_vel);
  int16_t ya_i16 = pack_scaled_int16(yaw_acc);
  int16_t pv_i16 = pack_scaled_int16(pitch_vel);
  int16_t pa_i16 = pack_scaled_int16(pitch_acc);
  frame2.data[0] = yv_i16 >> 8;
  frame2.data[1] = yv_i16;
  frame2.data[2] = ya_i16 >> 8;
  frame2.data[3] = ya_i16;
  frame2.data[4] = pv_i16 >> 8;
  frame2.data[5] = pv_i16;
  frame2.data[6] = pa_i16 >> 8;
  frame2.data[7] = pa_i16;
  try {
    tx_2_->write(&frame2);
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }
}
void CBoard::callback(const can_frame & frame)
{
  if (frame.can_id & (CAN_RTR_FLAG | CAN_ERR_FLAG)) return;

  auto timestamp = std::chrono::steady_clock::now();

  if (frame.can_id == static_cast<canid_t>(quaternion_canid_)) {
    if (frame.can_dlc < 8) return;
    auto x = (int16_t)(frame.data[0] << 8 | frame.data[1]) / 1e4;
    auto y = (int16_t)(frame.data[2] << 8 | frame.data[3]) / 1e4;
    auto z = (int16_t)(frame.data[4] << 8 | frame.data[5]) / 1e4;
    auto w = (int16_t)(frame.data[6] << 8 | frame.data[7]) / 1e4;

    if (std::abs(x * x + y * y + z * z + w * w - 1) > 1e-2) {
      tools::logger()->warn("Invalid q: {} {} {} {}", w, x, y, z);
      return;
    }

    {
      std::lock_guard<std::mutex> lock(imu_mutex_);
      if (imu_buffer_.size() >= MAX_IMU_BUFFER_SIZE) {
        imu_buffer_.pop_front();
      }
      imu_buffer_.push_back({{w, x, y, z}, timestamp});
    }
    imu_cv_.notify_all();
  }

  else if (frame.can_id == static_cast<canid_t>(bullet_speed_canid_)) {
    if (frame.can_dlc < 6) return;
    double speed = (int16_t)(frame.data[0] << 8 | frame.data[1]) / 1e2;
    uint8_t raw_mode = frame.data[2];
    uint8_t raw_shoot_mode = frame.data[3];
    if (raw_mode >= MODES.size() || raw_shoot_mode >= SHOOT_MODES.size()) {
      tools::logger()->warn(
        "[CBoard] Invalid mode={} or shoot_mode={}", raw_mode, raw_shoot_mode);
      return;
    }
    bullet_speed = speed;
    mode = Mode(raw_mode);
    shoot_mode = ShootMode(raw_shoot_mode);
    ft_angle = (int16_t)(frame.data[4] << 8 | frame.data[5]) / 1e4;

    // 限制日志输出频率为1Hz
    static auto last_log_time = std::chrono::steady_clock::time_point::min();
    auto now = std::chrono::steady_clock::now();

    if (speed > 0 && tools::delta_time(now, last_log_time) >= 1.0) {
      tools::logger()->info(
        "[CBoard] Bullet speed: {:.2f} m/s, Mode: {}, Shoot mode: {}, FT angle: {:.2f} rad",
        speed, MODES[raw_mode], SHOOT_MODES[raw_shoot_mode], ft_angle.load());
      last_log_time = now;
    }
  }
}

// 实现方式有待改进
std::string CBoard::read_yaml(const std::string & config_path)
{
  auto yaml = tools::load(config_path);

  quaternion_canid_ = tools::read<int>(yaml, "quaternion_canid");
  bullet_speed_canid_ = tools::read<int>(yaml, "bullet_speed_canid");
  send_canid_ = tools::read<int>(yaml, "send_canid");
  if (yaml["send_can_id_2"]) {
    send_canid_2_ = yaml["send_can_id_2"].as<int>();
  } else if (yaml["send_canid_2"]) {
    send_canid_2_ = yaml["send_canid_2"].as<int>();
  } else {
    send_canid_2_ = -1;
    tools::logger()->warn("[CBoard] 'send_can_id_2' not found in YAML, second CAN frame disabled.");
  }
  if (!yaml["can_interface"]) {
    throw std::runtime_error("Missing 'can_interface' in YAML configuration.");
  }

  rx_interface_ = yaml["can_interface"].as<std::string>();
  if (yaml["tx_can_interface"]) tx_interface_ = yaml["tx_can_interface"].as<std::string>();
  if (yaml["tx_can_interface_2"]) tx_interface_2_ = yaml["tx_can_interface_2"].as<std::string>();
  if (yaml["rx_can_interface_2"]) rx_interface_2_ = yaml["rx_can_interface_2"].as<std::string>();

  return rx_interface_;
}

}  // namespace io