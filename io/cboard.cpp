#include "cboard.hpp"

#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace io
{
CBoard::CBoard(const std::string & config_path)
: mode(Mode::idle),
  shoot_mode(ShootMode::left_shoot),
  bullet_speed(0),
  queue_(5000),
  queue_2(5000),
  can_(read_yaml(config_path), std::bind(&CBoard::callback, this, std::placeholders::_1))
// 注意: callback的运行会早于Cboard构造函数的完成
{
  tools::logger()->info("[Cboard] Waiting for q...");
  queue_.pop(data_ahead_);
  queue_.pop(data_behind_);
  queue_2.pop(data_ahead_);
  queue_2.pop(data_behind_);
  tools::logger()->info("[Cboard] Opened.");
}

Eigen::Quaterniond CBoard::imu_at(std::chrono::steady_clock::time_point timestamp , bool is_another)
{
  while(true){

  if(is_another){
    data_ahead_  = queue_2.pop();
    data_behind_ = queue_2.front(); //多个调用就用这个
  }
  else{
  data_ahead_  = queue_.pop();
  data_behind_ = queue_.front(); //修改为和gimbal一样的形式 
  }

  Eigen::Quaterniond q_a = data_ahead_.q.normalized();
  Eigen::Quaterniond q_b = data_behind_.q.normalized();
  auto t_a = data_ahead_.timestamp;
  auto t_b = data_behind_.timestamp;
  auto t_c = timestamp;
  std::chrono::duration<double> t_ab = t_b - t_a;
  std::chrono::duration<double> t_ac = t_c - t_a;

  // 四元数插值
  auto k = t_ac / t_ab;
  Eigen::Quaterniond q_c = q_a.slerp(k, q_b).normalized();

  if (timestamp < t_a) return q_c;
  if (!(t_a < timestamp && timestamp <= t_b)) continue;
  return q_c;
}
}

void CBoard::send(Command command) const
{
  can_frame frame;
  frame.can_id = send_canid_;
  frame.can_dlc = 8;
  frame.data[0] = (command.control) ? 1 : 0;
  frame.data[1] = (command.shoot) ? 1 : 0;
  frame.data[2] = (int16_t)(command.yaw * 1e4) >> 8;
  frame.data[3] = (int16_t)(command.yaw * 1e4);
  frame.data[4] = (int16_t)(command.pitch * 1e4) >> 8;
  frame.data[5] = (int16_t)(command.pitch * 1e4);
  frame.data[6] = (int16_t)(command.horizon_distance * 1e4) >> 8;
  frame.data[7] = (int16_t)(command.horizon_distance * 1e4);

  try {
    can_.write(&frame);
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }
}

void CBoard::send(auto_aim::Plan plan) const { //发送plan
  can_frame frame;
  frame.can_id = send_canid_;
  frame.can_dlc = 8;
  frame.data[0] = (plan.control) ? 1 : 0;
  frame.data[1] = (plan.fire) ? 1 : 0;
  frame.data[2] = (int16_t)(plan.yaw * 1e4) >> 8;
  frame.data[3] = (int16_t)(plan.yaw * 1e4);
  frame.data[4] = (int16_t)(plan.pitch * 1e4) >> 8;
  frame.data[5] = (int16_t)(plan.pitch * 1e4);
  // frame.data[6] = (int16_t)(command.horizon_distance * 1e4) >> 8;
  // frame.data[7] = (int16_t)(command.horizon_distance * 1e4);
  try {
    can_.write(&frame);
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }

  can_frame frame2;
  frame2.can_id = send_canid_2;
  frame2.can_dlc = 8;
  frame2.data[0] = (int16_t)(plan.yaw_vel * 1e4) >> 8;
  frame2.data[1] = (int16_t)(plan.yaw_vel * 1e4);
  frame2.data[2] = (int16_t)(plan.yaw_acc * 1e4) >> 8;
  frame2.data[3] = (int16_t)(plan.yaw_acc * 1e4);
  frame2.data[4] = (int16_t)(plan.pitch_vel * 1e4) >> 8;
  frame2.data[5] = (int16_t)(plan.pitch_vel * 1e4);
  frame2.data[6] = (int16_t)(plan.pitch_acc * 1e4) >> 8;
  frame2.data[7] = (int16_t)(plan.pitch_acc * 1e4);
  try {
    can_.write(&frame2);
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }
}

void CBoard::send(bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
  float pitch_acc){
  can_frame frame;
  frame.can_id = send_canid_;
  frame.can_dlc = 8;
  frame.data[0] = (control) ? 1 : 0;
  frame.data[1] = (fire) ? 1 : 0;
  frame.data[2] = (int16_t)(yaw * 1e4) >> 8;
  frame.data[3] = (int16_t)(yaw * 1e4);
  frame.data[4] = (int16_t)(pitch * 1e4) >> 8;
  frame.data[5] = (int16_t)(pitch * 1e4);
  // frame.data[6] = (int16_t)(command.horizon_distance * 1e4) >> 8;
  // frame.data[7] = (int16_t)(command.horizon_distance * 1e4);
  try {
    can_.write(&frame);
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }

  can_frame frame2;
  frame2.can_id = send_canid_2;
  frame2.can_dlc = 8;
  frame2.data[0] = (int16_t)(yaw_vel * 1e4) >> 8;
  frame2.data[1] = (int16_t)(yaw_vel * 1e4);
  frame2.data[2] = (int16_t)(yaw_acc * 1e4) >> 8;
  frame2.data[3] = (int16_t)(yaw_acc * 1e4);
  frame2.data[4] = (int16_t)(pitch_vel * 1e4) >> 8;
  frame2.data[5] = (int16_t)(pitch_vel * 1e4);
  frame2.data[6] = (int16_t)(pitch_acc * 1e4) >> 8;
  frame2.data[7] = (int16_t)(pitch_acc * 1e4);
  try {
    can_.write(&frame2);
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }
  };
void CBoard::callback(const can_frame & frame)
{
  auto timestamp = std::chrono::steady_clock::now();

  if (frame.can_id == quaternion_canid_) {
    auto x = (int16_t)(frame.data[0] << 8 | frame.data[1]) / 1e4;
    auto y = (int16_t)(frame.data[2] << 8 | frame.data[3]) / 1e4;
    auto z = (int16_t)(frame.data[4] << 8 | frame.data[5]) / 1e4;
    auto w = (int16_t)(frame.data[6] << 8 | frame.data[7]) / 1e4;

    if (std::abs(x * x + y * y + z * z + w * w - 1) > 1e-2) {
      tools::logger()->warn("Invalid q: {} {} {} {}", w, x, y, z);
      return;
    }

    queue_.push({{w, x, y, z},  timestamp});
    queue_2.push({{w, x ,y ,z}, timestamp});//这里多传入一个队列，防止只有一个会冲突（天才）
                                            //其实有点丑陋的
  }

  else if (frame.can_id == bullet_speed_canid_) {
    bullet_speed = (int16_t)(frame.data[0] << 8 | frame.data[1]) / 1e2;
    mode = Mode(frame.data[2]);
    shoot_mode = ShootMode(frame.data[3]);
    ft_angle = (int16_t)(frame.data[4] << 8 | frame.data[5]) / 1e4;

    // 限制日志输出频率为1Hz
    static auto last_log_time = std::chrono::steady_clock::time_point::min();
    auto now = std::chrono::steady_clock::now();

    if (bullet_speed > 0 && tools::delta_time(now, last_log_time) >= 1.0) {
      tools::logger()->info(
        "[CBoard] Bullet speed: {:.2f} m/s, Mode: {}, Shoot mode: {}, FT angle: {:.2f} rad",
        bullet_speed, MODES[mode], SHOOT_MODES[shoot_mode], ft_angle);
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
  send_canid_2 = tools::read<int>(yaml,"send_can_id2");
  if (!yaml["can_interface"]) {
    throw std::runtime_error("Missing 'can_interface' in YAML configuration.");
  }

  return yaml["can_interface"].as<std::string>();
}

}  // namespace io