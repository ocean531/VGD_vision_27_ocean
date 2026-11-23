#include "aimer.hpp"

#include <yaml-cpp/yaml.h>

#include "tools/trajectory.hpp"

namespace buff_aimer{


aimer::aimer(const std::string & config_path){
  auto yaml = YAML::LoadFile(config_path);

  //手眼标定参数
  auto R_gimbal2imubody_data = yaml["R_gimbal2imubody"].as<std::vector<double>>();
  auto R_camera2gimbal_data = yaml["R_camera2gimbal"].as<std::vector<double>>();
  auto t_camera2gimbal_data = yaml["t_camera2gimbal"].as<std::vector<double>>();
  R_gimbal2imubody_ = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(R_gimbal2imubody_data.data());
  R_camera2gimbal_ = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(R_camera2gimbal_data.data());
  t_camera2gimbal_ = Eigen::Matrix<double, 3, 1>(t_camera2gimbal_data.data());
  
  auto camera_matrix_data = yaml["camera_matrix"].as<std::vector<double>>();
  auto distort_coeffs_data = yaml["distort_coeffs"].as<std::vector<double>>();
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> camera_matrix(camera_matrix_data.data());
  Eigen::Matrix<double, 1, 5> distort_coeffs(distort_coeffs_data.data());
  cv::eigen2cv(camera_matrix, camera_matrix_);
  cv::eigen2cv(distort_coeffs, distort_coeffs_);

  delaytime = yaml["low_speed_delay_time"].as<double>();

};


void aimer::set_R_gimbal2world(const Eigen::Quaterniond & q){
    Eigen::Matrix3d R_rotation = q.toRotationMatrix(); //四元数代表的旋转
    R_gimbal2world_ = R_gimbal2imubody_.transpose() * R_rotation * R_gimbal2imubody_;
}


Eigen::Vector3d aimer::cam2gimbal(const Eigen::Vector3d & buff_in_cam ){
    buff_xyz_in_gimabal = R_camera2gimbal_ * buff_in_cam + t_camera2gimbal_;
    buff_xyz_in_world   = R_gimbal2world_  * buff_xyz_in_gimabal;

    return buff_xyz_in_world ;//世界坐标系下的目标xyz
};

double aimer::pre_fly_time(Eigen::Vector3d xyz_in_world , std::chrono::steady_clock::time_point timestamp ,
                           double bullet_speed){

    //计算目标距离                        
    double d0 = std::sqrt(xyz_in_world[0] * xyz_in_world[0] ,
                          xyz_in_world[1] * xyz_in_world[1]);

    //计算轨迹
    tools::Trajectory traj0(bullet_speed , d0 , xyz_in_world[2]);
    
    if (traj0.unsolvable) {
        tools::logger()->debug("traj0 is false");
        return {false, false, 0, 0};
    };

    return traj0.fly_time;

}














}