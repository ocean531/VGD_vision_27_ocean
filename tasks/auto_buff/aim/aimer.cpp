#include "aimer.hpp"

#include <yaml-cpp/yaml.h>


namespace buff_aimer{


aimer::aimer(const std::string & config_path){};



void aimer::set_R_gimbal2world(const Eigen::Quaterniond & q){
    Eigen::Matrix3d R_rotation = q.toRotationMatrix(); //四元数代表的旋转
    R_gimbal2world_ = R_gimbal2imubody_.transpose() * R_rotation * R_gimbal2imubody_;
}


Eigen::Vector3d aimer::cam2gimbal(const Eigen::Vector3d & buff_in_cam ){
    buff_xyz_in_gimabal = R_camera2gimbal_ * buff_in_cam + t_camera2gimbal_;
    buff_xyz_in_world   = R_gimbal2world_  * buff_xyz_in_gimabal;

    return buff_xyz_in_world ;//世界坐标系下的目标xyz
};
















}