#include "io/command.hpp"

#include <Eigen/Dense>  // 必须在opencv2/core/eigen.hpp上面
#include <Eigen/Geometry>
#include <opencv2/core/eigen.hpp>



namespace buff_aimer{

class aimer{

public:
    aimer(const std::string & config_path);//构造函数 , 读取一些参数

    Eigen::Vector3d cam2gimbal(const Eigen::Vector3d & buff_in_cam); // 相机坐标系到云台坐标系的解算

    io::Command buff_aim(); //瞄准主函数

    void set_R_gimbal2world(const Eigen::Quaterniond & q);
    

private:
    cv::Mat camera_matrix_;
    cv::Mat distort_coeffs_;
    Eigen::Matrix3d R_gimbal2imubody_;
    Eigen::Matrix3d R_camera2gimbal_;
    Eigen::Vector3d t_camera2gimbal_;
    Eigen::Matrix3d R_gimbal2world_;
    Eigen::Vector3d buff_xyz_in_gimabal;
    Eigen::Vector3d buff_xyz_in_world;

}




}