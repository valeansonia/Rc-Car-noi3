# Porneste TOT ce trebuie pt masina (semne de circulatie + line detection +
# directie), dintr-o singura comanda -- nu mai trebuie deschise terminale
# separate, in ordine, manual:
#
#   ros2 launch object_detection car_full.launch.py
#
# Include, in ordine:
#   1. traffic_sign_detection.launch.py (object_detection) -- deschide
#      camera ZED, ruleaza detectia semnelor, publica /traffic_signs SI
#      re-publica imaginea stanga pe /ZEDcam/image_raw
#   2. lateral_control.launch.py (lateral_control) -- HDwebCam,
#      in_lane_positioning, lane_information, steering_control. Acestea se
#      abnoneaza la /ZEDcam/image_raw -- il primesc de la (1), nu mai
#      deschid ele insele camera ZED.
import os
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    traffic_sign_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('object_detection'),
                'launch', 'traffic_sign_detection.launch.py',
            )
        )
    )

    lateral_control_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('lateral_control'),
                'launch', 'lateral_control.launch.py',
            )
        )
    )

    return LaunchDescription([
        traffic_sign_launch,
        lateral_control_launch,
    ])
