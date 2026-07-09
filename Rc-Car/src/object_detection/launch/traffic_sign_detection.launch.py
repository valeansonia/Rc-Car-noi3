# Porneste nodul de detectie a semnelor de circulatie cu o singura comanda:
#
#   ros2 launch object_detection traffic_sign_detection.launch.py
#
# Optional, cu fereastra de debug (vezi camera + cutiile desenate, util
# cand testezi prima data pe masina cu un monitor conectat):
#
#   ros2 launch object_detection traffic_sign_detection.launch.py debug_display:=true
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    debug_display_arg = DeclareLaunchArgument(
        'debug_display', default_value='false',
        description='Deschide o fereastra cu imaginea de la camera si cutiile detectate'
    )

    # folderul cu sistem_hibrid.py + modelele .pt/.h5 -- schimba valoarea
    # implicita daca pe masina codul de detectie e in alta parte
    detection_dir_arg = DeclareLaunchArgument(
        'detection_dir',
        default_value=os.path.expanduser(
            '~/Rusu_Alexandra_Maria/rc-car/Rc-Car-Chimera/Rc-Car'
        ),
        description='Folderul cu sistem_hibrid.py si modelele YOLO/CNN'
    )

    set_detection_dir_env = SetEnvironmentVariable(
        name='TRAFFIC_SIGN_DETECTION_DIR',
        value=LaunchConfiguration('detection_dir'),
    )

    traffic_sign_node = Node(
        package='object_detection',
        executable='traffic_sign_node',
        name='traffic_sign_node',
        output='screen',
        parameters=[{'debug_display': LaunchConfiguration('debug_display')}],
    )

    return LaunchDescription([
        debug_display_arg,
        detection_dir_arg,
        set_detection_dir_env,
        traffic_sign_node,
    ])
