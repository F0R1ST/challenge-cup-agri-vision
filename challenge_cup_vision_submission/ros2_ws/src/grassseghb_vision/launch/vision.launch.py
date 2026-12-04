from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    model = LaunchConfiguration("model")
    preprocess = LaunchConfiguration("preprocess")
    input_topic = LaunchConfiguration("input_topic")
    namespace = LaunchConfiguration("namespace")
    parameters = PathJoinSubstitution(
        [FindPackageShare("grassseghb_vision"), "config", "vision.yaml"]
    )
    default_preprocess = PathJoinSubstitution(
        [FindPackageShare("grassseghb_vision"), "config", "preprocess.json"]
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "model", description="Absolute path to the accepted student ONNX model"
            ),
            DeclareLaunchArgument(
                "preprocess",
                default_value=default_preprocess,
                description="Path to preprocess.json",
            ),
            DeclareLaunchArgument(
                "input_topic", default_value="/camera/image_raw"
            ),
            DeclareLaunchArgument("namespace", default_value="vision"),
            Node(
                package="grassseghb_vision",
                executable="vision_node",
                name="grassseghb_vision",
                namespace=namespace,
                output="screen",
                parameters=[
                    parameters,
                    {
                        "model_path": model,
                        "preprocess_path": preprocess,
                        "input_topic": input_topic,
                    },
                ],
            ),
        ]
    )
