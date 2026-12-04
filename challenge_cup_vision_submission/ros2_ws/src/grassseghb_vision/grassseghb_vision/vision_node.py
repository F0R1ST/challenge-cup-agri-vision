from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import rclpy
from cv_bridge import CvBridge
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from rclpy.time import Time

from .runtime_core import (
    create_session,
    load_preprocess,
    make_debug_panel,
    predict,
    prepare_image,
    sha256_file,
)


class VisionNode(Node):
    def __init__(self) -> None:
        super().__init__("grassseghb_vision")
        self.declare_parameter("model_path", "")
        self.declare_parameter("preprocess_path", "")
        self.declare_parameter("input_topic", "/camera/image_raw")
        self.declare_parameter("threads", 4)
        self.declare_parameter("max_rate_hz", 5.0)
        self.declare_parameter("max_frame_age_ms", 500.0)
        self.declare_parameter("stale_timeout_ms", 1000.0)
        self.declare_parameter("min_lawn_confidence", 0.70)
        self.declare_parameter("min_cover_none_confidence", 0.70)
        self.declare_parameter("publish_debug_panel", False)

        model_path = self._required_path("model_path")
        preprocess_path = self._required_path("preprocess_path")
        self._threads = max(1, int(self.get_parameter("threads").value))
        self._max_rate_hz = float(self.get_parameter("max_rate_hz").value)
        self._max_frame_age_ms = float(self.get_parameter("max_frame_age_ms").value)
        self._stale_timeout_ms = float(self.get_parameter("stale_timeout_ms").value)
        self._min_lawn_confidence = float(
            self.get_parameter("min_lawn_confidence").value
        )
        self._min_cover_none_confidence = float(
            self.get_parameter("min_cover_none_confidence").value
        )
        self._publish_debug_panel = bool(
            self.get_parameter("publish_debug_panel").value
        )
        if self._max_rate_hz < 0.0:
            raise ValueError("max_rate_hz must be non-negative")
        if self._max_frame_age_ms < 0.0:
            raise ValueError("max_frame_age_ms must be non-negative")
        if self._stale_timeout_ms <= 0.0:
            raise ValueError("stale_timeout_ms must be positive")

        self.get_logger().info(f"Loading ONNX model: {model_path}")
        self._preprocess = load_preprocess(preprocess_path)
        self._session = create_session(model_path, self._threads)
        self._model_sha256 = sha256_file(model_path)
        self._bridge = CvBridge()

        status_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._lawn_publisher = self.create_publisher(Image, "lawn_mask", qos_profile_sensor_data)
        self._cover_publisher = self.create_publisher(Image, "cover_mask", qos_profile_sensor_data)
        self._mowable_publisher = self.create_publisher(
            Image, "mowable_mask", qos_profile_sensor_data
        )
        self._valid_publisher = self.create_publisher(Bool, "vision_valid", status_qos)
        self._diagnostics_publisher = self.create_publisher(
            DiagnosticArray, "diagnostics", status_qos
        )
        self._debug_publisher = (
            self.create_publisher(Image, "debug_panel", qos_profile_sensor_data)
            if self._publish_debug_panel
            else None
        )

        input_topic = str(self.get_parameter("input_topic").value)
        self._subscription = self.create_subscription(
            Image, input_topic, self._image_callback, qos_profile_sensor_data
        )
        self._last_start_monotonic = float("-inf")
        self._last_success_monotonic: float | None = None
        self._valid_state: bool | None = None
        self._watchdog = self.create_timer(0.2, self._watchdog_callback)
        self._set_valid(False, force=True)
        self._publish_diagnostic(
            DiagnosticStatus.WARN,
            "waiting_for_first_valid_frame",
            {},
        )
        self.get_logger().info(
            f"Ready; subscribing to {input_topic}; model_sha256={self._model_sha256}"
        )

    def _required_path(self, parameter_name: str) -> Path:
        raw = str(self.get_parameter(parameter_name).value).strip()
        if not raw:
            raise ValueError(f"ROS parameter '{parameter_name}' is required")
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{parameter_name} does not exist: {path}")
        return path

    def _frame_age_ms(self, message: Image) -> float | None:
        stamp = message.header.stamp
        if stamp.sec == 0 and stamp.nanosec == 0:
            return None
        now = self.get_clock().now()
        message_time = Time.from_msg(stamp)
        age = (now - message_time).nanoseconds / 1_000_000.0
        return max(0.0, age)

    def _image_callback(self, message: Image) -> None:
        now_monotonic = time.monotonic()
        if self._max_rate_hz > 0.0:
            minimum_period = 1.0 / self._max_rate_hz
            if now_monotonic - self._last_start_monotonic < minimum_period:
                return
        self._last_start_monotonic = now_monotonic

        frame_age_ms = self._frame_age_ms(message)
        if (
            frame_age_ms is not None
            and self._max_frame_age_ms > 0.0
            and frame_age_ms > self._max_frame_age_ms
        ):
            self._invalidate(
                "stale_input_frame",
                {"frame_age_ms": f"{frame_age_ms:.1f}"},
            )
            return

        processing_started = time.perf_counter()
        try:
            frame_bgr = self._bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            preprocess_started = time.perf_counter()
            input_tensor = prepare_image(frame_bgr, self._preprocess)
            preprocess_ms = (time.perf_counter() - preprocess_started) * 1000.0
            inference_started = time.perf_counter()
            prediction = predict(
                self._session,
                input_tensor,
                min_lawn_confidence=self._min_lawn_confidence,
                min_cover_none_confidence=self._min_cover_none_confidence,
            )
            inference_ms = (time.perf_counter() - inference_started) * 1000.0
            self._publish_mask(
                self._lawn_publisher, prediction.lawn_mask, message
            )
            self._publish_mask(
                self._cover_publisher, prediction.cover_mask, message
            )
            self._publish_mask(
                self._mowable_publisher, prediction.mowable_mask, message
            )
            if self._debug_publisher is not None:
                panel = make_debug_panel(frame_bgr, prediction)
                panel_message = self._bridge.cv2_to_imgmsg(panel, encoding="bgr8")
                panel_message.header = message.header
                self._debug_publisher.publish(panel_message)
        except Exception as exc:  # ROS callbacks must fail closed rather than die silently
            self.get_logger().error(f"Vision inference failed: {type(exc).__name__}: {exc}")
            self._invalidate("inference_error", {"exception": type(exc).__name__})
            return

        processing_ms = (time.perf_counter() - processing_started) * 1000.0
        success_monotonic = time.monotonic()
        output_period_ms = (
            None
            if self._last_success_monotonic is None
            else (success_monotonic - self._last_success_monotonic) * 1000.0
        )
        self._last_success_monotonic = success_monotonic
        self._set_valid(True)
        values = {
            "model_sha256": self._model_sha256,
            "preprocess_ms": f"{preprocess_ms:.1f}",
            "inference_ms": f"{inference_ms:.1f}",
            "processing_ms": f"{processing_ms:.1f}",
            "frame_age_ms": "unknown" if frame_age_ms is None else f"{frame_age_ms:.1f}",
            "output_period_ms": (
                "first_frame" if output_period_ms is None else f"{output_period_ms:.1f}"
            ),
            "mowable_ratio": f"{prediction.mowable_ratio:.6f}",
            "mean_lawn_confidence": f"{prediction.mean_lawn_confidence:.6f}",
            "mean_cover_confidence": f"{prediction.mean_cover_confidence:.6f}",
            "mask_height": str(prediction.lawn_mask.shape[0]),
            "mask_width": str(prediction.lawn_mask.shape[1]),
        }
        self._publish_diagnostic(DiagnosticStatus.OK, "vision_valid", values)

    def _publish_mask(
        self,
        publisher: Publisher,
        mask: np.ndarray,
        source: Image,
    ) -> None:
        mask_message = self._bridge.cv2_to_imgmsg(mask, encoding="mono8")
        mask_message.header = source.header
        publisher.publish(mask_message)

    def _watchdog_callback(self) -> None:
        if self._last_success_monotonic is None:
            return
        elapsed_ms = (time.monotonic() - self._last_success_monotonic) * 1000.0
        if elapsed_ms > self._stale_timeout_ms and self._valid_state is not False:
            self._invalidate(
                "vision_output_stale",
                {"time_since_success_ms": f"{elapsed_ms:.1f}"},
            )

    def _invalidate(self, reason: str, values: dict[str, str]) -> None:
        self._set_valid(False)
        self._publish_diagnostic(DiagnosticStatus.ERROR, reason, values)

    def _set_valid(self, value: bool, *, force: bool = False) -> None:
        if force or self._valid_state is None or self._valid_state != value:
            self._valid_publisher.publish(Bool(data=value))
            self._valid_state = value

    def _publish_diagnostic(
        self,
        level: int,
        message: str,
        values: dict[str, str],
    ) -> None:
        array = DiagnosticArray()
        array.header.stamp = self.get_clock().now().to_msg()
        status = DiagnosticStatus()
        status.level = level
        status.name = f"{self.get_fully_qualified_name()}: inference"
        status.message = message
        status.hardware_id = self._model_sha256[:16]
        status.values = [KeyValue(key=key, value=value) for key, value in values.items()]
        array.status = [status]
        self._diagnostics_publisher.publish(array)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node: VisionNode | None = None
    try:
        node = VisionNode()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
