"""Report-only RF-DETR node. Never publishes vehicle commands."""

import json
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .object_depth import box_depth_details, stamp_seconds


class ObjectDetector(Node):
    def __init__(self):
        super().__init__("gem_object_detector")
        defaults = {
            "checkpoint": "",
            "camera_topic": "/oak/rgb/image_raw",
            "depth_topic": "/oak/stereo/image_raw",
            "depth_aligned_to_rgb": True,
            "confidence": 0.6,
            "device": "cpu",
            "resolution": 512,
            "max_depth_delta_sec": 0.1,
            "max_frame_age_sec": 1.0,
            "depth_16u_scale": 0.001,
            "depth_32f_scale": 1.0,
            "person_torso_depth_fallback": False,
            "person_confidence": 0.6,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.params = {name: self.get_parameter(name).value for name in defaults}
        checkpoint = Path(self.params["checkpoint"]).expanduser()
        if not checkpoint.is_file():
            raise ValueError("Set checkpoint to the trusted local v2 .pth file")
        if not 0 < self.params["confidence"] <= 1:
            raise ValueError("confidence must be in (0, 1]")
        if not 0 < self.params["person_confidence"] <= 1:
            raise ValueError("person_confidence must be in (0, 1]")
        for key in (
            "max_depth_delta_sec",
            "max_frame_age_sec",
            "depth_16u_scale",
            "depth_32f_scale",
        ):
            if self.params[key] <= 0:
                raise ValueError(f"{key} must be positive")
        from rfdetr import RFDETRSmall

        self.model = RFDETRSmall(
            pretrain_weights=str(checkpoint),
            num_classes=2,
            resolution=self.params["resolution"],
            device=self.params["device"],
        )
        self.names = ["person", "stop_sign"]
        actual = getattr(self.model, "class_names", None)
        if actual is not None and list(actual) != self.names:
            raise ValueError(f"Unexpected checkpoint class names: {actual}")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.pending = None
        self.depths = deque(maxlen=20)
        self.stop_event = threading.Event()
        self.wake = threading.Event()
        self.detections = self.create_publisher(String, "/gem/objects/detections", 10)
        self.annotated = self.create_publisher(Image, "/gem/objects/annotated", 1)
        self.create_subscription(
            Image, self.params["camera_topic"], self.on_rgb, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, self.params["depth_topic"], self.on_depth, qos_profile_sensor_data
        )
        self.worker = threading.Thread(target=self.run_worker, daemon=True)
        self.worker.start()
        self.get_logger().info(
            "Report-only detector started; no vehicle commands are published"
        )

    def on_rgb(self, msg):
        with self.lock:
            self.pending = (msg, time.monotonic())
        self.wake.set()

    def on_depth(self, msg):
        with self.lock:
            self.depths.append((msg, time.monotonic()))

    def depth_for(self, rgb, received):
        if not self.params["depth_aligned_to_rgb"]:
            return None, "alignment_unverified"
        if stamp_seconds(rgb.header.stamp) <= 0:
            return None, "missing_rgb_timestamp"
        with self.lock:
            candidates = list(self.depths)
        if not candidates:
            return None, "no_depth"
        msg, arrival = min(
            candidates,
            key=lambda item: abs(
                stamp_seconds(item[0].header.stamp) - stamp_seconds(rgb.header.stamp)
            ),
        )
        if time.monotonic() - arrival > self.params["max_frame_age_sec"]:
            return None, "stale_depth"
        if (
            stamp_seconds(msg.header.stamp) <= 0
            or abs(stamp_seconds(msg.header.stamp) - stamp_seconds(rgb.header.stamp))
            > self.params["max_depth_delta_sec"]
        ):
            return None, "unsynchronized_depth"
        if (msg.height, msg.width) != (rgb.height, rgb.width):
            return None, "shape_mismatch"
        if msg.encoding not in ("16UC1", "32FC1"):
            return None, "unsupported_encoding"
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough").astype(
            np.float32
        )
        scale = (
            self.params["depth_16u_scale"]
            if msg.encoding == "16UC1"
            else self.params["depth_32f_scale"]
        )
        return depth * scale, "available"

    def publish_status(self, msg, status, **fields):
        payload = {
            "status": status,
            "report_only": True,
            "source_stamp": {
                "sec": msg.header.stamp.sec,
                "nanosec": msg.header.stamp.nanosec,
            },
            "frame_id": msg.header.frame_id,
            **fields,
        }
        self.detections.publish(String(data=json.dumps(payload, allow_nan=False)))

    def run_worker(self):
        while not self.stop_event.is_set():
            self.wake.wait(0.2)
            self.wake.clear()
            with self.lock:
                item, self.pending = self.pending, None
            if item is None:
                continue
            msg, received = item
            try:
                if time.monotonic() - received > self.params["max_frame_age_sec"]:
                    self.publish_status(msg, "stale", detections=[])
                    continue
                depth, depth_status = self.depth_for(msg, received)
                bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8").copy()
                started = time.monotonic()
                prediction = self.model.predict(
                    PILImage.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
                    threshold=self.params["confidence"],
                )
                elapsed = (time.monotonic() - started) * 1000
                age = time.monotonic() - received
                if age > self.params["max_frame_age_sec"]:
                    self.publish_status(
                        msg, "stale", detections=[], processing_age_sec=age
                    )
                    continue
                records = []
                rejected_person_candidates = []
                for box, class_id, score in zip(
                    prediction.xyxy, prediction.class_id, prediction.confidence
                ):
                    class_id, score = int(class_id), float(score)
                    box = [float(v) for v in box]
                    if class_id not in (0, 1) or not np.isfinite(box + [score]).all():
                        continue
                    if class_id == 0 and score < self.params["person_confidence"]:
                        rejected_person_candidates.append(
                            {"confidence": score, "xyxy": box}
                        )
                        continue
                    if depth is not None:
                        sample = box_depth_details(
                            depth,
                            box,
                            person_torso_fallback=(
                                class_id == 0
                                and self.params["person_torso_depth_fallback"]
                            ),
                        )
                    else:
                        sample = {
                            "depth_z_m": None,
                            "depth_sample_status": depth_status,
                            "depth_sample_region": "unavailable",
                        }
                    distance = sample["depth_z_m"]
                    records.append(
                        {
                            "class_id": class_id,
                            "class_name": self.names[class_id],
                            "confidence": score,
                            "xyxy": box,
                            **sample,
                        }
                    )
                    x1, y1, x2, y2 = map(int, box)
                    label = f"{self.names[class_id]} {score:.2f}"
                    if distance is not None:
                        label += f" z={distance:.1f}m"
                    else:
                        label += " depth=" + sample["depth_sample_status"]
                    cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        bgr,
                        label,
                        (max(0, x1), max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                    )
                self.publish_status(
                    msg,
                    "ok",
                    detections=records,
                    depth_status=depth_status,
                    inference_ms=elapsed,
                    processing_age_sec=age,
                    person_confidence_threshold=self.params["person_confidence"],
                    rejected_person_candidates=rejected_person_candidates,
                )
                output = self.bridge.cv2_to_imgmsg(bgr, encoding="bgr8")
                output.header = msg.header
                self.annotated.publish(output)
            except Exception as exc:
                self.get_logger().error(f"Detection failed: {exc}")
                self.publish_status(msg, "error", detections=[], message=str(exc))

    def destroy_node(self):
        self.stop_event.set()
        self.wake.set()
        self.worker.join()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ObjectDetector()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
