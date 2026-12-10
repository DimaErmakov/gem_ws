#!/usr/bin/env python3

# ================================================================
# Description: Pure pursuit for GEM. Waypoints come from the front
#   camera (lane keeping) and the depth topic. GPS is used only to
#   record the start point and to finish once the vehicle is back
#   within stop_distance of it.
# Author: Zillur Rahman, Jiaming Zhang, Hang Cui, Dimitry
# Date: 2026-09-03
# aiden's lidar and upgraded stop sign
# ================================================================

import os
import json
import time
import math
import numpy as np

import scipy.signal as signal
import pymap3d as pm
import pygame

import rclpy
from rclpy.node import Node

from std_msgs.msg import Bool, Float32, String
from .aiden_object_stop import ObjectStop
from pacmod2_msgs.msg import (
    PositionWithSpeed,
    VehicleSpeedRpt,
    GlobalCmd,
    SystemCmdFloat,
    SystemCmdInt,
    GlobalRpt,
    SystemRptFloat,
    SystemRptInt,
)

from sensor_msgs.msg import Image, NavSatFix, PointCloud2

# from septentrio_gnss_driver.msg import INSNavGeod
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PointStamped

# import torch
from cv_bridge import CvBridge
from sensor_msgs_py import point_cloud2
import sys
import logging

LaneDetection_DIR = "/home/gem/gem_ws_gem_or_death/" "LaneAssist/src/LaneDetection"
if LaneDetection_DIR not in sys.path:
    sys.path.append(LaneDetection_DIR)
from detect import LaneDetection

LaneKeeping_DIR = "/home/gem/gem_ws_gem_or_death/" "LaneAssist/src/LaneKeeping"
if LaneKeeping_DIR not in sys.path:
    sys.path.append(LaneKeeping_DIR)
from lanekeeping import LaneKeeping

# GPS finish is armed only after the vehicle leaves this radius around the
# start point, so the program does not finish at the start. Not a ROS parameter.
START_ZONE_RADIUS = 3.0
NO_LANE_SPEED = 1.7

# Initialize pygame for joystick
pygame.init()
pygame.joystick.init()
if pygame.joystick.get_count() == 0:
    raise RuntimeError("No joystick connected")
joystick = pygame.joystick.Joystick(0)
joystick.init()


class PID:
    def __init__(self, kp, ki, kd, wg=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.wg = wg
        self.iterm = 0
        self.last_e = 0
        self.last_t = None

    def reset(self):
        self.iterm = 0
        self.last_e = 0
        self.last_t = None

    def get_control(self, t, e):
        if self.last_t is None:
            dt = 0.0
            de = 0.0
        else:
            dt = t - self.last_t
            de = (e - self.last_e) / dt if dt > 0.0 else 0.0

        self.iterm += e * dt
        if self.wg is not None:
            self.iterm = max(min(self.iterm, self.wg), -self.wg)

        self.last_e = e
        self.last_t = t

        return self.kp * e + self.ki * self.iterm + self.kd * de


class OnlineFilter:
    def __init__(self, cutoff, fs, order):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        self.b, self.a = signal.butter(order, normal_cutoff, btype="low", analog=False)
        self.z = signal.lfilter_zi(self.b, self.a)

    def get_data(self, data):
        filted, self.z = signal.lfilter(self.b, self.a, [data], zi=self.z)
        return filted[0]


class PurePursuit(Node):

    def __init__(self):
        super().__init__("pure_pursuit_node")
        # Declare parameters with default values

        self.declare_parameter("vehicle_name", "e4")
        vehicle_name = self.get_parameter("vehicle_name").value
        self.declare_parameter("wheelbase", 2.57)
        self.declare_parameter("rate_hz", 20)
        self.declare_parameter("offset", 1.26)
        self.declare_parameter("origin_lat", 40.0927422)
        self.declare_parameter("origin_lon", -88.2359639)
        self.declare_parameter("max_accel", 0.1)
        self.declare_parameter("stop_distance", 2.0)

        self.declare_parameter("kick_start_accel", 0.3)
        self.declare_parameter("kick_start_duration", 1.0)

        self.declare_parameter("kick_start_speed_threshold", 0.10)

        self.declare_parameter("pid/kp", 0.6)
        self.declare_parameter("pid/ki", 0.0)
        self.declare_parameter("pid/kd", 0.1)
        self.declare_parameter("pid/wg", 10)

        self.declare_parameter("filter/cutoff", 1.2)
        self.declare_parameter("filter/fs", 30)
        self.declare_parameter("filter/order", 4)

        if vehicle_name == "":
            self.get_logger().warn(
                "No vehicle_name parameter found. No config file loaded, defaulting to 'e4' parameters."
            )
        else:
            self.get_logger().info(f"Using vehicle config: {vehicle_name}")
        self.vehicle_name = self.get_parameter("vehicle_name").value
        self.rate_hz = self.get_parameter("rate_hz").value
        self.look_ahead = 5.0
        self.wheelbase = self.get_parameter("wheelbase").value
        self.offset = self.get_parameter("offset").value
        self.olat = self.get_parameter("origin_lat").value
        self.olon = self.get_parameter("origin_lon").value
        self.stop_dist_threshold = self.get_parameter("stop_distance").value
        self.kick_start_accel = self.get_parameter("kick_start_accel").value
        self.kick_start_duration = self.get_parameter("kick_start_duration").value
        self.kick_start_speed_threshold = self.get_parameter(
            "kick_start_speed_threshold"
        ).value

        self.desired_speed = 1.3
        self.max_accel = min(
            2.0, self.get_parameter("max_accel").value
        )  # max acceleration capped at 2 m/s^2
        self.pid_speed = PID(
            kp=self.get_parameter("pid/kp").value,
            ki=self.get_parameter("pid/ki").value,
            kd=self.get_parameter("pid/kd").value,
            wg=self.get_parameter("pid/wg").value,
        )
        self.speed_filter = OnlineFilter(
            cutoff=self.get_parameter("filter/cutoff").value,
            fs=self.get_parameter("filter/fs").value,
            order=self.get_parameter("filter/order").value,
        )

        self.goal = 0
        self.declare_parameter("lane_width", 3)
        self.lane_width = self.get_parameter("lane_width").value
        self.declare_parameter("fx", 456.55551147)
        self.fx = self.get_parameter("fx").value
        self.declare_parameter("multi_class", True)
        self.multi_class = self.get_parameter("multi_class").value
        self.declare_parameter("fy", 456.40646362)
        self.fy = self.get_parameter("fy").value
        self.declare_parameter("cx", 382.24740601)
        self.cx = self.get_parameter("cx").value
        self.declare_parameter("cy", 242.46728516)
        self.cy = self.get_parameter("cy").value
        self.declare_parameter("img_width", 768)
        self.declare_parameter("img_height", 480)
        self.get_logger().info(f"{self.desired_speed}")
        self.count_no_way = 0

        self._img_width = self.get_parameter("img_width").value
        self._img_height = self.get_parameter("img_height").value
        self.declare_parameter("height_of_cones_threshold", 1)  # real height is 0.75
        self.height_of_cones_threshold = self.get_parameter(
            "height_of_cones_threshold"
        ).value

        self.declare_parameter("camera_topic", "/oak/rgb/image_raw")
        self.camera_topic = self.get_parameter("camera_topic").value
        # self.declare_parameter("lidar_topic", "/ouster/points")
        # self.lidar_topic = self.get_parameter("lidar_topic").value

        self.declare_parameter("depth_camera_topic", "/oak/stereo/image_raw")
        self.depth_camera_topic = self.get_parameter("depth_camera_topic").value

        self.declare_parameter("depth_output_topic", "/ADD_depth_image_output")
        self.depth_output_topic = self.get_parameter("depth_output_topic").value

        self.declare_parameter("lane_fit_topic", "/ADD_lane_fit_topic")
        self.lane_fit_topic = self.get_parameter("lane_fit_topic").value

        self.current_steer_rad = 0.0
        self.create_subscription(
            SystemRptFloat, "/pacmod/steering_rpt", self.steer_rpt_callback, 10
        )

        # Lane detection and keeping are created once here, not per frame
        self._lane_keeper = LaneKeeping(
            self._img_width,
            self._img_height,
            logging.getLogger("LaneKeeping"),
        )
        self._lane_detector = LaneDetection(
            self._img_width,
            self._img_height,
            self._lane_keeper,
        )

        self._cv_bridge = CvBridge()
        self._depth_m = None

        # Steering-error brake state (steering-wheel degrees)
        self.steer_brake_on_deg = 60.0  # engage brake above this error
        self.steer_brake_off_deg = 40.0  # release brake below this error
        self.steer_brake_active = False
        # TODO
        self.declare_parameter("object_control_enabled", True)

        self.declare_parameter("object_stop_distance_m", 8.0)
        self.declare_parameter("object_stop_brake", 0.8)
        self.declare_parameter("object_brake_ramp_sec", 0.5)
        self.declare_parameter("object_result_timeout_sec", 1.0)
        self.object_control_enabled = self.get_parameter("object_control_enabled").value
        distance = self.get_parameter("object_stop_distance_m").value
        self.object_stop_brake = self.get_parameter("object_stop_brake").value
        self.object_brake_ramp_sec = self.get_parameter("object_brake_ramp_sec").value
        timeout = self.get_parameter("object_result_timeout_sec").value
        if self.object_control_enabled:
            if not (
                math.isfinite(distance)
                and distance > 0
                and math.isfinite(self.object_stop_brake)
                and 0 < self.object_stop_brake <= 0.8
                and math.isfinite(self.object_brake_ramp_sec)
                and self.object_brake_ramp_sec > 0
                and math.isfinite(timeout)
                and timeout > 0
            ):
                raise ValueError(
                    "Object control requires verified depth, calibrated positive "
                    "stop distance/brake, and a positive timeout"
                )
        self._object_stop = ObjectStop(distance, timeout)
        # Use the unchanged helper separately for pedestrians, so a sign cannot
        # overwrite a pedestrian reason when both appear in the same result.
        self._pedestrian_stop = ObjectStop(distance, timeout)
        self._stop_sign_state = "armed"
        self._stop_sign_hold_started = None
        self._stop_sign_last_step = None
        self._stop_sign_near = False
        self._stop_sign_expires = None
        self._stop_sign_clear_since = None
        self._stop_sign_clear_count = 0
        self._stop_sign_last_clear = None
        self._object_speed_mps = None
        self._object_speed_received = None
        self._object_last_reason = None
        self._object_brake_started = None
        self.create_subscription(
            String, "/gem/objects/detections", self._on_object_detections, 1
        )

        # Latest camera-derived waypoints in vehicle frame (x forward, y left), near to far
        self.waypoints = np.empty((0, 2), dtype=float)
        # self.waypoint_pixels = []

        self.create_subscription(
            Image, self.depth_camera_topic, self._on_depth_image, 10
        )
        self.depth_pub = self.create_publisher(Image, self.depth_output_topic, 10)

        self.lane_fit_pub = self.create_publisher(Image, self.lane_fit_topic, 10)

        # Subscriptions
        self.create_subscription(NavSatFix, "/navsatfix", self.gnss_callback, 10)
        # self.create_subscription(INSNavGeod, "/insnavgeod", self.ins_callback, 10)
        self.create_subscription(Bool, "/pacmod/enabled", self.enable_callback, 10)
        self.create_subscription(
            VehicleSpeedRpt, "/pacmod/vehicle_speed_rpt", self.speed_callback, 10
        )
        self.create_subscription(
            SystemRptFloat, "/pacmod/brake_rpt", self.brake_rpt_callback, 10
        )
        self.current_brake = 0.0
        self.create_subscription(
            SystemRptInt, "/pacmod/shift_rpt", self.shift_rpt_callback, 10
        )
        self.current_gear = 2

        self.create_subscription(
            Float32, "/joystick/brake_value", self.brake_callback, 10
        )
        self.pacmod_override_active = False
        self.create_subscription(
            GlobalRpt, "/pacmod/global_rpt", self.global_rpt_callback, 10
        )
        self.create_subscription(Image, self.camera_topic, self._on_camera_image, 10)
        # self.create_subscription(
        #     PointCloud2, self.lidar_topic, self._on_lidar_points, 10
        # )

        # Publishers
        self.global_pub = self.create_publisher(GlobalCmd, "/pacmod/global_cmd", 10)
        self.gear_pub = self.create_publisher(SystemCmdInt, "/pacmod/shift_cmd", 10)
        self.brake_pub = self.create_publisher(SystemCmdFloat, "/pacmod/brake_cmd", 10)
        self.accel_pub = self.create_publisher(SystemCmdFloat, "/pacmod/accel_cmd", 10)
        self.turn_pub = self.create_publisher(SystemCmdInt, "/pacmod/turn_cmd", 10)
        self.steer_pub = self.create_publisher(
            PositionWithSpeed, "/pacmod/steering_cmd", 10
        )

        self.local_odom_pub = self.create_publisher(Odometry, "/gem/local_odom", 10)
        self.target_point_pub = self.create_publisher(
            PointStamped, "/pure_pursuit/target_point", 10
        )

        # Commands
        self.global_cmd = GlobalCmd(
            enable=False, clear_override=True, ignore_override=False
        )
        self.gear_cmd = SystemCmdInt(command=2)  # NEUTRAL
        self.brake_cmd = SystemCmdFloat(command=0.0)
        self.accel_cmd = SystemCmdFloat(command=0.0)
        self.turn_cmd = SystemCmdInt(command=1)  # no signal
        self.steer_cmd = PositionWithSpeed(
            angular_position=0.0, angular_velocity_limit=4.0
        )

        # Initialize
        self.cone_detected = False
        self._in_turn = False

        # GPS state: used only for the start point and the finish check
        self.lat = 0.0
        self.lon = 0.0
        self.start_lat = 0.0
        self.start_lon = 0.0
        self.start_recorded = False
        self.left_start_zone = False
        self.finished = False
        self.required_laps = 2
        self.completed_laps = 0

        # self.heading = 0.0
        self.speed = 0.0
        self.gem_enable = False
        self.pacmod_enable = False
        self.brake_value = 0.0
        self.is_stopping = False
        self.stop_start_time = 0.0
        self.ramp_duration = 1.5
        self.max_stop_brake = 0.7
        self.kick_start_active = False
        self.kick_start_end_time = 0.0
        # self._dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.timer = self.create_timer(1.0 / self.rate_hz, self.control_loop)

    def steer_rpt_callback(self, msg):
        self.current_steer_rad = msg.output

    def gnss_callback(self, msg):
        # Ignore invalid fixes. The first valid fix becomes the start point.
        if msg.status.status < 0 or not (
            math.isfinite(msg.latitude) and math.isfinite(msg.longitude)
        ):
            return

        self.lat = msg.latitude
        self.lon = msg.longitude

        if not self.start_recorded:
            self.start_lat = self.lat
            self.start_lon = self.lon
            self.start_recorded = True
            self.get_logger().info(
                f"Start point recorded: lat {self.start_lat:.7f}, lon {self.start_lon:.7f}"
            )

    # def ins_callback(self, msg):
    #     self.heading = msg.heading

    def dist_to_start(self):
        """Distance in meters from the current GPS fix to the recorded start point."""
        if not self.start_recorded:
            return None
        e, n, _ = pm.geodetic2enu(
            self.lat, self.lon, 0.0, self.start_lat, self.start_lon, 0.0
        )
        return math.hypot(e, n)

    def speed_callback(self, msg):
        raw_speed = float(msg.vehicle_speed)
        if not math.isfinite(raw_speed):
            self._object_speed_mps = None
            self._object_speed_received = None
            return
        self._object_speed_mps = raw_speed
        self._object_speed_received = time.monotonic()
        self.speed = self.speed_filter.get_data(raw_speed)

    def enable_callback(self, msg):
        self.pacmod_enable = msg.data

    def global_rpt_callback(self, msg):
        self.pacmod_override_active = msg.override_active

        if self.pacmod_override_active:
            # Operator physically grabbed the steering wheel/brake/accelerator.
            self.global_cmd.enable = False
            self.get_logger().warn(
                "Manual override detected on PACMod - disengaging autonomous control",
                throttle_duration_sec=1.0,
            )
            self.gear_cmd.command = 2  # NEUTRAL
            self.gear_pub.publish(self.gear_cmd)

            self.global_pub.publish(self.global_cmd)

    def brake_callback(self, msg):
        self.brake_value = msg.data

    def brake_rpt_callback(self, msg):
        self.current_brake = msg.output

    def shift_rpt_callback(self, msg):
        self.current_gear = msg.output

    # def _on_camera_info(self, msg):
    #     intrinsic_matrix = np.array(msg)
    def pixel_to_vehicle_frame(self, u, v, depth):
        X_cam = (u - self.cx) * depth / self.fx
        # Y_cam = (v - self.cy) * depth / self.fy
        # TODO
        # x_veh = depth + self.offset
        x_veh = depth

        y_veh = -X_cam

        return x_veh, y_veh

    def get_depth_at(
        self,
        depth_image,
        u,
        v,
        default_depth=2.0,
        min_depth=0.05,
        max_depth=None,
        window_size=5,
    ):

        if depth_image is None or getattr(depth_image, "ndim", 0) != 2:
            self.get_logger().warn(
                "Depth image is None or not 2D; returning default depth.",
                throttle_duration_sec=2.0,
            )
            return default_depth

        try:
            uu = int(round(u))
            vv = int(round(v))
            height, width = depth_image.shape

            if not (0 <= vv < height and 0 <= uu < width):
                return default_depth

            if window_size <= 1:
                d = float(depth_image[vv, uu])
                if not np.isfinite(d) or d < min_depth:
                    return default_depth
                if max_depth is not None and d > max_depth:
                    return default_depth
                return d

            half = window_size // 2
            v0, v1 = max(0, vv - half), min(height, vv + half + 1)
            u0, u1 = max(0, uu - half), min(width, uu + half + 1)

            patch = np.asarray(depth_image[v0:v1, u0:u1], dtype=np.float64)
            valid = patch[np.isfinite(patch) & (patch >= min_depth)]
            if max_depth is not None:
                valid = valid[valid <= max_depth]

            if valid.size == 0:
                return default_depth

            return float(np.median(valid))

        except (TypeError, ValueError, IndexError) as exc:
            self.get_logger().debug(f"Error extracting depth at ({u}, {v}): {exc}")
            return default_depth

    def desired_lane_to_waypoints(self, desired_lane, depth_map):
        """Convert the LaneKeeping desired lane (one pixel column per row) into
        vehicle-frame waypoints ordered near to far. Rows without valid depth
        are dropped instead of being placed at a default distance.

        Returns the waypoints and the matching pixel locations for visualization.
        """
        if desired_lane is None:
            self.get_logger().warn("No lane detected", throttle_duration_sec=2.0)
            return [], []

        # Scale depth lookups if the depth image resolution differs from the RGB image
        if depth_map is not None and getattr(depth_map, "ndim", 0) == 2:
            sx = depth_map.shape[1] / self._img_width
            sy = depth_map.shape[0] / self._img_height
        else:
            sx = sy = 1.0

        rows = self._lane_keeper.plot_y  # bottom (near) to top (far)
        waypoints = []
        pixels = []

        for u, v in zip(desired_lane, rows):
            if not (0 <= u < self._img_width):
                continue
            # NaN default: pixels without valid depth are skipped below
            depth = self.get_depth_at(depth_map, u * sx, v * sy, default_depth=np.nan)
            if not np.isfinite(depth):
                continue
            x, y = self.pixel_to_vehicle_frame(u, v, depth)
            waypoints.append([float(x), float(y)])
            pixels.append((int(round(u)), int(round(v))))

        return waypoints, pixels

    def _clear_waypoints(self):
        self.waypoints = np.empty((0, 2), dtype=float)
        # self.waypoint_pixels = []

    def _on_camera_image(self, msg):
        """Front camera frame -> lane detection -> vehicle-frame waypoints."""

        self._in_turn = True

        # Missing depth is not a lane failure, so don't count it
        if self._depth_m is None:
            self.cone_detected = False
            self._clear_waypoints()
            return

        image = self._cv_bridge.imgmsg_to_cv2(msg, "bgr8")

        lane_det_results = self._lane_detector.lanes_detection(image)
        if lane_det_results is None:
            self.cone_detected = False
            self.count_no_way += 1
            self._clear_waypoints()
            return
        else:
            count_no_way = 0

        self._in_turn = lane_det_results.get("in_turn", True)
        if self._in_turn:
            self.cone_detected = False
        # lane_det_results = self._right_lane_only_if_straight(lane_det_results)

        desired_lane, frame = self._lane_keeper.lane_keeping(lane_det_results)
        self.lane_fit_pub.publish(self._cv_bridge.cv2_to_imgmsg(frame, encoding="bgr8"))

        waypoints, _ = self.desired_lane_to_waypoints(desired_lane, self._depth_m)
        if not waypoints:
            self._clear_waypoints()
            return

        self.no_lane_frames = 0  # lane is back, reset the counter
        self.waypoints = np.asarray(waypoints, dtype=float)

    def _on_depth_image(self, msg: Image):
        """Depth camera frames; stores clean 2D depth in meters and republishes as 32FC1."""

        if msg.encoding == "16UC1":
            raw = self._cv_bridge.imgmsg_to_cv2(msg, desired_encoding="16UC1")
            depth_m = raw.astype(np.float32) / 1000.0
            depth_m[raw == 0] = np.nan
        elif msg.encoding == "32FC1":
            raw = self._cv_bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
            depth_m = raw.astype(np.float32).copy()
            depth_m[~np.isfinite(depth_m) | (depth_m <= 0.0)] = np.nan
        else:
            self.get_logger().warn(f"Unsupported depth encoding: {msg.encoding}")
            return

        # Clip absurd stereo noise/outliers for waypoint generation
        depth_m[depth_m > 30.0] = np.nan

        self._depth_m = depth_m

        out_msg = self._cv_bridge.cv2_to_imgmsg(depth_m, encoding="32FC1")
        out_msg.header = msg.header
        self.depth_pub.publish(out_msg)

    # def _on_lidar_points(self, msg):
    #     """Callback for 3D LiDAR point cloud data."""
    #     # self.get_logger().info(
    #     #     f"Received PointCloud2 | Frame ID: {msg.header.frame_id}, Points: {len(msg.data)} bytes",
    #     #     throttle_duration_sec=2.0,
    #     # )
    #     self._lidar_msg = msg
    #     if not self._in_turn and False:
    #         self.cone_detected = self.detect_cone(6.0)
    #     else:
    #         self.cone_detected = False

    def dist_3D(self, p1, p2):
        return math.sqrt(
            (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2
        )

    def front2steer(self, f_angle):
        f_angle = max(min(f_angle, 45), -45)
        angle = abs(f_angle)
        steer_angle = -0.1084 * angle**2 + 21.775 * angle
        return round(steer_angle if f_angle >= 0 else -steer_angle, 2)

    def check_joystick_enable(self):
        pygame.event.pump()
        try:
            lb = joystick.get_button(6)
            rb = joystick.get_button(7)
        except pygame.error:
            self.get_logger().warn("Joystick read failed")
            return 2
        if lb and rb:
            # enable
            self.get_logger().warn("Joystick Pressed")
            return 1
        elif lb and not rb:
            # disable
            self.get_logger().warn("Joystick Released")
            return 0
        # others
        return 2

    def detect_cone(self, threshold=5.0):
        # read_points returns a structured array; pull each field by name
        points = point_cloud2.read_points(
            self._lidar_msg,
            field_names=("x", "y", "z"),
            skip_nans=True,
        )
        x = np.asarray(points["x"], dtype=np.float32)
        y = np.asarray(points["y"], dtype=np.float32)
        z = np.asarray(points["z"], dtype=np.float32)

        # Binary mask of points that correlate to a cone
        in_zone = (
            (x < -1)  # in front of car past camera mounts
            & (y > -1.5)  # within lane width
            & (y < 1.5)  # within lane width
            & (z <= self.height_of_cones_threshold - 2.2)  # below cone height
            & (z > -2.0)  # above ground
            & (x**2 + y**2 + z**2 < threshold**2)  # within distance threshold
        )

        cone_point_count = np.count_nonzero(in_zone)

        if cone_point_count > 20:
            self.get_logger().info(
                f"Cone detected with {cone_point_count} points",
                throttle_duration_sec=1.0,
            )
        return cone_point_count > 20

    def publish_target_point(self, x, y):
        pt = PointStamped()
        pt.header.stamp = self.get_clock().now().to_msg()
        # pt.header.frame_id = "map"
        pt.header.frame_id = "base_link"
        pt.point.x = x
        pt.point.y = y
        self.target_point_pub.publish(pt)

    def _on_object_detections(self, msg):
        # Disabled mode leaves the original control path untouched.
        if not self.object_control_enabled:
            return
        try:
            payload = json.loads(msg.data)
        except (ValueError, TypeError):
            payload = {}
        received = time.monotonic()
        source_now = self.get_clock().now().nanoseconds * 1e-9
        previous_stamp = self._object_stop.last_stamp
        self._object_stop.update(payload, received, source_now)
        # Keep the existing helper's acceptance/fault policy. Rejected or
        # repeated messages must not rearm a sign or count as a clear result.
        if self._object_stop.last_stamp == previous_stamp:
            self._stop_sign_clear_since = None
            self._stop_sign_clear_count = 0
            self._stop_sign_last_clear = None
            return

        detections = payload["detections"]
        people = [d for d in detections if d["class_name"] == "person"]
        self._pedestrian_stop.update(
            {**payload, "detections": people}, received, source_now
        )
        signs = [d for d in detections if d["class_name"] == "stop_sign"]
        sign_near = False
        for detection in signs:
            distance = detection.get("depth_z_m")
            if distance is None or isinstance(distance, bool):
                continue
            try:
                distance = float(distance)
            except (TypeError, ValueError, OverflowError):
                continue
            if (
                math.isfinite(distance)
                and 0 < distance <= self._object_stop.stop_distance
            ):
                sign_near = True
        self._stop_sign_near = sign_near
        self._stop_sign_expires = (
            received
            + self._object_stop.timeout
            - (source_now - self._object_stop.last_stamp)
        )

        # Rearm only after new accepted results consistently show no sign.
        # A distant/unknown-distance visible sign still belongs to this encounter.
        if self._stop_sign_state == "served" and not signs:
            if (
                self._stop_sign_last_clear is not None
                and received - self._stop_sign_last_clear
                > min(self._object_stop.timeout, 1.0)
            ):
                self._stop_sign_clear_since = None
                self._stop_sign_clear_count = 0
            if self._stop_sign_clear_since is None:
                self._stop_sign_clear_since = received
            self._stop_sign_clear_count += 1
            self._stop_sign_last_clear = received
            if (
                received - self._stop_sign_clear_since >= 1.0
                and self._stop_sign_clear_count >= 3
            ):
                self._stop_sign_state = "armed"
                self._stop_sign_clear_since = None
                self._stop_sign_clear_count = 0
                self._stop_sign_last_clear = None
                self.get_logger().info("Stop sign rearmed after fresh clear results")
        else:
            self._stop_sign_clear_since = None
            self._stop_sign_clear_count = 0
            self._stop_sign_last_clear = None

    def _stop_sign_should_stop(self, now):
        if (
            self._stop_sign_last_step is not None
            and not 0 <= now - self._stop_sign_last_step <= 1.0
        ):
            self._stop_sign_hold_started = None
            if self._stop_sign_state == "holding":
                self._stop_sign_state = "braking"
        self._stop_sign_last_step = now

        fresh_sign = (
            self._stop_sign_expires is not None and now <= self._stop_sign_expires
        )
        if self._stop_sign_state == "armed" and self._stop_sign_near and fresh_sign:
            self._stop_sign_state = "braking"

        if self._stop_sign_state not in ("braking", "holding"):
            return False
        speed_fresh = (
            self._object_speed_received is not None
            and self._object_speed_mps is not None
            and 0 <= now - self._object_speed_received <= 1.0
        )
        vehicle_stopped = speed_fresh and abs(self._object_speed_mps) < 0.05
        if not vehicle_stopped:
            self._stop_sign_state = "braking"
            self._stop_sign_hold_started = None
            return True
        if self._stop_sign_hold_started is None:
            self._stop_sign_hold_started = now
            self._stop_sign_state = "holding"
        if now - self._stop_sign_hold_started < 3.0:
            return True
        self._stop_sign_state = "served"
        self._stop_sign_hold_started = None
        self._stop_sign_clear_since = None
        self._stop_sign_clear_count = 0
        self._stop_sign_last_clear = None
        return False

    def _apply_object_stop(self):
        # if object control is disabled, do nothing
        if not self.object_control_enabled:
            return False

        now = time.monotonic()

        stop, reason = self._object_stop.check(now)
        person_stopping, person_reason = self._pedestrian_stop.check(now)
        sign_stopping = self._stop_sign_should_stop(now)
        # Preserve existing non-sign STOP reasons; no new perception-fault STOPs.
        other_stopping = stop and reason not in ("person", "stop_sign")
        should_stop = (
            person_stopping or self.cone_detected or sign_stopping or other_stopping
        )
        active_reason = (
            person_reason
            if person_stopping
            else (
                "cone"
                if self.cone_detected
                else (
                    "stop_sign_" + self._stop_sign_state
                    if sign_stopping
                    else reason if other_stopping else "clear"
                )
            )
        )
        if active_reason != self._object_last_reason:
            decision = "STOP" if should_stop else "CLEAR"
            self.get_logger().info(
                f"Object control: {decision}, reason={active_reason}"
            )
            self._object_last_reason = active_reason
        if not should_stop:
            self._object_brake_started = None
            return False

        # mark the time the brakes started
        if self._object_brake_started is None:
            self._object_brake_started = now

        self.pid_speed.reset()
        self.kick_start_active = False
        self.accel_cmd.command = 0.0
        self.accel_pub.publish(self.accel_cmd)
        automatic = self.object_stop_brake * min(
            1.0,
            (now - self._object_brake_started) / max(0.01, self.object_brake_ramp_sec),
        )
        self.brake_cmd.command = max(automatic, max(0.0, min(self.brake_value, 0.8)))
        self.brake_pub.publish(self.brake_cmd)
        self.steer_pub.publish(self.steer_cmd)
        self.global_cmd.enable = True
        self.global_pub.publish(self.global_cmd)
        return True

    def control_loop(self):
        joy_enable = self.check_joystick_enable()

        if joy_enable == 1 and not self.pacmod_enable:
            # joystick enable when vehicle disabled
            self.global_cmd.enable = True
            self.global_cmd.clear_override = True
            self.global_pub.publish(self.global_cmd)

            self.brake_cmd.command = 0.0
            self.brake_pub.publish(self.brake_cmd)

            self.accel_cmd.command = 0.0
            self.accel_pub.publish(self.accel_cmd)

            self.turn_cmd.command = 3
            self.turn_pub.publish(self.turn_cmd)

            self.get_logger().warn(
                "Joystick enabled, Pacmod enabled, forward gear engaged"
            )

        elif joy_enable == 0 and self.pacmod_enable:
            # joystick disable when vehicle enabled
            self.global_cmd.enable = False

            self.turn_cmd.command = 1
            self.turn_pub.publish(self.turn_cmd)

            self.gear_cmd.command = 2
            self.gear_pub.publish(self.gear_cmd)

            self.global_pub.publish(self.global_cmd)
            self.get_logger().warn("Joystick Disabled, Pacmod disabled")

        elif joy_enable != 0 and self.pacmod_enable:

            if self.finished:
                return

            # GPS finish check: arm after leaving the start zone, count a lap
            # each time the car returns near the start, stop after required_laps
            dist_to_start = self.dist_to_start()
            if dist_to_start is not None and not self.left_start_zone:
                if dist_to_start > START_ZONE_RADIUS:
                    self.left_start_zone = True
                    self.get_logger().info(
                        f"Left start zone ({dist_to_start:.2f}m). Lap {self.completed_laps + 1} armed."
                    )

            at_start = (
                self.left_start_zone
                and dist_to_start is not None
                and dist_to_start <= self.stop_dist_threshold
            )

            if at_start and not self.is_stopping:
                self.completed_laps += 1
                self.left_start_zone = (
                    False  # re-arm only after leaving the start zone again
                )
                self.get_logger().info(
                    f"Completed lap {self.completed_laps}/{self.required_laps}."
                )
                if self.completed_laps >= self.required_laps:
                    self.is_stopping = True
                    self.stop_start_time = self.get_clock().now().nanoseconds * 1e-9
                    self.pid_speed.reset()
                    self.get_logger().warn(
                        f"Completed {self.required_laps} laps. Initiating smooth braking sequence..."
                    )

            # Braking sequence runs only once the final lap is done
            if self.is_stopping:
                now_sec = self.get_clock().now().nanoseconds * 1e-9

                # Elapsed time since stopping triggered
                elapsed = now_sec - self.stop_start_time

                # 1. Zero accelerator command
                self.accel_cmd.command = 0.0
                self.accel_pub.publish(self.accel_cmd)

                # 2. Smoothly ramp brake from 0.0 to max over ramp_duration
                brake_target = min(
                    self.max_stop_brake,
                    self.max_stop_brake * (elapsed / self.ramp_duration),
                )
                self.brake_cmd.command = brake_target
                self.brake_pub.publish(self.brake_cmd)

                # 3. Center steering wheel during stop
                self.steer_cmd.angular_position = 0.0
                self.steer_pub.publish(self.steer_cmd)

                # 4. Keep FORWARD while moving, shift to NEUTRAL once stopped
                if self.speed < 0.05:  # Vehicle is fully stopped
                    self.gear_cmd.command = 2  # NEUTRAL
                    self.get_logger().warn(
                        "Vehicle completely stopped. Gear shifted to NEUTRAL. Finishing program."
                    )
                    self.is_stopping = False
                    self.finished = True
                else:
                    self.gear_cmd.command = 3  # Keep FORWARD until stopped
                    self.get_logger().info(
                        f"Decelerating... Speed: {self.speed:.2f} m/s, Brake: {brake_target:.2f}",
                        throttle_duration_sec=0.5,
                    )

                self.gear_pub.publish(self.gear_cmd)

                # Maintain PACMod enable so brake pressure remains active
                self.global_cmd.enable = True
                self.global_pub.publish(self.global_cmd)

                return

            if self._in_turn:
                self.desired_speed = 1.3
            else:
                self.desired_speed = 1.3

            if self._apply_object_stop():
                return

            # Shift to FORWARD if not already in drive (driver presses brake above 50%)
            if self.current_gear != 3:
                self.get_logger().info(
                    f"Attempting to shift to FORWARD. Current brake: {self.current_brake:.2f}. Press brake above 50% to proceed."
                )
                if self.current_brake > 0.50:
                    self.gear_cmd.command = 3  # FORWARD
                    self.gear_pub.publish(self.gear_cmd)

            # No lane this cycle: hold the last steering angle and slow to NO_LANE_SPEED
            waypoints = self.waypoints
            # if waypoints.shape[0] == 0:
            #     count_no_way += 1
            if waypoints.shape[0] == 0:  # and self.count_no_way > 10:
                self.get_logger().warn(
                    "No lane waypoints this cycle, holding course and slowing",
                    throttle_duration_sec=1.0,
                )

                # Republish the last steering command to maintain course
                # TODO
                # steering_wheel_angle = self.front2steer(math.degrees(45.0))
                # self.steer_cmd.angular_position = math.radians(steering_wheel_angle)
                # self.steer_cmd.angular_position = math.radians(self.steer_cmd.angular_position +0.25)

                self.steer_pub.publish(self.steer_cmd)

                # Hold a reduced target speed (never zero) through the speed PID
                now = self.get_clock().now().nanoseconds * 1e-9
                speed_error = NO_LANE_SPEED - self.speed
                if abs(speed_error) < 0.05:
                    speed_error = 0.0
                throttle_cmd = self.pid_speed.get_control(now, speed_error)
                throttle_cmd = max(0.0, min(throttle_cmd, self.max_accel))

                self.accel_cmd.command = throttle_cmd
                self.accel_pub.publish(self.accel_cmd)
                self.brake_cmd.command = max(0.0, min(self.brake_value, 0.8))
                self.brake_pub.publish(self.brake_cmd)
                self.global_cmd.enable = True
                self.global_pub.publish(self.global_cmd)
                return

            # Pure pursuit in vehicle frame: the car is at the origin with yaw 0,
            # so waypoints (x forward, y left, near to far) are used directly.
            path_x = waypoints[:, 0]
            path_y = waypoints[:, 1]
            wp_size = len(path_x)
            dists = np.hypot(path_x, path_y)

            self.goal = int(np.argmin(dists))
            ld = self.look_ahead + max(0.0, self.speed - 2.5) * 2
            found = False
            for i in range(self.goal, wp_size):
                if dists[i] > ld:
                    self.goal = i
                    found = True
                    break

            if not found and wp_size > 0:
                self.goal = wp_size - 1

            target_x = float(path_x[self.goal])
            target_y = float(path_y[self.goal])
            self.publish_target_point(target_x, target_y)
            # alpha = math.atan2(target_y - curr_y, target_x - curr_x) - curr_yaw
            alpha = math.atan2(target_y, target_x)
            curvature = 0.0 if self.speed < 0.2 else 2.0 * math.sin(alpha) / ld
            steering_angle = math.atan(self.wheelbase * curvature)
            steering_wheel_angle = self.front2steer(math.degrees(steering_angle))

            self.steer_cmd.angular_position = math.radians(steering_wheel_angle)
            # self.get_logger().info(f"{self.steer_cmd.angular_position}")
            self.steer_pub.publish(self.steer_cmd)

            # Steering error: commanded vs. measured steering-wheel angle, in degrees
            steer_error_deg = abs(
                steering_wheel_angle - math.degrees(self.current_steer_rad)
            )
            # TODO
            # Hysteresis: brake turns on above the on threshold and releases
            # only after the error falls below the lower off threshold
            if self.steer_brake_active:
                if steer_error_deg < self.steer_brake_off_deg:
                    self.steer_brake_active = False
            elif steer_error_deg > self.steer_brake_on_deg:
                self.steer_brake_active = True

            if self.steer_brake_active:
                # Return early so nothing below overwrites the brake or throttle command
                self.get_logger().info(
                    f"Steering error {steer_error_deg:.1f} deg, braking",
                    throttle_duration_sec=0.5,
                )
                self.pid_speed.reset()
                self.kick_start_active = False
                self.accel_cmd.command = 0.0
                self.accel_pub.publish(self.accel_cmd)
                self.brake_cmd.command = max(
                    self.object_stop_brake,
                    max(0.0, min(self.brake_value, 0.8)),
                )
                self.brake_pub.publish(self.brake_cmd)
                self.global_cmd.enable = True
                self.global_pub.publish(self.global_cmd)
                return

            # Speed control
            now = self.get_clock().now().nanoseconds * 1e-9
            speed_error = self.desired_speed - self.speed
            if abs(speed_error) < 0.05:
                speed_error = 0.0
            pid_throttle_cmd = self.pid_speed.get_control(now, speed_error)
            pid_throttle_cmd = max(0.0, min(pid_throttle_cmd, self.max_accel))

            if (
                self.vehicle_name == "e2"
                and self.current_gear == 3
                and self.speed < self.kick_start_speed_threshold
            ):
                if not self.kick_start_active:
                    self.kick_start_active = True
                    self.kick_start_end_time = now + self.kick_start_duration
                    self.get_logger().info(
                        f"Kick-start: holding accel={self.kick_start_accel:.2f} for up to "
                        f"{self.kick_start_duration:.1f}s to break static friction"
                    )
                if now < self.kick_start_end_time:
                    self.get_logger().info("Waiting for kick-start to complete")
                    throttle_cmd = self.kick_start_accel
                else:
                    self.kick_start_active = False
                    throttle_cmd = pid_throttle_cmd
            else:
                self.kick_start_active = False
                throttle_cmd = pid_throttle_cmd

            # If a pedestrian or cone is detected, override the throttle command to 0.0 and apply brakes
            if self._apply_object_stop():
                self.get_logger().warn(
                    "Obstacle or stop sign detected! Slowing down.",
                    throttle_duration_sec=1.0,
                )
            else:
                self.accel_cmd.command = throttle_cmd
                self.brake_cmd.command = max(0.0, min(self.brake_value, 0.8))

            self.accel_pub.publish(self.accel_cmd)
            self.brake_pub.publish(self.brake_cmd)

            self.global_cmd.enable = True
            self.global_pub.publish(self.global_cmd)
            self.get_logger().info(f"{self.desired_speed}")
            self.get_logger().info(
                f"Target: ({target_x:.2f}, {target_y:.2f}), Speed: {self.speed:.2f}, "
                f"Throttle: {throttle_cmd:.2f}, Steering: {steering_wheel_angle:.2f}"
            )

    def destroy_node(self):
        self.timer.cancel()
        self.destroy_timer(self.timer)

        self.get_logger().info("Publishing final disable command...")
        self.global_cmd.enable = False

        # Publish multiple times to give the DDS discovery/transport layer a chance
        for _ in range(3):
            self.global_pub.publish(self.global_cmd)
            # Give the network stack a tiny window to flush the queue out
            rclpy.spin_once(self, timeout_sec=0.05)

        self.get_logger().info("Destroying PurePursuit node")
        super().destroy_node()


def main(args=None):

    rclpy.init(args=args, signal_handler_options=rclpy.SignalHandlerOptions.NO)
    pure_pursuit = PurePursuit()

    try:
        while rclpy.ok() and not pure_pursuit.finished:
            rclpy.spin_once(pure_pursuit, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        # Call destroy_node before rclpy.shutdown() while context is still alive
        pure_pursuit.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
