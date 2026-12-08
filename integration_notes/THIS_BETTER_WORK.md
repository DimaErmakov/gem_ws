GEM SETUP — TUESDAY

Start parked with PACMod disabled. Skip drivers/sensors already running.
Keep Terminal 3 running throughout. Use only one detector and one controller.
The model/venv paths below are on the GEM, not the USB.

First check on the GEM:
ls -lh /home/gem/gem-transfer-v2/checkpoint_best_total.pth
ls -l ~/gem_ws_gem_or_death/gem-stop-sign-transfer/.venv/bin/python

If either is missing, fix that before continuing. A new USB can hold this README
and a backup checkpoint; no old USB script is required for these commands.

TERMINAL 1 — Vehicle drivers
Starts PACMod and robot frames. Leave running.

source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
export VEHICLE_NAME=e4
ros2 launch basic_launch dbw_only.launch.py

TERMINAL 2 — Sensors
Starts the cameras and other sensors. Wait for Camera ready! Leave running.

source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
export VEHICLE_NAME=e4
ros2 launch basic_launch sensor_init.launch.py vehicle_name:=e4

TERMINAL 3 — Detector — KEEP RUNNING
Runs the actual person/stop-sign model. Wait for Report-only detector started.
If it returns to the shell prompt, read the error. The depth flag assumes the
camera driver already provides verified RGB-aligned depth.

source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
CUDA_VISIBLE_DEVICES="" ~/gem_ws_gem_or_death/gem-stop-sign-transfer/.venv/bin/python -c \
 'from gem_gnss_control.object_detector import main; main()' --ros-args \
 -p checkpoint:=/home/gem/gem-transfer-v2/checkpoint_best_total.pth \
 -p depth_aligned_to_rgb:=true \
 -p confidence:=0.6 \
 -p person_confidence:=0.6 \
 -p person_torso_depth_fallback:=false

TERMINAL 4 — Detection messages
Shows new classes, scores, distances and errors. It does not run the model.

source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
ros2 topic echo /gem/objects/detections

Look for changing source_stamp, status: ok, depth_status: available, and sensible
depth_z_m. Null means unknown depth. Stale/error is not a valid clear scene.

TERMINAL 5 — Image viewer
Select /gem/objects/annotated for boxes or /oak/rgb/image_raw for raw images.

source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
ros2 run rqt_image_view rqt_image_view

TERMINAL 6 — Detector check
Checks the live detector. Repeat after pure pursuit starts.

source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
ros2 node info /gem_object_detector
timeout 8 ros2 topic echo /gem/objects/detections std_msgs/msg/String --once

TERMINAL 7 — Team controller
Use the team's working launch if different. Keep PACMod disabled initially.
This launch does not automatically start the detector from Terminal 3.

source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
export VEHICLE_NAME=e4
ros2 launch gem_gnss_control pure_pursuit.launch.py

Before moving, confirm NEW frames and detections continue with pure pursuit
running. Use the team's supervised procedure for moving tests.

TERMINAL 8 — Settings and brake monitor
Checks object control is enabled and reads the team's actual settings.
If the controller has a different name, find it with ros2 node list.

source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
ros2 param get /pure_pursuit object_control_enabled
ros2 param get /pure_pursuit object_stop_distance_m
ros2 param get /pure_pursuit object_stop_brake
ros2 param get /pure_pursuit object_result_timeout_sec
ros2 param get /pure_pursuit desired_speed
ros2 topic echo /pacmod/brake_cmd

Object control must be True. If False, correct the team's launch/YAML and restart.
To watch throttle instead, Ctrl+C in this monitor only, then:
ros2 topic echo /pacmod/accel_cmd

Brake output may stay zero with PACMod disabled. A command is not a physical stop.

CODE CHANGES
Keep the camera update as a backup. First verify the detector runs continuously.
Keep person_clear_pending commented for the current first-fresh-clear release.
Restore invalid/missing/stale-data STOP handling before moving tests; if it
reports an error, diagnose that error rather than ignore old observations.
The uploaded helper does not implement a three-second stop-sign hold.

Build only after code changes, with detector/controller stopped:
cd ~/gem_ws_gem_or_death
source /opt/ros/humble/setup.bash
source install/setup.bash
colcon build --packages-select gem_gnss_control --symlink-install

Then source the workspace again and restart the affected nodes.
Confidence 0.6 matches the uploaded code; it is not a validated optimum.
The effective person cutoff is max(confidence, person_confidence).
