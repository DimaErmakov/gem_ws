# GEM v2 detector: first camera check

This adds a separately runnable, report-only detector to gem_gnss_control.
It does not change pure_pursuit.py or publish PACMod commands. You can run it
without starting pure pursuit. Base: DimaErmakov/gem_ws commit 18b2543.

## Before returning to the GEM

Keep gem-transfer-v2 (including checkpoint_best_total.pth) on your USB.
Copy the files from this package into the corresponding paths in your current
GEM workspace, after saving local changes and pulling the team's latest code.
Merge setup.py/package.xml changes if those files have changed; do not blindly
replace newer versions. integration.patch contains the precise additions.

## On the GEM

Use a Python 3.10 environment that can import ROS2 Humble, cv_bridge, torch,
rfdetr, PIL, cv2 and numpy. The checkpoint was trained using rfdetr 1.12.1;
start with that version. Do not install the Windows pip-freeze file on Ubuntu.
Do not replace the existing working ROS Python environment. If an isolated
venv is needed, create it with --system-site-packages and first check that
cv_bridge and numpy work together. CPU inference is the initial configuration;
GPU compatibility has not been established on the GEM.

From your workspace, with ROS and the chosen Python environment sourced:

```bash
colcon build --packages-select gem_gnss_control --symlink-install
source install/setup.bash
ros2 run gem_gnss_control object_detector --ros-args \
  -p checkpoint:=/home/gem/gem-transfer-v2/checkpoint_best_total.pth \
  -p device:=cpu
```

Adjust the checkpoint path to where you actually copied it. Make sure the
colcon executable's Python environment can import the detector dependencies.
The OAK camera driver must already be running. Start with the vehicle stationary.

View /gem/objects/annotated in rqt_image_view and inspect:

```bash
ros2 topic echo /gem/objects/detections
ros2 topic list -t
ros2 topic info /oak/rgb/image_raw --verbose
ros2 topic info /oak/stereo/image_raw --verbose
ros2 topic hz /gem/objects/annotated
```

Check detections for standing, bending, distant and partly hidden people,
stop signs and empty backgrounds. Record misses and false detections.
The confidence parameter defaults to 0.3 for review; it is not a validated
control threshold. An empty result does not prove that the scene is clear.

## Depth verification (required before enabling estimates)

Depth is disabled by default: depth_status=alignment_unverified, depth_z_m=null.
Confirm the actual topic, encoding and units from the driver/configuration.
Defaults: 16UC1 is millimetres (scale .001), 32FC1 is metres (scale 1).
Both scales can be overridden. Confirm depth is registered to the RGB camera,
including image geometry and timestamps, using real foreground/background edges.
Same image dimensions alone do not establish registration. Configure registration
in the camera driver if necessary; this node does not register stereo depth.

Only after verification, restart with the confirmed depth topic and:

```bash
-p depth_aligned_to_rgb:=true -p depth_topic:=/oak/stereo/image_raw
```

Append these arguments to the ros2 run command. The node requires matching image
dimensions and source timestamps within .1 seconds. It reports null if unavailable.
It takes the median valid depth in the central part of each bounding box; this can
still measure background, particularly for small or occluded people. Verify against
measured targets. depth_z_m is optical-axis depth from the camera, not bumper distance.

## Limits and next work

Only syntax and isolated depth-helper checks were run during preparation. ROS,
RF-DETR loading, Python/NumPy compatibility, live timing, registration and camera
operation must be tested on the GEM. Processing age measures time since local
receipt, not sensor-to-result latency. Consumers must check source timestamps,
status and time since last result; no messages must never mean clear road.

After this stationary check, review actual detections and timing before designing
controller integration: obstacle position relative to the driving corridor,
stop-sign approach/hold/rearm, pedestrian yielding, stale/missing perception and
operator override. Current v2 pedestrian recall on the development test is .3864;
this model is not established as a reliable sole input for autonomous braking.
