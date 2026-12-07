# GEM stop-sign and pedestrian test

Apply the reviewed changes and build before starting. Keep the GEM parked with
PACMod disabled for the first checks. Leave long-running terminals open.
Skip drivers, sensors or detector launches that are already running.
Have Dimitry confirm that the working stop-sign changes are preserved.

Build once after updating the code, with affected nodes stopped:

```bash
cd ~/gem_ws_gem_or_death
source /opt/ros/humble/setup.bash
source install/setup.bash
colcon build --packages-select gem_gnss_control --symlink-install
```

## Terminal 1 — Vehicle drivers

Starts PACMod and robot frames.

```bash
source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
export VEHICLE_NAME=e4
ros2 launch basic_launch dbw_only.launch.py
```

## Terminal 2 — Sensors

Starts the sensors, including OAK RGB/depth. Wait for `Camera ready!`.

```bash
source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
export VEHICLE_NAME=e4
ros2 launch basic_launch sensor_init.launch.py vehicle_name:=e4
```

## Terminal 3 — Person and stop-sign detector

Reports detections; does not command the car. Uses the existing venv and model.
The depth-alignment argument assumes the team's RGB/depth alignment is verified.

```bash
source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
CUDA_VISIBLE_DEVICES="" ~/gem_ws_gem_or_death/gem-stop-sign-transfer/.venv/bin/python -c \
  'from gem_gnss_control.object_detector import main; main()' --ros-args \
  -p checkpoint:=/home/gem/gem-transfer-v2/checkpoint_best_total.pth \
  -p depth_aligned_to_rgb:=true \
  -p person_confidence:=0.6 \
  -p person_torso_depth_fallback:=false
```

`0.3` is the current person threshold, not a tuned fix. Compare the empty
background with real pedestrians while parked. To try another threshold, change
only `person_confidence`, then restart this detector. Keep a value only if it
rejects the false background detections without losing the real person cases.

## Terminal 4 — Detection details

Shows class, confidence, distance and any rejected person candidates.

```bash
source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
ros2 topic echo /gem/objects/detections
```

## Terminal 5 — Camera viewer

Shows where the model draws its boxes. Select `/gem/objects/annotated`.

```bash
source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
ros2 run rqt_image_view rqt_image_view
```

## Terminal 6 — Preview STOP/CLEAR

Checks decisions without sending vehicle commands. Enter the team's trigger
distance in metres. Use a tape measure to check the reported distances.

```bash
python3 /media/gem/USB20FD/GEM_STOP_USB/GEM_STOP_TEST.py 4
```

Check: empty scene = CLEAR; nearby person = STOP. After the person clears,
expect `person_clear_pending`, then CLEAR after at least three fresh clear
results spanning one second. Missing depth or stale messages still request STOP.
The preview's timeout can differ from the controller's.

## Terminal 7 — Team controller

Starts driving control, joystick and visualization. Start only after the parked
checks pass, with the previous controller stopped. Use Dimitry's working launch
if it differs from the reviewed command below; keep the tested speed/brake settings.

```bash
source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
export VEHICLE_NAME=e4
ros2 launch gem_gnss_control pure_pursuit.launch.py
```

Recheck the working stop-sign stop/hold/resume. A person must keep STOP while
nearby; one missed detection must not release it. Use the team's supervised
vehicle procedure and keep people out of the moving car's path.

## Terminal 8 — Settings and brake monitor

Prints the active object settings/subscription, then watches brake commands.

```bash
source /opt/ros/humble/setup.bash
source ~/gem_ws_gem_or_death/install/setup.bash
python3 /media/gem/USB20FD/GEM_STOP_USB/GEM_STOP_TEST.py 7
ros2 topic echo /pacmod/brake_cmd
```

To watch throttle instead, press Ctrl+C in this monitor only, then run:

```bash
ros2 topic echo /pacmod/accel_cmd
```

A printed STOP or brake command does not prove a physical stop. Unknown distance
is not proof that an object is far away. If the background still triggers false
person detections, finish the parked filtering check before moving tests.
