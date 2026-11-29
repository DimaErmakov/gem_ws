# Controller connection: development only

The detector now has an optional subscriber in pure_pursuit.py. This is a
conservative stop latch, not a completed autonomous stop-sign/yield planner.
Default object_control_enabled=false preserves the existing vehicle command path.
RF-DETR remains in its separate process. Existing launch files are unchanged.

When explicitly enabled, a person OR sign within the configured camera optical-axis
stop distance latches a stop. It considers the entire image, including roadside
people/signs; it does not determine lane relevance. Missing, stale, invalid,
out-of-order results or unavailable depth also latch a stop. A stop zeros throttle,
resets speed PID/kick-start, holds the previous steering command and ramps the
configured brake over the team's existing ramp duration, retaining stronger manual
braking. The check runs before either lane-following or no-lane throttle control.
Existing joystick/PACMod enable/disable handling remains before this check.
No automatic resume, sign rearm, corridor filtering or approach-speed planner is
implemented. Operator takeover and restarting the controller are required to reset.
The latch does not set finished or shift gear. The existing GPS finish behavior
retains priority. Its brake sequence is unchanged.

Do not enable object control until a supervised stationary test establishes actual
camera topic/units/registration, source clock consistency, intrinsics/extrinsics,
valid object depth, latency, brake command behavior and an appropriate stopping
distance. Distance is camera Z, NOT bumper distance. Neither this code nor this
model has been validated for driving safety. Small/occluded objects may be missed.

## Prepare before the two-hour session

- Have the reviewed branch/code and v2 checkpoint on local disk and USB backup.
- Coordinate with Dimitry which workspace and Python environment to use. Ask him
  to confirm camera driver startup and availability of rfdetr==1.12.1 there before
  the booking if he has access. Preserve his working environment.
- START_HERE.md has the detector build/run steps. The Windows environment freeze
  is a record only. Do not install it on Ubuntu.
- Do not merge new changes over uncommitted work on the GEM.

## GEM session order

1. With the vehicle stationary and autonomy disengaged, run git status and confirm
   workspace and branch with the team. Copy gem-transfer-v2 to local disk.
2. Source ROS Humble and the agreed environment. Check imports before building:

   python -c "import rclpy, cv_bridge, numpy, torch, rfdetr, cv2; print(numpy.__version__); print('Imports OK')"

   This checks imports only, not image conversion/model compatibility. Stop here
   if it fails; do not replace system Python/NumPy to improvise a fix.
3. Build only gem_gnss_control and source install/setup.bash as in START_HERE.md.
4. Run only camera driver + detector first. Confirm class names, annotated image,
   source timestamps, results rate and actual inference latency. No pure pursuit
   is required for this test. Defaults leave depth estimates disabled.
5. Verify depth registration and encoding/scales, then enable depth estimates in
   the detector. Check real measured target distances, including invalid pixels.
6. Only after team review, test controller with vehicle actuation inhibited using
   the team's bench procedure. Start detector first and verify valid fresh output
   BEFORE starting an object-enabled controller; otherwise startup latches a stop.
   The controller startup parameters must include all of:

   object_control_enabled:=true
   object_depth_verified:=true
   object_stop_distance_m:=<measured/calculated threshold>
   object_stop_brake:=<tested PACMod brake command in (0,.8]>
   object_result_timeout_sec:=<validated end-to-end freshness limit>

   These are parameter names, not a command to paste. Use the team's actual
   controller launch/configuration method; ROS launch does not automatically forward
   arbitrary parameters to a node. Defaults distance/brake are zero and enabling
   without setting them fails startup. No driving values are prescribed here.
7. Verify zero throttle/latching for a nearby person/sign, lost depth, stale frames,
   killed detector, and retained manual disable/brake. Restart to reset between
   cases. Do not enable moving tests until the team approves bench results.

If setup or depth verification consumes the session, preserve the existing driving
configuration and collect camera/depth recordings for offline diagnosis. A useful
stationary detector evaluation is a valid first session outcome.

## Validation performed during preparation

Four ROS-independent latch tests cover near/far objects, timeout, startup,
invalid depth, source timestamps, duplicate output and no automatic release.
Python compilation and git whitespace checks pass. ROS runtime, real checkpoint
loading and vehicle actuation were NOT tested. Existing lane/control code has
hardware imports and cannot be exercised in this environment.
