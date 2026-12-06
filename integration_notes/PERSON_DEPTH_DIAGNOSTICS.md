# Person detections with missing depth

Observed on December 3: the decision preview printed `person, None` and
`STOP, reason = invalid_or_unavailable_perception` after a stop-sign run.
The operator reported no nearby person and buildings in the camera view.
A false person detection is possible; the screenshot alone cannot establish
whether this was a false positive, a distant person, or missing stereo depth.

The existing sampler already excludes depth outside 0.2–30 metres. `None`
means no accepted measurement; it does not mean the object is beyond 30 metres.

## Changes

- Report per-object sample rejection reasons and valid/above-limit/below-limit
  pixel fractions. Include missing-depth reasons in the annotated image.
- Add `person_confidence` (default 0.3), independent of stop-sign confidence.
  Rejected person candidates and their scores/boxes remain visible in JSON.
  The effective person threshold is the greater of this value and `confidence`.
- Add an optional upper-centre person depth sample. It defaults to **off** and
  never replaces an already valid central measurement. It samples inside the
  bounding box, but could still measure background and requires validation.
- Report `person_depth_unavailable` or `stop_sign_depth_unavailable` when an
  accepted detection has no depth. These cases still request STOP.

Default confidence, valid-distance limits and normal central sampling are
unchanged. This patch does not change pure pursuit, braking strength, speed,
driver launches, model weights, or sign-only stop/release behavior. It does not
claim to eliminate the reported false detection without scene data.

The Monday candidate adds pedestrian-only release confirmation: after an
accepted near person or a person with unavailable depth, require at least three
fresh clear messages spanning at least one second before releasing that hold.
A new near/unknown person or an invalid message resets the sequence. Missing
messages cannot finish it. An empty scene without a prior person still clears
immediately, and a present stop sign still requests STOP independently. The
one-second/three-message settings are provisional software defaults, not a
validated claim that an occluded person has left the road. See MONDAY_TEST.md.

## Review on a laptop first

From the repository root, with NumPy installed:

```bash
python3 src/vehicle_drivers/gem_gnss_control/test/test_person_depth_diagnostics.py
python3 src/vehicle_drivers/gem_gnss_control/test/test_person_release.py
git diff --check
```

These are offline software checks. They do not validate camera accuracy,
RF-DETR performance or physical vehicle braking. The reviewed base already has
two failing permanent-latch tests in `test_object_stop.py`; they disagree with
its existing release behavior. Pedestrian confirmation does not introduce a
permanent latch, and sign-only release behavior remains as in the reviewed base.

## Next parked camera check

Keep the team's working sensor launch and Python environment. Replace only
these detector/helper changes in the current repository; do not overwrite the
workspace with an older USB copy. Rebuild only `gem_gnss_control` if required by
the existing installation, then source that workspace in the detector terminal.
Stop the previous detector before starting another copy.

Run the team's existing report-only detector command with its working checkpoint
and verified camera/depth arguments. New arguments can be appended after
`--ros-args`:

```text
-p person_confidence:=0.3
-p person_torso_depth_fallback:=false
```

Observe the existing topics in separate sourced terminals:

```bash
ros2 topic echo /gem/objects/detections
ros2 run rqt_image_view rqt_image_view
```

Select `/gem/objects/annotated` in the viewer. Save the frame and JSON when a
building is labelled person: inspect `confidence`, `xyxy`, `depth_sample_status`
and the pixel fractions. Test real pedestrians while the vehicle remains parked.

If false candidates have consistently lower confidence than real pedestrians,
trial a higher `person_confidence` on recorded scenes or in report-only parked
checks. There is no validated replacement value in this patch. Raising it can
miss real pedestrians; do not select it solely because it removes a false STOP.
Stop-sign confidence remains controlled by the original `confidence` parameter.

If a real, measured nearby person has missing central depth, an additional
report-only parked trial may set `person_torso_depth_fallback:=true`. Compare
`depth_sample_region`, `depth_fallback_from` and `depth_z_m` against measured
camera-to-person distances and background. Leave it off if unvalidated.

Do not substitute 30 metres for missing depth or turn unknown distance into CLEAR.
Do not use a person as a moving-vehicle test obstacle.

## Separate controller observations for Dimitry

In the reviewed base commit, `object_result_timeout_sec=3.0` is a freshness
timeout, not an explicit three-second stopped timer. The operator reported a
three-second stop on the car; preserve that working controller version and
compare it with this repository before changing hold/resume logic.

Also, `_apply_object_stop` currently calculates an `automatic` ramp but assigns
`self.max_stop_brake` to the brake command. Thus `object_stop_brake` alone does
not determine the applied stop brake in this version. These controller concerns
are intentionally unchanged by this detector patch.
