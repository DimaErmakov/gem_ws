import math


class ObjectStop:
    def __init__(
        self, stop_distance, timeout=1.0, person_clear_sec=1.0, person_clear_frames=3
    ):
        if (
            isinstance(person_clear_sec, bool)
            or not isinstance(person_clear_sec, (int, float))
            or not math.isfinite(person_clear_sec)
            or person_clear_sec < 0
        ):
            raise ValueError("person_clear_sec must be finite and nonnegative")
        if (
            isinstance(person_clear_frames, bool)
            or not isinstance(person_clear_frames, int)
            or person_clear_frames < 1
        ):
            raise ValueError("person_clear_frames must be a positive integer")
        self.stop_distance = stop_distance
        self.timeout = timeout
        self.last_received = None
        self.last_stamp = None
        self.expires = None
        self.reason = "waiting_for_detector"
        self.latched = False
        self.person_clear_sec = person_clear_sec
        self.person_clear_frames = person_clear_frames
        self._person_active = False
        self._reset_person_clear()

    def _reset_person_clear(self):
        self._person_clear_since = None
        self._person_clear_count = 0
        self._person_last_clear = None

    def _hold_person(self):
        self._person_active = True
        self._reset_person_clear()

    def _observe_person_clear(self, received):
        # Require a sequence of fresh clear messages, not merely elapsed time.
        if (
            self._person_last_clear is not None
            and received - self._person_last_clear > min(self.timeout, 1.0)
        ):
            self._reset_person_clear()
        if self._person_clear_since is None:
            self._person_clear_since = received
        self._person_clear_count += 1
        self._person_last_clear = received
        if (
            received - self._person_clear_since >= self.person_clear_sec
            and self._person_clear_count >= self.person_clear_frames
        ):
            self._person_active = False
            self._reset_person_clear()

    def update(self, payload, received, source_now):
        try:
            # check if the message is valid
            if not isinstance(payload, dict):
                raise ValueError("invalid payload")

            # check for errors in the payload
            stamp = payload["source_stamp"]
            source = float(stamp["sec"]) + float(stamp["nanosec"]) * 1e-9
            if (
                not math.isfinite(source)
                or source <= 0
                or not 0 <= source_now - source <= self.timeout
            ):
                raise ValueError("invalid or stale source timestamp")
            if self.last_stamp is not None and source <= self.last_stamp:
                raise ValueError("duplicate or out-of-order result")
            if payload["status"] != "ok" or payload.get("depth_status") != "available":
                raise ValueError("detector or depth unavailable")

            # check for errors in the detections
            detections = payload["detections"]
            if not isinstance(detections, list):
                raise ValueError("invalid detections")

            # determine what was detected
            reason = None
            person_near = False
            for detection in detections:
                if detection["class_name"] not in ("person", "stop_sign"):
                    continue
                distance = detection.get("depth_z_m")
                if distance is None or isinstance(distance, bool):
                    name = detection["class_name"]
                    if name == "person":
                        self._hold_person()
                    self._reset_person_clear()
                    # A more precise STOP reason; never turn unknown distance into CLEAR.
                    self.reason = name + "_depth_unavailable"
                    self.latched = True
                    return
                distance = float(distance)
                if not math.isfinite(distance) or distance <= 0:
                    raise ValueError("invalid distance")
                if distance <= self.stop_distance:
                    reason = detection["class_name"]
                    person_near = person_near or detection["class_name"] == "person"
                    if detection["class_name"] == "person":
                        self._hold_person()
            if not person_near and self._person_active:
                self._observe_person_clear(received)
            # if self._person_active and reason is None:
            #     reason = 'person_clear_pending'
            self.expires = received + self.timeout - (source_now - source)
            self.last_received = received
            self.last_stamp = source
            self.reason = reason or "clear"
            self.latched = reason is not None
        except (KeyError, TypeError, ValueError, OverflowError) as e:
            print(f"object_stop: rejected detector message: {e}")
            self._reset_person_clear()
            # self.reason = 'invalid_or_unavailable_perception'
            # self.latched = True

    def check(self, now):
        if self._person_active and (self.expires is None or now > self.expires):
            self._reset_person_clear()
        # if not self.latched and (self.expires is None or now > self.expires):
        #     self.reason = 'missing_or_stale_perception'
        #     self.latched = True
        return self.latched, self.reason
