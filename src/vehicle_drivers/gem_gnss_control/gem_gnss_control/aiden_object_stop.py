import math


class ObjectStop:
    def __init__(self, stop_distance, timeout=1.0, clear_sec=1.0):
        if (
            isinstance(clear_sec, bool)
            or not isinstance(clear_sec, (int, float))
            or not math.isfinite(clear_sec)
            or clear_sec < 0
        ):
            raise ValueError("clear_sec must be finite and nonnegative")

        self.stop_distance = stop_distance
        self.timeout = timeout
        self.clear_sec = clear_sec
        self.last_received = None
        self.last_stamp = None
        self.clear_since = None
        self.reason = "waiting_for_detector"
        self.latched = False

    def update(self, payload, received, source_now):
        try:
            if not isinstance(payload, dict):
                raise ValueError("invalid payload")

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
            if payload["status"] != "ok":
                raise ValueError("detector unavailable")

            detections = payload["detections"]
            if not isinstance(detections, list):
                raise ValueError("invalid detections")

            stop_reason = None
            for detection in detections:
                name = detection["class_name"]
                if name not in ("person", "stop_sign"):
                    continue

                distance = detection.get("depth_z_m")
                if distance is None or isinstance(distance, bool):
                    continue
                try:
                    distance = float(distance)
                except (TypeError, ValueError, OverflowError):
                    continue
                if not math.isfinite(distance) or distance <= 0:
                    continue
                if distance <= self.stop_distance:
                    stop_reason = name

            if stop_reason is not None:
                self.latched = True
                self.reason = stop_reason
                self.clear_since = None
            elif self.latched:
                if (
                    self.clear_since is None
                    or (
                        self.last_received is not None
                        and received - self.last_received > self.timeout
                    )
                ):
                    self.clear_since = received
            else:
                self.reason = "clear"

            self.last_received = received
            self.last_stamp = source
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            print(f"object_stop: rejected detector message: {exc}")

    def check(self, now):
        if not self.latched:
            return False, self.reason

        if self.clear_since is None:
            return True, self.reason

        clear_duration = now - self.clear_since
        fresh_clear = (
            self.last_received is not None
            and now - self.last_received <= self.timeout
        )
        if clear_duration >= self.clear_sec and fresh_clear:
            self.latched = False
            self.clear_since = None
            self.reason = "clear"
            return False, self.reason

        return True, self.reason
