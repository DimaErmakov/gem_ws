import math


class ObjectStop:
    def __init__(self, stop_distance, timeout=1.0):
        self.stop_distance = stop_distance
        self.timeout = timeout
        self.last_received = None
        self.last_stamp = None
        self.expires = None
        self.reason = 'waiting_for_detector'
        self.latched = False

    def update(self, payload, received, source_now):
        try:
            # check if the message is valid
            if not isinstance(payload, dict):
                raise ValueError("invalid payload")
            
            # check for errors in the payload
            stamp = payload['source_stamp']
            source = float(stamp['sec']) + float(stamp['nanosec']) * 1e-9
            if not math.isfinite(source) or source <= 0 or not 0 <= source_now - source <= self.timeout:
                raise ValueError('invalid or stale source timestamp')
            if self.last_stamp is not None and source <= self.last_stamp:
                raise ValueError('duplicate or out-of-order result')
            if payload['status'] != 'ok' or payload.get('depth_status') != 'available':
                raise ValueError('detector or depth unavailable')

            # check for errors in the detections
            detections = payload['detections']
            if not isinstance(detections, list):
                raise ValueError('invalid detections')

            # determine what was detected
            reason = None
            for detection in detections:
                if detection['class_name'] not in ('person', 'stop_sign'):
                    continue
                distance = detection.get('depth_z_m')
                if distance is None or isinstance(distance, bool):
                    name = detection['class_name']
                    # A more precise STOP reason; never turn unknown distance into CLEAR.
                    self.reason = name + '_depth_unavailable'
                    self.latched = True
                    return
                distance = float(distance)
                if not math.isfinite(distance) or distance <= 0:
                    raise ValueError('invalid distance')
                if distance <= self.stop_distance:
                    reason = detection['class_name']
            self.expires = received + self.timeout - (source_now - source)
            self.last_received = received
            self.last_stamp = source
            self.reason = reason or 'clear'
            self.latched = reason is not None
        except (KeyError, TypeError, ValueError, OverflowError):
            self.reason = 'invalid_or_unavailable_perception'
            self.latched = True

    def check(self, now):
        if not self.latched and (self.expires is None or now > self.expires):
            self.reason = 'missing_or_stale_perception'
            self.latched = True
        return self.latched, self.reason
