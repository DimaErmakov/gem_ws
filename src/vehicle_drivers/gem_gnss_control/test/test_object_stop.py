"""Run without ROS: python -m unittest discover -s test -p test_object_stop.py."""
import unittest
from gem_gnss_control.object_stop import ObjectStop


def result(stamp=100, detections=None):
    return dict(status='ok', depth_status='available',
                source_stamp=dict(sec=stamp, nanosec=0),
                detections=[] if detections is None else detections)


class StopTests(unittest.TestCase):
    def test_clear_then_timeout_latches(self):
        stop = ObjectStop(8)
        stop.update(result(), 10, 100.1)
        self.assertFalse(stop.check(10.1)[0])
        self.assertTrue(stop.check(11.1)[0])
        stop.update(result(102), 12, 102.1)
        self.assertTrue(stop.check(12.1)[0])

    def test_person_and_sign_latch_without_auto_release(self):
        for name in ('person', 'stop_sign'):
            stop = ObjectStop(8)
            stop.update(result(detections=[dict(class_name=name, depth_z_m=5)]), 10, 100.1)
            self.assertTrue(stop.check(10)[0])
            stop.update(result(101), 11, 101.1)
            self.assertTrue(stop.check(11)[0])

    def test_missing_depth_stale_future_and_duplicate_fail_closed(self):
        samples = [result(90), result(110), {},
                   result(detections=[dict(class_name='person', depth_z_m=None)])]
        for payload in samples:
            stop = ObjectStop(8)
            stop.update(payload, 10, 100.1)
            self.assertTrue(stop.check(10)[0])
        stop = ObjectStop(8)
        stop.update(result(), 10, 100.1)
        stop.update(result(), 10.1, 100.2)
        self.assertTrue(stop.check(10.1)[0])

    def test_far_object_and_startup(self):
        stop = ObjectStop(8)
        stop.update(result(detections=[dict(class_name='person', depth_z_m=12)]), 10, 100.1)
        self.assertFalse(stop.check(10)[0])
        self.assertTrue(ObjectStop(8).check(0)[0])


if __name__ == '__main__':
    unittest.main()
