"""Offline pedestrian release checks; no ROS or vehicle commands."""
import importlib.util
from pathlib import Path
import unittest

FILE = Path(__file__).resolve().parents[1] / 'gem_gnss_control/object_stop.py'
SPEC = importlib.util.spec_from_file_location('release_object_stop', FILE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
ObjectStop = MODULE.ObjectStop


class PersonReleaseTests(unittest.TestCase):
    def setUp(self):
        self.stop = ObjectStop(13, 3)
        self.stamp = 100

    def feed(self, now, objects=(), **overrides):
        self.stamp += 1
        payload = dict(status='ok', depth_status='available',
                       source_stamp=dict(sec=self.stamp, nanosec=0),
                       detections=[dict(class_name=name, depth_z_m=depth)
                                   for name, depth in objects])
        payload.update(overrides)
        self.stop.update(payload, now, self.stamp + 0.1)
        return self.stop.check(now)

    def test_empty_scene_without_person_is_immediately_clear(self):
        self.assertEqual(self.feed(10), (False, 'clear'))

    def test_person_does_not_release_on_three_second_timer(self):
        for now in (10, 11, 12, 13, 14, 15):
            self.assertEqual(self.feed(now, [('person', 4)]), (True, 'person'))

    def test_one_missed_detection_still_holds(self):
        self.feed(10, [('person', 4)])
        self.assertEqual(self.feed(10.4), (True, 'person_clear_pending'))

    def test_time_alone_without_enough_frames_does_not_release(self):
        self.feed(10, [('person', 4)])
        self.feed(10.1)
        self.assertTrue(self.feed(11.1)[0])

    def test_enough_fast_frames_without_elapsed_time_do_not_release(self):
        self.feed(10, [('person', 4)])
        for now in (10.1, 10.2, 10.3, 10.4):
            self.assertTrue(self.feed(now)[0])

    def test_three_fresh_clear_frames_over_one_second_release(self):
        self.feed(10, [('person', 4)])
        self.feed(10.2)
        self.feed(10.7)
        self.assertEqual(self.feed(11.2), (False, 'clear'))

    def test_known_far_person_counts_as_no_near_person(self):
        self.feed(10, [('person', 4)])
        self.feed(10.2, [('person', 20)])
        self.feed(10.7, [('person', 20)])
        self.assertEqual(self.feed(11.2, [('person', 20)]), (False, 'clear'))

    def test_person_return_restarts_clear_sequence(self):
        self.feed(10, [('person', 4)])
        self.feed(10.2)
        self.feed(10.7)
        self.feed(10.9, [('person', 4)])
        self.assertTrue(self.feed(11.2)[0])
        self.assertTrue(self.feed(11.7)[0])
        self.assertFalse(self.feed(12.2)[0])

    def test_unknown_person_depth_still_holds_and_resets_clear(self):
        self.feed(10, [('person', 4)])
        self.feed(10.2)
        self.feed(10.7)
        self.assertEqual(self.feed(10.9, [('person', None)]),
                         (True, 'person_depth_unavailable'))
        self.assertTrue(self.feed(11.2)[0])

    def test_sensor_fault_resets_clear_sequence(self):
        for overrides in ({'status': 'error'}, {'depth_status': 'no_depth'}):
            self.setUp()
            self.feed(10, [('person', 4)])
            self.feed(10.2)
            self.feed(10.7)
            self.assertTrue(self.feed(10.9, **overrides)[0])
            self.assertTrue(self.feed(11.2)[0])

    def test_stale_or_duplicate_clear_cannot_release(self):
        self.feed(10, [('person', 4)])
        self.feed(10.2)
        stamp = dict(sec=self.stamp, nanosec=0)
        self.assertTrue(self.feed(10.7, source_stamp=stamp)[0])
        self.assertTrue(self.feed(11.2)[0])

    def test_gap_restarts_clear_even_without_check_calls(self):
        self.feed(10, [('person', 4)])
        self.feed(10.2)
        self.feed(10.7)
        self.assertTrue(self.feed(12.2)[0])

    def test_timeout_check_cannot_finish_clear_sequence(self):
        self.feed(10, [('person', 4)])
        self.feed(10.2)
        self.feed(10.7)
        self.assertTrue(self.stop.check(14)[0])
        self.assertTrue(self.feed(14.1)[0])

    def test_sign_only_release_behavior_is_unchanged(self):
        self.assertEqual(self.feed(10, [('stop_sign', 4)]), (True, 'stop_sign'))
        self.assertEqual(self.feed(10.2), (False, 'clear'))

    def test_person_clear_never_overrides_present_sign(self):
        self.feed(10, [('person', 4)])
        for now in (10.2, 10.7, 11.2):
            self.assertEqual(self.feed(now, [('stop_sign', 4)]), (True, 'stop_sign'))

    def test_unknown_class_is_not_person(self):
        self.assertEqual(self.feed(10, [('unknown', None)]), (False, 'clear'))

    def test_near_person_before_invalid_sign_retains_person_hold(self):
        self.assertTrue(self.feed(10, [('person', 4), ('stop_sign', None)])[0])
        self.assertTrue(self.feed(10.2)[0])

    def test_clear_configuration_is_validated(self):
        for kwargs in ({'person_clear_sec': -1}, {'person_clear_sec': float('nan')},
                       {'person_clear_frames': 0}, {'person_clear_frames': True}):
            with self.assertRaises(ValueError):
                ObjectStop(13, 3, **kwargs)


if __name__ == '__main__':
    unittest.main()
