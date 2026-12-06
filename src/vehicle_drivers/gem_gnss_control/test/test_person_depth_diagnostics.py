"""Offline checks only. Does not import ROS, load a model, or publish commands."""
import importlib.util
import ast
import contextlib
import types
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'gem_gnss_control'

def load(name):
    spec = importlib.util.spec_from_file_location('depth_fix_' + name, ROOT / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

D = load('object_depth')
ObjectStop = load('object_stop').ObjectStop
BOX = [0, 0, 100, 100]

class DepthTests(unittest.TestCase):
    def test_known_central_distance(self):
        frame = np.full((100, 100), 25.)
        frame[25:75, 25:75] = 3.
        self.assertEqual(D.box_depth(frame, BOX), 3.)

    def test_thirty_is_accepted(self):
        self.assertEqual(D.box_depth(np.full((100,100),30.), BOX), 30.)

    def test_above_thirty_not_faked_or_cleared(self):
        r = D.box_depth_details(np.full((100,100),35.), BOX)
        self.assertIsNone(r['depth_z_m'])
        self.assertEqual(r['depth_sample_status'], 'samples_above_maximum')
        self.assertEqual(r['depth_above_max_fraction'], 1.)

    def test_near_rejection_is_not_far(self):
        r = D.box_depth_details(np.full((100,100),.1), BOX)
        self.assertIsNone(r['depth_z_m'])
        self.assertEqual(r['depth_sample_status'], 'samples_below_minimum')

    def test_zeros_have_no_distance(self):
        r = D.box_depth_details(np.zeros((100,100)), BOX)
        self.assertIsNone(r['depth_z_m'])
        self.assertEqual(r['depth_sample_status'], 'no_valid_depth')

    def test_nan_and_infinity_rejected(self):
        for v in (np.nan, np.inf, -np.inf):
            self.assertIsNone(D.box_depth(np.full((100,100),v), BOX))

    def test_insufficient_fraction(self):
        frame = np.zeros((100,100)); frame[25:30,25:75] = 3.
        r = D.box_depth_details(frame, BOX)
        self.assertIsNone(r['depth_z_m'])
        self.assertEqual(r['depth_sample_status'], 'insufficient_valid_depth')

    def test_optional_torso_recovers_without_sampling_outside_box(self):
        frame = np.zeros((100,100)); frame[15:25,30:70] = 4.
        self.assertIsNone(D.box_depth(frame, BOX))
        self.assertIsNone(D.box_depth_details(frame, BOX)['depth_z_m'])
        r = D.box_depth_details(frame, BOX, person_torso_fallback=True)
        self.assertEqual(r['depth_z_m'], 4.)
        self.assertEqual(r['depth_sample_region'], 'person_torso')

    def test_optional_torso_does_not_override_good_center(self):
        frame = np.full((100,100),4.); frame[25:75,25:75] = 3.
        self.assertEqual(D.box_depth_details(frame, BOX, person_torso_fallback=True)['depth_z_m'], 3.)

    def test_empty_and_invalid_boxes(self):
        for box in ([200,200,210,210], [5,5,5,5], [8,8,2,2], [0,0,float('nan'),9], [1,2]):
            self.assertIsNone(D.box_depth(np.ones((100,100)),box))

    def test_does_not_read_neighbour_outside_box(self):
        frame = np.full((100,100),3.); frame[20:80,20:80] = 0.
        self.assertIsNone(D.box_depth_details(frame,[20,20,80,80],person_torso_fallback=True)['depth_z_m'])

    def test_limits_are_validated(self):
        for lo,hi in [(0,30),(30,1),(.2,float('nan'))]:
            with self.assertRaises(ValueError):
                D.box_depth(np.ones((100,100)),BOX,lo,hi)

    def test_depth_image_shape_is_validated(self):
        with self.assertRaises(ValueError):
            D.box_depth(np.ones((5,5,3)), [0,0,5,5])

class StopTests(unittest.TestCase):
    def result(self, distance, name='person', stamp=100, sample_status='available'):
        return dict(status='ok', depth_status='available', source_stamp=dict(sec=stamp,nanosec=0),
                    detections=[dict(class_name=name,depth_z_m=distance,depth_sample_status=sample_status)])

    def check_result(self, payload):
        s=ObjectStop(13,3); s.update(payload,10,100.1); return s.check(10)

    def test_missing_person_depth_still_stops_specific_reason(self):
        self.assertEqual(self.check_result(self.result(None)),(True,'person_depth_unavailable'))

    def test_missing_sign_depth_still_stops(self):
        self.assertEqual(self.check_result(self.result(None,'stop_sign')),(True,'stop_sign_depth_unavailable'))

    def test_above_limit_label_never_authorizes_motion(self):
        self.assertEqual(self.check_result(self.result(None,sample_status='samples_above_maximum')),(True,'person_depth_unavailable'))

    def test_both_known_near_classes_stop(self):
        for name in ('person','stop_sign'):
            self.assertEqual(self.check_result(self.result(5,name)),(True,name))

    def test_known_outside_trigger_remains_clear(self):
        self.assertEqual(self.check_result(self.result(20)),(False,'clear'))

    def test_stale_source_still_stops(self):
        self.assertTrue(self.check_result(self.result(20,stamp=90))[0])

    def test_unavailable_whole_depth_still_stops(self):
        r=self.result(20); r['depth_status']='no_depth'
        self.assertTrue(self.check_result(r)[0])

    def test_missing_messages_still_stop(self):
        self.assertTrue(ObjectStop(13,3).check(10)[0])

    def test_person_recovery_waits_for_repeated_clear(self):
        s=ObjectStop(13,3); s.update(self.result(None),10,100.1)
        self.assertTrue(s.check(10)[0])
        s.update(self.result(20,stamp=101),11,101.1)
        self.assertEqual(s.check(11),(True,'person_clear_pending'))
        s.update(self.result(20,stamp=102),11.5,102.1)
        self.assertTrue(s.check(11.5)[0])
        s.update(self.result(20,stamp=103),12,103.1)
        self.assertEqual(s.check(12),(False,'clear'))

class DetectorFilterTests(unittest.TestCase):
    def run_worker_once(self, threshold, fallback=False):
        # Execute the real worker with fake camera/model/publishers, without ROS.
        tree=ast.parse((ROOT/'object_detector.py').read_text())
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='run_worker')
        cv=types.SimpleNamespace(cvtColor=lambda image,code:image, COLOR_BGR2RGB=1,
            rectangle=lambda *a:None, putText=lambda *a:None, FONT_HERSHEY_SIMPLEX=0)
        ns=dict(time=types.SimpleNamespace(monotonic=lambda:100.), np=np,cv2=cv,
            PILImage=types.SimpleNamespace(fromarray=lambda image:image),box_depth_details=D.box_depth_details)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])), 'worker_under_test','exec'),ns)
        stop=[False]
        prediction=types.SimpleNamespace(xyxy=[[0,0,20,20]]*3,class_id=[0,0,1],confidence=[.59,.60,.40])
        reports=[]
        def report(msg,status,**fields): reports.append((status,fields)); stop[0]=True
        node=types.SimpleNamespace(stop_event=types.SimpleNamespace(is_set=lambda:stop[0]),
            wake=types.SimpleNamespace(wait=lambda timeout:None,clear=lambda:None),
            lock=contextlib.nullcontext(),pending=(types.SimpleNamespace(header=object()),100.),
            params=dict(max_frame_age_sec=1.,confidence=.3,person_confidence=threshold,person_torso_depth_fallback=fallback),
            depth_for=lambda msg,received:(np.full((20,20),4.),'available'),
            bridge=types.SimpleNamespace(imgmsg_to_cv2=lambda *a,**k:np.zeros((20,20,3)),
                cv2_to_imgmsg=lambda *a,**k:types.SimpleNamespace(header=None)),
            model=types.SimpleNamespace(predict=lambda *a,**k:prediction),names=['person','stop_sign'],
            publish_status=report,annotated=types.SimpleNamespace(publish=lambda msg:None),
            get_logger=lambda:types.SimpleNamespace(error=lambda error:None))
        ns['run_worker'](node)
        self.assertEqual(reports[0][0],'ok')
        return reports[0][1]

    def test_person_threshold_does_not_raise_sign_threshold(self):
        fields=self.run_worker_once(.60)
        self.assertEqual([r['class_name'] for r in fields['detections']],['person','stop_sign'])
        self.assertEqual(fields['detections'][0]['confidence'],.60)
        self.assertEqual(len(fields['rejected_person_candidates']),1)
        self.assertTrue(all(r['depth_z_m']==4. for r in fields['detections']))

    def test_default_threshold_preserves_existing_candidates(self):
        fields=self.run_worker_once(.30)
        self.assertEqual(len(fields['detections']),3)
        self.assertEqual(fields['rejected_person_candidates'],[])

if __name__=='__main__':
    unittest.main()
