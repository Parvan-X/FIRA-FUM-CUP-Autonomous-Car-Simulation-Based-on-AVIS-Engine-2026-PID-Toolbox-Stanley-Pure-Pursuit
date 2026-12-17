"""Offline tests: python -m unittest -v. No network or weights required."""
import base64
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

import main
from perception.friend_pipeline.adapter import _AvoidStateMachine
from perception.friend_pipeline.barrier_yolo import BarrierDetector, Confirmation


def road(shift=0):
    image = np.full((480, 640, 3), 80, np.uint8)
    for x in (.2 + shift, .8 + shift):
        cv2.line(image, (int(640*(.30+.42*x)), 216), (int(640*(.10+.80*x)), 355), (255,255,255), 6)
    return image


class Offline(unittest.TestCase):
    def setUp(self):
        for name in ('_load_sign_model', '_load_obstacle_model', '_load_yolo_barrier'):
            mock = patch.object(main.FriendPipelineAdapter, name, return_value=None)
            mock.start()
            self.addCleanup(mock.stop)

    def test_lanes_to_steering(self):
        for sign in (-1, 1):
            a = main.FriendPipelineAdapter()
            p = a.process(road(.07*sign), [500]*3, .033)
            self.assertTrue(p.lanes_ok)
            self.assertGreaterEqual(len(p.lane_waypoints_m), 4)
            self.assertEqual(len(a.camera_lanes), 2)
            path = main.WeightedNURBSPlanner().plan(p.lane_waypoints_m, p.lateral_error, p.heading_error, 18)
            steer = main.LQRLateralController().compute(path.lateral_error_m, path.heading_error_rad, 18, .033)
            self.assertGreater(sign*steer, 0)
            self.assertLessEqual(abs(steer), 16)

    def test_turn_and_lookahead(self):
        planner = main.WeightedNURBSPlanner()
        left = planner.plan([], 0, 0, 0, turn_intent='left', lanes_ok=False)
        right = planner.plan([], 0, 0, 20, turn_intent='right', lanes_ok=False)
        self.assertLess(left.heading_error_rad, 0)
        self.assertGreater(right.heading_error_rad, 0)
        self.assertGreater(np.linalg.norm(right.lookahead_xy), np.linalg.norm(left.lookahead_xy))

    def test_yolo_lane_filter(self):
        detector = BarrierDetector.__new__(BarrierDetector)
        detector.track = Confirmation()
        detector.predict = lambda frame: [[0, 100, 50, 400, .99], [300, 120, 350, 288, .84]]
        a = main.FriendPipelineAdapter()
        a._yolo_barrier = detector
        with patch('perception.friend_pipeline.barrier_yolo.time.monotonic', side_effect=[1,1.1]):
            self.assertFalse(a.process(road(), [500]*3, .1).vision_obstacle_stop)
            p = a.process(road(), [500]*3, .1)
        self.assertEqual(p.stop_reason, 'vision_obstacle')
        self.assertAlmostEqual(p.obstacle_score, .84)
        self.assertAlmostEqual(p.obstacle_bottom_frac, .6)

    def test_emergency_bypasses_median(self):
        s = main.SensorProcessor()
        for _ in range(6):
            s.update([500]*3)
        self.assertTrue(s.update([500, 40, 500]).emergency_stop)

    def test_avoid_abort(self):
        a = _AvoidStateMachine({})
        a.update(0, 130, None, 500, 100, True)
        self.assertGreater(a.update(.4, 130, None, 500, 100, True)[1], 0)
        self.assertEqual(a.update(.5, 130, None, 20, 100, True), ('idle', 0, 0))

    def test_packet_validation(self):
        car = main.Car()
        car._sock = Mock()
        car._connected = True
        img = base64.b64encode(cv2.imencode('.jpg', road())[1]).decode()
        packet = f'<image>{img}</image><sensor>400,500,600</sensor><speed>15</speed><EOF>'
        car.recvall = Mock(side_effect=[packet, packet.replace(img, ''), packet.replace('500','nan'), packet[:-5]])
        self.assertTrue(car.getData())
        self.assertFalse(car.getData())
        self.assertIsNone(car.getImage())
        self.assertFalse(car.getData())
        self.assertFalse(car.getData())

    def test_combined_request_and_framing(self):
        car = main.Car(command_delay=0)
        car._sock = Mock()
        car._connected = True
        img = base64.b64encode(cv2.imencode('.jpg', road())[1]).decode()
        packet = f'<image>{img}</image><sensor>[400 500 600]</sensor><speed>15</speed><EOF>'.encode()
        car._sock.recv.side_effect = [packet[:-2], packet[-2:]+b'<speed>0</speed><EOF>']
        car.setControls(12, -3)
        car._sock.sendall.assert_not_called()
        self.assertTrue(car.getData(), car.last_error)
        car._sock.sendall.assert_called_once()
        self.assertIn(b'Speed:12,Steering:-3,ImageStatus:1,SensorStatus:1', car._sock.sendall.call_args.args[0])
        self.assertEqual(car.recvall(), '<speed>0</speed><EOF>')
        car.disconnect()

    def cycle(self, frame, drive, center=500, speed=0):
        car = Mock()
        car.last_error = 'packet chars=20, image=missing'
        car.getData.side_effect = [False, True, False]
        car.getImage.return_value = frame
        car.getSpeed.return_value = speed
        car.getSensors.return_value = [500, center, 500]
        cfg = main.load_params(main.DEFAULT_PARAMS_PATH)
        cfg['live_bridge']['enabled'] = False
        with tempfile.TemporaryDirectory() as folder, patch.object(main, 'LOGS_DIR', Path(folder)), patch.object(main, 'Car', return_value=car):
            path = Path(folder)/'params.yaml'
            path.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ConnectionError, 'invalid AVIS'):
                main.run(path, drive=drive)
            car.stop.assert_called_once()
            with next(Path(folder).glob('*.csv')).open() as f:
                row = next(csv.DictReader(f))
        return (*car.setControls.call_args.args, row)

    def test_preview(self):
        throttle, steer, row = self.cycle(road(.07), False)
        self.assertEqual((throttle, steer), (0, 0))
        self.assertGreater(float(row['throttle']), 0)
        self.assertGreater(float(row['steering']), 0)

    def test_drive(self):
        self.assertGreater(self.cycle(road(), True)[0], 0)
        self.assertLess(self.cycle(road(), True, 40, 15)[0], 0)
        self.assertEqual(self.cycle(road(), True, 40, 0)[0], 0)

    def test_lane_loss(self):
        throttle, steer, row = self.cycle(np.zeros_like(road()), True)
        self.assertEqual((throttle, steer), (0, 0))
        self.assertEqual(row['stop_reason'], 'lane_lost')
