import copy
import unittest
from types import SimpleNamespace

import numpy as np

from gv_deploy import GVState
from loco_switch import LocoGVSwitch


class FakeRunner:
    def __init__(self):
        self.q0 = np.full(29, 0.1)
        self.kp, self.kd, self.eff = np.full(29, 40.), np.full(29, 2.), np.full(29, 5.)
        self.plan = dict(start_yaw=0., course_map=dict(boxes=[dict(center=[4., 0., .3], half=[.2,.5,.3])]))
        self.pol = SimpleNamespace(cdt=.02, boxes=[(np.array([4.,0,.3]), np.array([.2,.5,.3]), False)],
                                   log={}, meta={"joint_names": list(range(29))},
                                   odo_gv=SimpleNamespace(update=lambda *a: (np.zeros(3), 0.)))
        self.done, self.stop = False, ""
        self.calls = 0

    def start(self, state):
        self.start_state = state

    def step(self, state):
        self.calls += 1
        return dict(q_target=self.q0.copy(), pose=np.zeros(4), done=self.done, stop=self.stop)


class FakeLoco:
    dt = .02
    q0, kp, kd, eff = np.zeros(29), np.full(29, 50.), np.full(29, 3.), np.full(29, 8.)

    def reset(self):
        pass

    def target(self, state, velocity):
        self.velocity = np.array(velocity)
        return self.q0.copy()


def state():
    return GVState(np.zeros(3), np.array([1.,0,0,0]), np.zeros(29), np.zeros(29),
                   np.zeros(29), np.zeros(3), np.zeros(3), 0.)


class SwitchingTests(unittest.TestCase):
    def setUp(self):
        self.r, self.loco, self.s = FakeRunner(), FakeLoco(), state()
        self.c = LocoGVSwitch(self.r, self.loco, ramp_s=1., blend_s=1., finish_s=1.5)

    def stand(self):
        self.c.request("s", self.s, 0.)
        self.c.tick(self.s, 0.)
        self.c.tick(self.s, 1.)
        self.assertEqual(self.c.mode, "LOCO")

    def start(self):
        self.stand()
        self.c.request("g", self.s, 2.)
        self.s.q = self.r.q0.copy()
        self.c.tick(self.s, 3.5)
        self.assertEqual(self.c.mode, "GV")

    def test_complete_returns_to_zero_command_loco(self):
        self.start()
        self.r.done = True
        self.c.tick(self.s, 4.)
        self.assertEqual(self.c.mode, "GV")
        self.c.tick(self.s, 5.5)
        self.assertEqual(self.c.mode, "RETURN")
        self.c.tick(self.s, 6.5)
        self.assertEqual(self.c.mode, "LOCO")
        np.testing.assert_equal(self.loco.velocity, np.zeros(3))

    def test_stop_wins_over_done_and_latches(self):
        self.start()
        self.r.done, self.r.stop = True, "fallen"
        self.c.tick(self.s, 4.)
        self.assertEqual(self.c.mode, "DAMP")
        with self.assertRaises(ValueError):
            self.c.request("s", self.s, 5.)
        self.c.tick(self.s, 9.)
        self.assertEqual(self.r.calls, 1)

    def test_stale_odom_damps_before_inference(self):
        self.start()
        self.c.tick(self.s, 4., odom_age=.051)
        self.assertEqual(self.c.mode, "DAMP")
        self.assertEqual(self.r.calls, 0)

    def test_invalid_feedback_and_tilt(self):
        for field, value in (("q", np.full(29, np.nan)), ("quat", np.array([0.,1,0,0]))):
            with self.subTest(field=field):
                self.setUp()
                self.stand()
                setattr(self.s, field, value)
                self.c.tick(self.s, 2.)
                self.assertEqual(self.c.mode, "DAMP")

    def test_pd_and_all_transition_torques_respect_limits(self):
        self.stand()
        self.c.request("g", self.s, 2.)
        for t in np.arange(2., 3.4, .02):
            cmd = self.c.tick(self.s, float(t))
            tau = cmd.torque(np.full(29, -100.), np.full(29, 100.))
            self.assertTrue((np.abs(tau) <= self.r.eff).all())
        self.c.damp("test", 4.)
        np.testing.assert_equal(self.c.command.torque(np.zeros(29), np.full(29, 100.)), -self.r.eff)

    def test_no_silent_takeover_without_frame_zero(self):
        self.stand()
        self.c.request("g", self.s, 2.)
        self.s.q = np.ones(29)
        self.c.tick(self.s, 9.)
        self.assertEqual(self.c.mode, "DAMP")
        self.assertFalse(self.c.used)

    def test_fixed_world_map_transform_and_single_use(self):
        original = copy.deepcopy(self.r.plan)
        self.stand()
        self.c.request("g", self.s, 2.)
        self.s.q = self.r.q0.copy()
        self.s.ext_pos = np.array([.04, .02, 0.])
        self.c.tick(self.s, 3.5)
        np.testing.assert_allclose(self.r.plan["course_map"]["boxes"][0]["center"], [3.96,-.02,.3])
        self.assertEqual(self.c.base_plan, original)
        self.c.change("LOCO", 4.)
        with self.assertRaises(ValueError):
            self.c.request("g", self.s, 5.)

    def test_velocity_expires_and_start_requires_zero(self):
        self.stand()
        self.c.set_velocity([.2,0,0], 2.)
        self.c.tick(self.s, 2.)
        with self.assertRaises(ValueError):
            self.c.request("g", self.s, 2.1)
        self.c.tick(self.s, 2.6)
        np.testing.assert_equal(self.loco.velocity, np.zeros(3))

    def test_separate_height_keys_and_no_switch_during_execution(self):
        for key, height, strategy in (("j", .61, "jump"), ("v", .81, "vault")):
            with self.subTest(key=key):
                self.setUp()
                vault = FakeRunner()
                self.r.plan.update(strategy="jump", course={"h": .61})
                vault.plan.update(strategy="vault", course={"h": .81})
                self.c = LocoGVSwitch(self.r, self.loco, ramp_s=1.,
                                     choices={"j": (self.r, None), "v": (vault, None)})
                self.stand()
                self.c.request(key, self.s, 2.)
                self.assertEqual(self.c.r.plan["strategy"], strategy)
                self.assertEqual(self.c.r.plan["course"]["h"], height)
                selected = self.c.r
                with self.assertRaises(ValueError):
                    self.c.request("v" if key == "j" else "j", self.s, 2.1)
                self.assertIs(self.c.r, selected)

    def test_gv_pd_formula_is_preserved(self):
        from gv_deploy import GVPolicy
        pol = GVPolicy.__new__(GVPolicy)
        pol.kp, pol.kd, pol.eff = self.r.kp, self.r.kd, self.r.eff
        rng = np.random.default_rng(30)
        for _ in range(20):
            target, q, dq = rng.normal(size=(3,29))
            cmd = self.c.make(target, self.r.kp, self.r.kd, self.r.eff)
            np.testing.assert_array_equal(cmd.torque(q,dq), pol.pd_torque(target,q,dq))


if __name__ == "__main__":
    unittest.main()
