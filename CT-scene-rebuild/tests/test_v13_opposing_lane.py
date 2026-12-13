from pathlib import Path
import unittest
from unittest.mock import patch

from ct_scene.v13_live import export


class OpposingLaneTests(unittest.TestCase):
    def test_cli_switch(self):
        for options, expected in (([], True), (["--opposing-lane-prior"], True),
                                  (["--no-opposing-lane-prior"], False)):
            with self.subTest(options=options), patch.object(export, "render_run") as render:
                with patch("sys.argv", ["export", "--output", "test.mp4", *options]):
                    export.main()
                self.assertIs(render.call_args.kwargs["opposing_lane_prior"], expected)

    def test_cuda_command(self):
        with patch.object(export, "cuda_python", return_value="python"), patch.object(
            export.subprocess, "Popen"
        ) as popen:
            popen.return_value.stdout.readline.return_value = ""
            popen.return_value.wait.return_value = 0
            for enabled in (True, False):
                export._run_train_subprocess(Path("run"), 0., 8., Path("out"), {},
                                             opposing_lane_prior=enabled)
                cmd = popen.call_args.args[0]
                self.assertEqual("--opposing-lane-prior" in cmd, enabled)
                self.assertEqual("--no-opposing-lane-prior" in cmd, not enabled)
