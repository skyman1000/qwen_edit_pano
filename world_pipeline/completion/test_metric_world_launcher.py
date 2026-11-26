"""Reuse startup regression cases against the new entry, with fake srun only."""
from unittest.mock import patch
import unittest

from . import test_world_state_launcher as startup


class MetricLauncherTests(startup.LauncherTests):
    def invoke(self, *args, **extra_env):
        real_run = startup.subprocess.run

        def metric_entry(argv, **kwargs):
            argv = [arg.replace('scripts/launch_world_state.sh', 'scripts/complete_metric_world.sh') for arg in argv]
            return real_run(argv, **kwargs)

        with patch.object(startup.subprocess, 'run', side_effect=metric_entry):
            return super().invoke(*args, **extra_env)


if __name__ == '__main__': unittest.main()
