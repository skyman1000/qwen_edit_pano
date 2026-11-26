"""New launcher regressions use a fake scheduler and never allocate GPUs."""
from unittest.mock import patch
import unittest
from . import test_world_state_launcher as startup


class ReferencedLauncherTests(startup.LauncherTests):
    def invoke(self, *args, **extra_env):
        real_run = startup.subprocess.run

        def new_entry(argv, **kwargs):
            argv = [arg.replace('scripts/launch_world_state.sh', 'scripts/complete_referenced_world.sh') for arg in argv]
            return real_run(argv, **kwargs)

        with patch.object(startup.subprocess, 'run', side_effect=new_entry):
            return super().invoke(*args, **extra_env)


if __name__ == '__main__': unittest.main()
