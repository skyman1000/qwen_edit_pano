"""CPU-only watcher: request a graceful stop after the chosen saved step.

The user starts this watcher. It never submits jobs, invokes CUDA or kills a
process. The old training notices STOP at a step boundary, saves and exits.
"""
import argparse
from pathlib import Path
import time

from . import data as d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=d.OUTPUT/'train');p.add_argument('--step',type=int,default=500)
    a=p.parse_args();root=a.root.resolve()
    checkpoint=root/f'checkpoint-step{a.step:06d}'/'COMPLETE.json'
    print(dict(waiting_for=str(checkpoint),GPU=False),flush=True)
    while not checkpoint.is_file():time.sleep(15)
    (root/'STOP').touch()
    print(dict(stop_requested=True,after_saved_step=a.step,
        note='Training saves the current complete step and exits; it may be slightly beyond the requested step'),flush=True)


if __name__=='__main__':main()
