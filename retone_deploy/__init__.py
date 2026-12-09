"""Run frozen humanoid motion trackers on a robot (simulation first, then hardware), each either with its official
PD gains or with the ReTone joint-impedance adapter underneath.

    from retone_deploy import Deployment
    Deployment(tracker="sonic", retone=True, backend="sim").run(motion="M01")

Command line: `retone-deploy ...` or `python -m retone_deploy ...` (retone_deploy/cli.py).
"""
import os

# numpy's BLAS must not run its own thread pool in a real-time control process: OpenBLAS threads spin between calls
# (measured on an X2 run in real time: 118 s of system time per 21 s on idle spinning threads), and every core they
# take is one the control loop, the robot's back-end or the camera pipeline may need.  Set before numpy is imported;
# a value already in the environment wins.
for _name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

from retone_deploy.paths import inject_vendor  # noqa: E402

inject_vendor()

from retone_deploy.deployment import Deployment  # noqa: E402  (the vendored training code must be importable first)

__version__ = "1.0.0"
__all__ = ["Deployment", "__version__"]
