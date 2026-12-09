# vendor/retone_x2/

The AgiBot X2 Ultra build of the ReTone run-time: copies (checksums in VENDOR_SHA256.txt) of the code the
MorphMimic X2 adapter was trained and evaluated with.  Do not edit.

The same files as the G1 build in
vendor/tone and vendor/impedance; they differ in four places only:

- `tone/features.py`    ROBOT_MASS_KG 43.477 (the X2 Ultra training model) instead of 35.0
- `tone/spec.py`        the X2's drive classes in the gain-formula table
- `tone/onboard.py`, `impedance/observer.py`   measured torque written to the actuator of each joint by name
  (the X2 model carries 31 motors, the head's included) instead of actuator j = joint j

Both builds name their packages `tone` and `impedance`, so one process uses one of them:
`retone_deploy.paths.use_runtime(robot)` puts the robot's build first on sys.path (and unloads the other one).
