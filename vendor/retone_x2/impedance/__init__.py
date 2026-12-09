"""Impedance-regulation layer: the model-based observer underneath the learned tone layer.

Package layout
  observer.py     generalized-momentum observer on the tracker's nominal MuJoCo model (+ privileged ground truth for diagnostics)
  hooks.py        env-side wiring of the rollout loops (observer step, feedforward torque, traces)
"""
