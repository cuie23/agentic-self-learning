# SPDX-License-Identifier: Apache-2.0
"""The Drake backend: C3, LCSFactory and OSC as GaP tools, simulated in Drake.

The controllers are C++ (dairlib and c3, from the head of dairlib's eric/LLM_C3 branch) behind one server process per
episode, ``controllers/`` in this repository; see :mod:`asl.drake.server`.
:mod:`asl.drake.bench` runs a policy on a batch of episodes and writes the
same batch layout as RoboSimStudio's runner, so the loop and the feedback read
a Drake batch like any other.
"""
