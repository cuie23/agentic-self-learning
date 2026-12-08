## Use C3

Plan the contact-rich part of the task with C3: build an LCS at the measured
state with `lcs.make`, solve it with `c3.solve`, and track the plan with the
OSC, re-planning as the object moves. A policy that only pushes with the OSC
along a path you scripted by hand is not what this run is for, even when it
succeeds; use OSC alone only for free-space motions, such as moving into
position before contact. Tune C3 through its parameter files{{tune}}.
