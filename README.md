# Hand Particle System 

A real-time particle system controlled entirely by hand gestures, tracked live through your webcam. No mouse, no keyboard — just your hands.

Built with **OpenCV** + **MediaPipe** (Hand Landmarker / Tasks API) + plain Python physics.

## Gestures 

| Gesture | Effect |
|---|---|
| 🖐️ Open palm | Attracts particles toward your hand |
| ✊ Fist | Repels / explodes particles outward |
| 👆 Point (index only) | Particles orbit your fingertip |
| ✌️ Peace sign (index + middle) | Vortex swirl — sucks particles in while spinning |
| 🤏 Pinch (thumb + index touching) | Grab a cluster and drag it around |
| ✋✋ Two hands | Glowing energy bridge connects your palms |

## Demo Controls

| Key | Action |
|---|---|
| `q` | Quit |
| `r` | Reset particles |
| `c` | Cycle color theme |

## Requirements

- Python 3.10+
- A webcam

## Setup

Some Linux distros (Ubuntu 23.04+/Debian) block system-wide `pip install` by default (`externally-managed-environment` error). A virtual environment sidesteps this cleanly:

```bash
# clone the repo
git clone https://github.com/YOUR_USERNAME/hand-particles.git
cd hand-particles

# create + activate a virtual environment
python3 -m venv venv

# bash / zsh:
source venv/bin/activate
# fish shell:
source venv/bin/activate.fish

# install dependencies
pip install opencv-python mediapipe numpy

# run it
python3 hand_particles.py
```

On first run, the script auto-downloads MediaPipe's hand landmark model (~10MB) — you'll need internet for that one time only, after which it's cached locally.

> Remember: every time you open a **new terminal** to work on this, you need to `source venv/bin/activate(.fish)` again before running the script.

## How it works

- **MediaPipe HandLandmarker** gives 21 3D landmarks per detected hand every frame.
- Finger "up/down" state is computed by comparing each fingertip's distance from the wrist against its middle knuckle — more robust to hand rotation than a plain y-coordinate check.
- Each gesture maps to a different force applied to a swarm of particles (attraction, repulsion, orbital/tangential spin, or direct position-lock for pinch-grab).
- Particles wrap around screen edges and have velocity damping for smooth, non-jittery motion.

