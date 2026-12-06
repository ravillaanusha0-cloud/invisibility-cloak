# Invisibility Cloak

A real-time webcam effect that makes coloured fabric disappear by replacing it with a saved view of the room. Built with Python, OpenCV, and NumPy. No model training, cloud services, or downloaded model weights are required.

The enhanced version includes a modular HSV colour detection engine supporting red, green, and blue colour profiles, along with automated tests and GitHub Actions integration.

## What you need

- Python 3.12 and a webcam.
- Plain, matte, strongly saturated coloured fabric.
- A fixed camera position and steady, even lighting.
- A room and outfit without other objects matching the selected cloth colour.

## Setup and run

From this project directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python invisibility_cloak.py
```

After setup, macOS users can also double-click `Start.command`.
On Windows, activate the environment with `.venv\Scripts\activate`.

1. Leave the camera's view with the cloth during the automatic seven-second countdown.
2. Stay out while **KEEP ROOM EMPTY** appears. The app combines 20 background frames using a pixel-wise median.
3. When **READY** appears, return and hold up the cloth.

Keep the camera still. Press **B** to capture a new background after moving it or changing the lighting. Each launch captures a fresh background; nothing is saved or uploaded by the live app.

## Controls

Click the main preview window before using keyboard shortcuts.

| Control | Action |
| --- | --- |
| B | Recapture the background |
| M | Show or hide the detection mask |
| Q / Escape | Quit |

Closing the main preview also exits. The effect starts automatically after capture.

## How it works

1. **Capture:** OpenCV reads webcam frames and mirrors the preview.
2. **Background:** NumPy takes the median of several empty-room frames to reduce changing noise. It does not remove a stationary person from the scene.
3. **Detection:** OpenCV converts the image to HSV and selects pixels matching the selected colour profile.
4. **Cleanup:** Morphological opening removes small speckles; closing fills small gaps. Gaussian blur softens the mask boundary.
5. **Compositing:** The mask blends the saved background into the detected cloth area.

The original red detection range uses OpenCV hue values **0–3 or 175–179**, saturation of at least **200**, and brightness of at least **25**. These thresholds target saturated red felt and exclude less saturated pink and peach tones.

The enhanced detection engine also provides configurable green and blue profiles.

In the mask preview, white means replacement and black means the original camera image. Cleanup uses a 7×7 elliptical kernel; a 5×5 Gaussian blur softens the edges.

## Colour profiles

The detection engine supports three colour profiles:

| Profile | Purpose |
| --- | --- |
| Red | Detects strongly saturated red fabric |
| Green | Detects green fabric |
| Blue | Detects blue fabric |

Select a colour profile when starting the application:

```bash
python invisibility_cloak.py --color red
```

```bash
python invisibility_cloak.py --color green
```

```bash
python invisibility_cloak.py --color blue
```

The detection logic is separated into a reusable module:

`src/vision_cloak/detection.py`

This makes the colour detection functionality easier to maintain, test, and extend.

## Options

```bash
python invisibility_cloak.py --camera 1
python invisibility_cloak.py --countdown 10 --samples 30
python invisibility_cloak.py --width 640 --height 480
python invisibility_cloak.py --no-mirror
python invisibility_cloak.py --color green
python invisibility_cloak.py --help
```

The app requests 1280×720 at 30 FPS and caps processing at 1280×720. Actual capture settings and FPS depend on the camera and computer. Background capture and rendering use the same mirrored coordinates, or unmirrored coordinates with `--no-mirror`.

## Troubleshooting and limitations

- **Camera unavailable:** close other camera apps or try `--camera 1`. On macOS, enable camera access for the launching app under **System Settings → Privacy & Security → Camera**, then restart that app.
- **A frozen person appears inside the cloth:** recapture with the room completely empty.
- **Parts of the cloth stay visible:** use more even lighting and saturated fabric. Shadows, reflections, motion blur, and faded fabric can fall outside the selected colour range.
- **Another object disappears:** this is colour detection, not semantic fabric or skin recognition. Other objects matching the selected colour can also be selected.
- **The background looks misaligned:** keep the camera fixed and recapture after moving it. A saved image cannot follow changes to objects hidden behind the cloth.

The app provides a live preview. Use screen recording to record it.

## Tests

These checks do not open a camera:

```bash
python invisibility_cloak.py --self-test
python -m unittest discover -s tests -v
```

The project also supports running the complete test suite with pytest:

```bash
python -m pytest -v
```

Tests cover colour detection, hue handling, rejection of less saturated colours, mask cleanup, compositing, background capture, application behaviour, and resource cleanup.

The enhanced detection engine has additional tests for red, green and blue detection profiles and invalid inputs.

**Latest verified result:** 22 tests passed, with 20 subtests passed.

### Continuous integration

GitHub Actions automatically runs the project's checks on pushes to the configured branches and pull requests targeting `main`.

The workflow performs Python syntax checks and runs the automated test suite.

Workflow file:

`.github/workflows/tests.yml`

## Project files

- `invisibility_cloak.py` — the complete live app.
- `requirements.txt` — runtime dependencies.
- `Start.command` — macOS launcher.
- `src/vision_cloak/detection.py` — modular HSV colour detection engine.
- `src/vision_cloak/__init__.py` — Python package marker.
- `tests/` — camera-free regression and detection-engine tests.
- `.github/workflows/tests.yml` — automated GitHub Actions workflow.

Local environments, video exports, source footage, and local credential files are excluded by `.gitignore`.

## Acknowledgements

This project is an enhanced version of the original Invisibility Cloak project by [chrisoh-zip](https://github.com/chrisoh-zip/invisibility-cloak).

The enhanced version adds a modular colour detection engine, configurable colour profiles, additional automated tests, and continuous integration while building upon the original project.

Original project and applicable licensing are acknowledged and respected.