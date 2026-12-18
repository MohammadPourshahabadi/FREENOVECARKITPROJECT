# Auto-Parking Robot Car (Raspberry Pi + PyTorch)

A Raspberry Pi robot car that you can drive by hand from a desktop or web dashboard, and that can **park itself**. It looks at three parking spots with its camera, uses a small neural network to decide which spots are empty, and drives into the first free one.

Built for the **Advanced Robotics** course at **McMaster University**, on the [Freenove 4WD Smart Car Kit for Raspberry Pi](https://github.com/Freenove/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi) (FNK0043): Raspberry Pi, 4 DC motors, Pi camera, ultrasonic distance sensor, infrared line sensors and servos.

<!-- Add a photo or short GIF of the car parking itself here — it is the first thing visitors look at. -->

## What it does

- **Manual driving, desktop** (`dashboard.py`, Tkinter): hold W/A/S/D or the on-screen keys to drive, and let go to stop. A speed slider, a live camera preview, ultrasonic distance and infrared readings that can be switched on and off, and a snapshot button.
- **Manual driving, browser** (`web_app.py`, Flask): the same controls from a phone or laptop on the same network, with an MJPEG video stream (`/video_feed`), live sensor status (`/status`) and auto-park progress (`/autopark_status`).
- **Auto-park** (press **P** or click *Auto Park*):
  1. The car takes one camera frame of the three spots.
  2. A CNN predicts *empty* or *full* for each spot.
  3. It picks the first empty spot: left, middle or right.
  4. It drives a scripted path: for a side spot, turn 90°, drive forward, turn back, then drive into the spot.
  5. It stops. If every spot is full, it says so and doesn't move.

## The parking-spot model

```
camera frame (all 3 spots in view)
        ▼ resize to 64×64
Conv(3→16) → ReLU → MaxPool → Conv(16→32) → ReLU → MaxPool
        ▼
FC(8192→128) → ReLU → FC(128→6)
        ▼
3 spots × [empty, full]  →  first empty spot (or none)
```

- **One network, three answers.** It doesn't crop each spot. It looks at the whole scene and outputs 3 × 2 logits, one *empty/full* pair per spot.
- **Labels from the file name.** You don't need a labeling tool. An image named `101_03.jpg` means spot 1 is full, spot 2 is empty and spot 3 is full.
- **Small and fast.** It trains in minutes and runs on the Raspberry Pi's CPU.

## Files

| File | What it is |
| --- | --- |
| [`dashboard.py`](dashboard.py) | Desktop control panel (latest version) |
| [`web_app.py`](web_app.py) | Flask web control panel with video stream |
| [`autopark_logic.py`](autopark_logic.py) | Auto-park sequence used by the web app, with live status messages |
| [`autopark.py`](autopark.py) | Auto-park script that the desktop dashboard starts |
| [`autoparkv2.py`](autoparkv2.py) | Calibrated auto-park: separate left and right turn times, safe low speed for table testing |
| [`train_parking_model_3spots.py`](train_parking_model_3spots.py) | Trains the CNN and saves `parking_model.pt` |
| [`check_parking_spot.py`](check_parking_spot.py) | Takes one frame and prints which spots the model thinks are empty, without moving the car |
| [`capture_image.py`](capture_image.py) | Takes training photos with the Pi camera |
| [`Camera_1.py`](Camera_1.py), [`camera2.py`](camera2.py) | Camera helpers (OpenCV and Picamera2) |
| [`archive/`](archive/) | Earlier versions of the dashboard and a 4-spot model, kept to show how the project developed |

## Run it

These scripts use Freenove's hardware drivers (`motor.py`, `ultrasonic.py`, `infrared.py`, `servo.py`). Copy them into the kit's **`Code/Server`** folder on the Raspberry Pi.

```bash
cd Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server
pip install torch torchvision pillow numpy opencv-python flask picamera2

# 1. Collect photos: place the car ~60 cm in front of the 3 spots
python3 capture_image.py            # saves to ./Captured_images
# rename each photo by which spots are full (1) or empty (0), e.g. 010_01.jpg, and move it into ./dataset

# 2. Train the model -> parking_model.pt
python3 train_parking_model_3spots.py

# 3. Check the prediction without moving
python3 check_parking_spot.py

# 4. Drive
python3 dashboard.py                # desktop (on the Pi's screen or over VNC)
python3 web_app.py                  # browser: http://<pi-address>:5000
```

`web_app.py` serves its page from `templates/index.html`. Put your page there before starting it.

## Tech stack

Python · PyTorch · torchvision · OpenCV · Picamera2 · Flask · Tkinter · Raspberry Pi
