# Skye — AI Robot Arm

Skye is a 6-DOF robot arm with a personality, built as a personal student
project. Skye can hold a conversation, move while talking, sense distance,
remember previous conversations, recognise faces, and gradually update a
personality file (`soul.md`) over time.

This is an ongoing learning project, not a finished product. Some parts
work well, others are still experimental, and the code reflects that.
Expect rough edges.

> Active development is on the
> [`skye-updates`](https://github.com/ali-farhat1/AI-Robot-Arm/tree/skye-updates)
> branch. The `main` branch is an older snapshot.

## Features

- **Conversation** — a desktop chat UI with spoken replies (`espeak-ng`)
- **Gestures** — replies can include movements such as `up_down`,
  `tilt_left`, `look_up`, and `right_left`, used as body language
- **Distance sensing** — an HC-SR04 ultrasonic sensor, with recent readings
  passed to the LLM as context
- **Memory** — working memory and a diary in `memory.json`, plus long-term
  memories in five categories (events, people, curiosities, procedures,
  reflections) searchable by meaning as well as keywords
- **Personality** — defined in `soul.md`. Identity changes proposed during
  a conversation are reviewed on exit, and only a minimal edit is applied
- **Vision** — an ESP32 camera sends photos over serial, and CPU face
  recognition (OpenCV YuNet + SFace) identifies who is in front of Skye.
  Skye looks once at the start of a session, and again when the
  `face_recognize` ability is used or a look is requested directly
- **Reinforcement learning (experimental)** — nodding behaviour trained in
  PyBullet with Stable-Baselines3 (PPO/A2C); not yet connected to the
  physical arm

## How it works

```mermaid
flowchart LR
    Person --> UI["robot_ui<br/>chat + speech"]
    UI -->|"/ai/request"| Brain["brain.py<br/>ROS 2 hub"]
    Brain -->|"/ai/response"| UI
    Brain --> Client["GroqClient<br/>prompt + validation"]
    Client --> Groq["Groq API<br/>gpt-oss-120b"]
    Prompts["prompts/<br/>soul.md · rules · body"] --> Client
    Client <--> MemJSON["memory.json<br/>working memory + diary"]
    Brain -->|"memory_query"| Hybrid["hybrid memory<br/>long-term recall"]
    Client -->|"on exit"| Hybrid
    Client -->|"on exit"| Soul["soul editor<br/>minimal soul.md edit"]
    Soul --> Prompts
    Brain <-->|"abilities: face_recognize"| Face["FaceRecognizer<br/>YuNet + SFace"]
    Cam["ESP32-CAM<br/>serial JPEG"] --> Face
    Known["known_faces/ + models/"] --> Face
    Brain -->|"/robot_action"| Ctrl["robot_controller<br/>gestures → angles"]
    Ctrl -->|"servo_angles"| Agent["micro-ROS agent"]
    Agent --> ESP["ESP32<br/>servos + ultrasonic"]
    ESP --> Arm["6-DOF arm + claw"]
    ESP -->|"live_servo_movements"| Ctrl
    ESP -->|"/ultrasonic_data"| Brain
    ESP --> Mapping["ultrasonic_mapping<br/>PointCloud2"]
    Ctrl -->|"/joint_states"| RViz["URDF + TF + RViz"]
    RViz -->|"TF positions"| Brain
    RL["RL environment<br/>PyBullet"] -.->|"experimental"| Ctrl
```

An interactive version of this graph, with zooming, dragging, and a
description of every part, is in
[`docs/architecture.html`](docs/architecture.html). GitHub does not run
HTML inside a README, so the interactive version needs GitHub Pages
(Settings → Pages) or simply opening the file in a browser.

Typing `exit` in the chat ends a session properly: the conversation is
saved to long-term memory and any identity proposals are applied to
`soul.md`. Closing the windows without `exit` means that session is not
archived, although working memory is saved every turn.

## Hardware

- 6-DOF aluminium robot arm kit with claw
- ESP32 development board (servo control and ultrasonic sensing)
- ESP32-CAM (vision)
- HC-SR04 ultrasonic sensor
- DC-DC buck converter for servo power
- A PC running Ubuntu 22.04 or WSL2 for ROS 2 and the LLM client

The full parts list, including prices and purchase status, is in
[`BOM.csv`](BOM.csv).

## Repository structure

```text
src/
├── robot_ai/             # LLM client, memory, soul.md, camera utilities
├── robot_control/        # gesture control, URDF, RViz config, RL training
├── robot_ui/             # desktop chat interface
└── ultrasonic_mapping/   # ultrasonic distance to PointCloud2
RosRobotArm/              # ESP32 micro-ROS sketch
```

Some older code and duplicate model files remain in the repository for
reference and are not part of the current system.

## Setup

Requirements: Ubuntu 22.04 (or WSL2), ROS 2 Humble, Python 3.10, a
[Groq API key](https://console.groq.com), and the micro-ROS agent built
in a separate workspace. The UI also needs `python3-tk` and `espeak-ng`:

```bash
sudo apt install python3-tk espeak-ng
```

Clone and build:

```bash
git clone -b skye-updates https://github.com/ali-farhat1/AI-Robot-Arm.git ~/ros2_arm
cd ~/ros2_arm

pip install -r requirements.txt            # core system
pip install -r requirements-vision.txt     # optional: camera / face recognition
pip install -r requirements-rl.txt         # optional: RL training

source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

`--symlink-install` is important because prompt and memory paths are
resolved relative to the source tree.

Add the Groq API key to `config/api_keys/api_keys.env`:

```bash
mkdir -p config/api_keys
echo "GROQ_API_KEY=your_key_here" > config/api_keys/api_keys.env
chmod 600 config/api_keys/api_keys.env
```

Alternatively, start the UI and enter the key when prompted. The key file
is gitignored and should never be committed.

Long-term memory uses the `all-MiniLM-L6-v2` embedding model with offline
mode forced in code, so download the model once before the first run:

```bash
python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

## Running

Start each of the following in a separate terminal, with ROS 2 and the
workspace sourced in each. On WSL, attach the ESP32 first using
`usbipd attach --wsl --busid <BUSID>`.

```bash
# 1. micro-ROS agent (ESP32 ↔ ROS 2 bridge)
ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyUSB0 -b 115200

# 2. Optional: arm model and RViz
ros2 launch robot_control robot.launch.py

# 3. Main nodes
ros2 run robot_control Robot_Arm
ros2 run ultrasonic_mapping ultrasonic
ros2 run robot_ai RobotAi
ros2 run robot_ui RobotUi
```

The camera and face recognition can also be tested standalone:

```bash
cd src/robot_ai/robot_ai/utils
python3 camera.py /dev/ttyUSB0        # press ENTER to capture a photo
python3 face_recognizer.py camera     # recognise who is in front of Skye
```

Known faces are stored as photos in `utils/known_faces/<name>/`. That
folder is kept local and is not included in the repository.

## Known limitations

- There is no emergency stop, action queue, or full joint-limit protection
  yet. Skye should be supervised while powered, with hands and cables kept
  clear of the arm.
- Face recognition works, but matching scores vary with lighting, angle,
  and distance, so recognition is not always reliable yet.
- Skye can speak but cannot yet accept voice input.
- The reinforcement-learning policy does not control the physical arm.
- The ESP32 startup pose and controller home pose differ slightly, causing
  a small jump on startup.
- Not all dependencies are declared in `package.xml` yet; the requirements
  files cover the Python packages in the meantime.
- The LLM runs in the cloud, so chat messages, memory, and sensor context
  are sent to Groq.

## Future work

1. Improve face-recognition reliability and let Skye learn new faces
2. Add an action queue, joint clamping, and an emergency stop
3. Add voice input
4. Provide a single launch file for the complete system
5. Use mood to influence movement speed and amplitude
6. Explore running the brain on dedicated hardware such as an RDK X5

## License

No license has been selected yet. Please open an issue before reusing
parts of this project.
