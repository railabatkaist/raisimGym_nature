# raisimGym_nature – Code Release (Nature Submission)

This repository contains the training and evaluation code used in our Nature submission.  
It is designed to work together with **raisimLib**, enabling full reproducibility of our results.

---

## Workspace Layout

We assume the following directory structure:

```text
workspace/
  ├─ raisimGym_nature/     # this repo (code for the Nature submission)
  └─ raisimLib/            # raisim library
```

Clone **raisimLib** into the same `workspace`:

```bash
cd workspace
git clone git@github.com:raisimTech/raisimLib.git
```

All dependencies, build instructions, and system requirements for **raisimLib** are documented in the official repository:

- **raisimLib**: <https://github.com/raisimTech/raisimLib>

Please follow that README carefully to install raisimLib and its prerequisites (CMake, compiler, etc.).

---

## Dependencies

### 1. Anaconda / Miniconda

This project assumes that you are using **Anaconda** (or Miniconda) to manage the Python environment.

- The environment is specified via an `environment.yml` file in this repository.
- The provided environment includes:

    - **PyTorch 2.5.1+cu121**

Please make sure your GPU driver and CUDA setup are compatible with **PyTorch 2.5.1 + CUDA 12.1**.

### 2. raisimLib

- Repository: <https://github.com/raisimTech/raisimLib>
- Clone location: `workspace/raisimLib`
- For **raisimLib** dependencies (e.g., CMake, compiler, system libraries), please refer **directly to the raisimLib README**.  
  This project does **not** re-document those dependencies; it only assumes raisimLib is correctly installed.

---

## Conda Environment Setup

From within the `workspace/raisimGym_nature` folder:

```bash
# 1. Create the environment from the provided YAML file
conda env create -f environment.yml

# 2. Activate the environment
conda activate rsg_raibo_nature
```

[//]: # (- The exact environment name is specified by the `name:` field in `environment.yml`.)

[//]: # (- After activation, you will have an environment that includes **PyTorch 2.5.1+cu121** and all required Python dependencies.)

[//]: # ()
[//]: # (If you also provide a `requirements.txt` file &#40;for additional pip packages&#41;, install them as:)

[//]: # ()
[//]: # (```bash)

[//]: # (#pip install -r requirements.txt)

[//]: # (```)

---

## Training

### 1. Compile raisimGym

From the `raisimGym_nature` directory:

```bash
python setup.py develop
```

### 2. Run the training script

For example, to run the Raibo locomotion task:

```bash
python raisimGymTorchNature/env/envs/rsg_raibo_nature/runner.py
```
---

## Test Policy

We provide a tester script to evaluate trained policies.

### 1. Compile raisimGym

```bash
python setup.py develop
```

### 2. Tester arguments

The **tester** script accepts three main arguments that control the evaluation:

- `-w`, `--weight_type` (proposed or ablated policy variant)
    - **Type**: `int`
    - **Range**: `0, 1, 2, 3`
    - **Default**: `0`

| value | weight_type                  |
|-------|------------------------------|
| 0     | `proposed`                   |
| 1     | `remove_actuator_Joule_loss` |
| 2     | `remove_foot_collision_loss` |
| 3     | `remove_grf_smoothness`      |

- `-s`, `--seed`
    - **Type**: `int`
    - **Range**: `0, 1, 2, 3, 4`
    - **Default**: `0`

- `-v`, `--vis_target`
    - **Option**: `visualize joint target calculated from policy`
    - **Default**: `False`

### 3. Example: Testing a Raibo2 policy

Original usage (policy-only):

```bash
python raisimGymTorchNature/env/envs/rsg_raibo_nature/tester.py
```

Extended usage with additional arguments (`weight_type`, `seed`, `vis_target`) for example:

```bash
python raisimGymTorchNature/env/envs/rsg_raibo_nature/tester.py --weight_type 3 \
                                                                --seed 2 \
                                                                --vis_target
```

Here:
- `--weight_type 3`  
  Use `weight_type = "remove_grf_smoothness"`.
- `--seed 2`  
  Evaluate with seed 2.
- `--vis_target`  
  Visualize joint targets.

### 4. Supported joysticks / gamepads

We use the standard `pygame.joystick` API, so any joystick or gamepad that the OS exposes as a joystick device and that `pygame` can detect should work (not only Logitech devices).

However, axis and button indices are device-dependent:

In the current implementation we assume:

- Axis 1 → forward / backward velocity
- Axis 0 → lateral velocity
- Axis 3 → yaw / turning rate
- Button 0 → change terrain (`env.terrain_change()` + `env.reset()`)
- Button 1 → reset environment (`env.reset()`)

On other controllers (Xbox, PlayStation, non-Logitech pads, etc.) these indices may correspond to different physical sticks or buttons.

### 5. Visualize policy

You can visualize a trained policy using **raisimUnity**, which is shipped with raisimLib under `raisimLib/raisimUnity/<your_OS>`.  
Launch the appropriate raisimUnity executable for your operating system and run the training/test script; the simulated robot will then be controlled by the trained policy and rendered in real time.

---