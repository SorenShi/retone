# Assets: weights, robot models, motions

Everything the code loads lives below `assets/` (or `$RETONE_DEPLOY_ASSETS`). `bash scripts/fetch_assets.sh [part ...]`
downloads it in parts, each with a checksum manifest `assets/manifests/<part>.json`, and
`python -m retone_deploy.tools.verify_assets` checks what is installed.

The archives are hosted on Hugging Face: [SorenShi/ReTone](https://huggingface.co/SorenShi/ReTone/tree/main/deploy/v1.0.0). Behind a mirror set
`HF_ENDPOINT` (for example `export HF_ENDPOINT=https://hf-mirror.com`). Hosted there: the ReTone adapters, the motions,
and mirrors of SONIC, SuperMimic\*, HumanoidGPT and the X2 part, unchanged from their official releases. ScaleBFM
(no redistribution licence found) and HoloMotion (1.5 GB) are not mirrored: get them from their official source as
described below.

| Part | Installs | Size | What it is |
|---|---|---|---|
| `retone-adapters` | `retone/<tracker>/` | 19 MB | **The ReTone adapters of this work**, one per tracker (about 3 MB each): actor checkpoint, calibration, forward model |
| `motions-g1` | `motions/` | 2.4 MB | Reference motions M01–M20 for the G1 (`experiments/motions.json`) |
| `motions-x2` | `motions_x2/` | 3 MB | Reference motions for the X2 (`experiments/motions_x2.json`) |
| `sonic` | `sonic/` | 110 MB | SONIC encoder / decoder + G1 scene |
| `scalebfm` | `scalebfm/` | 92 MB | ScaleBFM-M checkpoint, its model definition and official deployment metadata + G1 scene |
| `supermimic` | `supermimic/` | 55 MB | SuperMimic\* policy (independent reproduction) + G1 scene |
| `hgpt` | `hgpt/` | 64 MB | HumanoidGPT policy + G1 scene |
| `holomotion` | `holomotion/` | 1.66 GB | HoloMotion v1.4.1 policy + G1 scene |
| `x2` | `x2/` | 280 MB | MorphMimic policy and the two X2 Ultra models |

`fetch_assets.sh g1` = adapters + G1 motions + sonic, supermimic, hgpt; `x2` = adapters + X2 motions + x2; without an
argument it fetches both.

## The trackers are third-party releases

ReTone runs *underneath* trackers that other groups trained and released; their weights are theirs and come under
their licences. For a tracker that is not mirrored, download the file from its official source, check the sha256, and
put it where the table says. The robot scene files each tracker simulates with are part of
the same upstream repositories.

| Tracker | Official source (revision) | File → place in `assets/` | sha256 |
|---|---|---|---|
| SONIC | [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) @ `6733128a`, weights on Hugging Face `nvidia/GEAR-SONIC` | `model_encoder.onnx`, `model_decoder.onnx` → `sonic/` | `013ab028…`, `c7241a12…` |
| ScaleBFM-M | [zengweishuai/ScaleBFM](https://github.com/zengweishuai/ScaleBFM), Hugging Face `WeishuaiZeng/ScaleBFM` @ `233b72d2` | `checkpoint/humanoid_transformer_m/model_22200.pt` → `scalebfm/model_22200.pt`; `compiled_checkpoint/humanoid_transformer_m/linux/model_22200_tensorrt_metadata.json` → `scalebfm/` | `88d5a799…` |
| SuperMimic\* | [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced) @ `ba610534` (an independent reproduction, **not the authors' weights**) | `policy.pt` → `supermimic/` | `6c21d435…` |
| HoloMotion | [HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion/tree/v1.4.1) v1.4.1, Hugging Face `HorizonRobotics/HoloMotion_models` @ `e3c90dd1` | `HoloMotion_motion_tracking_model_v1.4.1/exported/model_16200.onnx` → `holomotion/` | `2aabb53b…` |
| HumanoidGPT | [GalaxyGeneralRobotics/Humanoid-GPT](https://github.com/GalaxyGeneralRobotics/Humanoid-GPT) | `storage/ckpts/pns_wo_priv216_trans.onnx` → `hgpt/` | `82313c76…` |
| MorphMimic (X2) | [lzyang2000/morphmimic](https://github.com/lzyang2000/morphmimic) @ `770394b4`, released unified policy | `policy.onnx`, `x2.json` → `x2/morphmimic/` (`policy_motion.onnx` is `policy.onnx` cut down to the output `action_motion`: `python -m retone_deploy.trackers.morphmimic_x2 <dir> --cut`) | |
| X2 Ultra -N model | [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf) @ `575cc6b9`, `X2_URDF-v1.4.0` (Mulan PSL v2) | → `x2/ultra_n/` (floor, contact and solver options of the MorphMimic scene added) | |

Besides its weights every tracker needs the robot scene it simulates with (`sonic/scene/`, `scalebfm/g1_29dof/`,
`supermimic/g1_scene.xml` + `supermimic/assets/`, `holomotion/scene/`, `hgpt/scene/`: the G1 MJCF and meshes of the
same upstream repository; `x2/ultra/` and `x2/ultra_n/`: the X2 models, which are only in our `x2` archive).
The full checksums are in `retone_deploy/tools/verify_assets.py` (`EXPECTED`); `retone-deploy list` names the exact
files a tracker needs and which of them are missing.

## Your own motions

A motion is an `.npz` with `qpos` `[T, 7 + nj]` (root position, root quaternion w-x-y-z, joints in the robot's order)
at 50 Hz (`frequency` = 50). Run it directly, `--motion file.npz[:start[:frames]]`, or give it a key in
`experiments/motions.json` (G1) / `experiments/motions_x2.json` (X2):

```json
"M21": {"file": "motions/my_motion.npz", "start_frame": 0, "n_frames": 600}
```
