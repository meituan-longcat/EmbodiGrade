# Acknowledgements

We thank the people who recorded demonstrations, prepared training and evaluation splits, built scenes, integrated policies and verified results. The work of the EmbodiGrade contributors connects these parts of the benchmark.

## Simulation and learning

| Project | Contribution |
| --- | --- |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab), NVIDIA Isaac Sim, Omniverse, PhysX and [OpenUSD](https://openusd.org/) | Closed-loop simulation, robot environments and rendering |
| EVA-CLIENT, [PyRoki](https://github.com/chungmin99/pyroki), [jaxls](https://github.com/brentyi/jaxls), JAX and jaxlie | Policy transport, forward and inverse kinematics |
| [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), [LeRobot](https://github.com/huggingface/lerobot), Apache Arrow, PyAV and FFmpeg | Policy adapters, training integrations, demonstration format and video access |
| [I2RT Robotics](https://github.com/i2rt-robotics/i2rt), ARX, [RoboTwin](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) and RealSense | Robot and camera models |

We thank the teams behind [NVIDIA SimReady](https://huggingface.co/datasets/nvidia/simready-assets), [Palatial NV Asset Library](https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library) and [Genie Sim Assets](https://huggingface.co/datasets/agibot-world/GenieSimAssets), and everyone who scanned, created and adapted scene assets. The [resource guide](datasets/README.md) explains how to trace individual objects in the scene pack.

## Policy packages

We thank the following research and engineering teams for the implementations used in training and evaluation.

| Policy | Contributors |
| --- | --- |
| [G0.5](policy/G05/README.md) | Galaxea |
| [GR00T N1.7](policy/GR00T_N17/README.md) | NVIDIA |
| [Hy-Embodied-0.5-VLA](policy/Hy_Embodied_05_VLA/README.md) | Tencent |
| [InternVLA-A1.5](policy/InternVLA_A1_5/README.md) | Shanghai AI Laboratory |
| [LingBot-VLA](policy/LingBot_VLA/README.md) | Robbyant, RoboTwin and Hugging Face |
| [OpenWAM](policy/OpenWAM/README.md) | OpenWAM contributors |
| [Pi0](policy/Pi_0/README.md) and [Pi0.5](policy/Pi_05/README.md) | Physical Intelligence and Hugging Face |
| [StarVLA](policy/StarVLA/README.md) | StarVLA team |
| [VPP2](policy/VPP2/README.md) | VPP2 and FastWAM contributors |
| [Xiaomi Robotics 1](policy/Xiaomi_Robotics_1/README.md) | Xiaomi |

The bundled implementations also credit the following contributors.

- **Model and training implementations** include work by ByteDance, Hugging Face Transformers, the Qwen and Alibaba Wan teams, Google Research Big Vision and Vision Transformer, OpenPI and FAST, Meta PyTorch3D, CogACT, InternVLA-M1, the Gemma-VLA community and Andrej Karpathy.
- **Training infrastructure** includes adaptations from PyTorch examples, TorchTitan, SGLang, Tri Dao and FlashAttention, Optuna, LLaMA-Factory and Zhongjie Duan. The StarVLA training source also credits Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois and Xuechen Li.
- **Policy and data utilities** credit the Stanford Diffusion Policy project, Columbia Artificial Intelligence and Robotics Lab, Tony Z. Zhao, Seungjae Lee, Yibin Wang, Haritheja Etukuru, Nicklas Hansen, Xiaolong Wang, Hao Su, Meta's DrQ-v2 contributors and Irene Grace's MolmoAct2 example.

## Citing this work

Use [CITATION.cff](CITATION.cff) for the software. Cite the original policy and dataset sources used in your study. Report the training split, software revision, checkpoint and evaluation protocol. See [third-party notices](THIRD_PARTY_NOTICES.md) for the applicable terms and component credits.
