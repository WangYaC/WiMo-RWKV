# WiMo_RWKV

Our implementation of WiMo_RWKV.

Here are core codes of our work.
## Environment

The code is conducted under the following environment:

* Ubuntu 22.04
* Python 3.12.4
* PyTorch 2.4.0
* CUDA 12.2

## Dataset

The Human3.6M dataset setting follow the [VideoPose3D](https://github.com/facebookresearch/VideoPose3D).
Please refer to it to set up the Human3.6M dataset (under ./data directory).

The MPI-INF-3DHP dataset setting follows the [MMPose](https://github.com/open-mmlab/mmpose).
Please refer it to set up the MPI-INF-3DHP dataset (also under ./data directory).

The AMASS dataset setting follows the [SIMPLE](https://github.com/dulucas/siMLPe).
Please refer it to set up the AMASS dataset (also under ./data directory).

# Training

Training with four GPUs:

>  python run.py -k gt -l log/run -c checkpoint -gpu 0,1,2,3

## Acknowledgement
Thanks for the baselines, we construct the code based on them:

* [MixSTE](https://github.com/JinluZhang1126/MixSTE)
* [RWKV-LM](https://github.com/BlinkDL/RWKV-LM/tree/main/RWKV-v5)
* [rwkv-kit](https://github.com/TorchRWKV/rwkv-kit)



# Visulization

Please refer to the https://github.com/facebookresearch/VideoPose3D#visualization.

