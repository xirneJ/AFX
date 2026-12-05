# AlphaFlow

This repo will contain the official pytorch code for "[AlphaFlow: Understanding and Improving MeanFlow models](https://arxiv.org/abs/2510.20771)". Our proposed method for understanding and improving MeanFlow models.

![Comparion.](./figures/teaser.jpg)
*Uncurated* samples (seeds 1-8) from the DiT-XL model for MeanFlow [1] and $\alpha$-Flow (our proposed method) produced with 1 (upper) and 2 (lower) sampling steps for ImageNet-1K $256^2$.

## Installation

#### Step 1: Clone and set up environment
Clone the repo, install the conda environment and the packages in environment.yml:
```bash
git clone git@github.com:snap-research/alphaflow.git
cd alphaflow
conda env create -f environment.yml -p ./env
conda activate ./env
```

#### Step 2: Configure user settings
Copy an example of user settings:
```bash
cp configs/env/user-example.yaml configs/env/user.yaml
```
Now, edit `configs/env/user.yaml` to set the correct paths to the data, the environment and Wandb config (if required). You need to at least define `project_path` and `conda_init_bin_path` in this file.

## Inference

#### Download checkpoints pretrained on ImageNet 256

| Model | FID-NFE-1 | FDD-NFE-1 | FID-NFE-2 | FDD-NFE-2 |
|:-----|:-----:|:---:|:--:|:---------------:|
| [MeanFlow-B/2](https://huggingface.co/snap-research/alphaflow/resolve/main/meanflow-B-2.pt?download=true)            | 43.1 | 819.2 | 38.5 | 787.6 |
| [α-Flow-B/2](https://huggingface.co/snap-research/alphaflow/resolve/main/alphaflow-B-2.pt?download=true)       | 40.2 | 781.0 | 37.1 | 775.0 |
| [MeanFlow-B/2-cfg](https://huggingface.co/snap-research/alphaflow/resolve/main/alphaflow-B-2-cfg.pt?download=true)        | 6.04 | 312.3 | 5.17 | 232.1 |
| [α-Flow-B/2-cfg](https://huggingface.co/snap-research/alphaflow/resolve/main/alphaflow-B-2-cfg.pt?download=true)   | 5.40 | 287.1 | 5.01 | 231.8 |
| [MeanFlow-XL/2-cfg](https://huggingface.co/snap-research/alphaflow/resolve/main/meanflow-XL-2-cfg.pt?download=true)       | 3.47 | 185.8 | 2.46 | 108.7 |
| [α-Flow-XL/2-cfg](https://huggingface.co/snap-research/alphaflow/resolve/main/alphaflow-XL-2-cfg.pt?download=true)  | 2.95 | 164.6 | 2.34 | 105.7 |
| [α-Flow-XL/2+-cfg](https://huggingface.co/snap-research/alphaflow/resolve/main/alphaflow-XL-2-plus-cfg.pt?download=true) | **2.58** | **148.4** | **2.15** | **96.8** |

Download the checkpoints and VAE encoder checkpoint `sd_vae_ft_ema.pt` from [our Hugging Face repository](https://huggingface.co/snap-research/alphaflow/tree/main) into the `./snapshots` folder.
```bash
mkdir snapshots
```

#### Generating samples
Use the following commands to generate samples.
```bash
# AlphaFlow-B/2 NFE-1
torchrun --max-restarts=0 --standalone --nproc-per-node=8 scripts/generate.py ckpt.snapshot_path=./snapshots/alphaflow-B-2.pt output_dir=data/generate/alphaflow-B-2-1-NFE/ seeds=0-49999 batch_size=32 sampling=recflow sampling.sigma_noise=1 sampling.num_steps=1 sampling.enable_trajectory_sampling=true

# AlphaFlow-XL-2-plus-cfg NFE-2
torchrun --max-restarts=0 --standalone --nproc-per-node=8 scripts/generate.py ckpt.snapshot_path=./snapshots/alphaflow-XL-2-plus-cfg.pt output_dir=data/generate/alphaflow-XL-2-plus-cfg-2-NFE/ seeds=0-49999 batch_size=32 sampling=recflow sampling.sigma_noise=1 sampling.num_steps=2 sampling.enable_trajectory_sampling=true sampling.enable_consistency_sampling=true
```
We provide a script `./scripts/evaluate.sh` to generate samples and compute metrics for all released models.

#### Computing metrics

To evaluate a specific directory of generated samples (for FID, FDD, FCD):
```bash
# AlphaFlow-B/2 NFE-1
torchrun --max-restarts=0 --standalone --nproc-per-node=8 scripts/evaluate.py dataset.resolution=\[1,256,256\] gen_dataset.src=data/generate/alphaflow-B-2-1-NFE/ gen_dataset.resolution=\[1,256,256\] gen_dataset.label_shape=\[\]
```

## Training

#### Preparing dataset

Download and reorganize the ImageNet dataset using the provided script. This script prepares the data structure required by our custom dataloader.

```bash
python scripts/data_scripts/prepare_imagenet.py --target_directory ./data/imagenet
```

#### Create an experiment config
We use [hydra](https://hydra.cc/docs/intro/) for experiment configuration. All primary experiment settings are stored in `./infra/experiments/experiments-alphaflow.yaml`.

#### Launching an experiment

You can launch experiments in two ways:

Run the experiment directly without cloning the repository internally.
```bash
torchrun --max-restarts=0 --standalone --nproc-per-node=8 infra/launch.py alphaflow-sigmoid-latentspace-B-2 direct_launch=true wandb.enabled=false
```
Clone the repository into an `./experiments` directory first, then run the experiment from the cloned version.
```bash
mkdir experiments
python infra/launch.py alphaflow-sigmoid-latentspace-B-2 wandb.enabled=false
```

A full list of possible arguments for the launch script can be found in `./configs/infra.yaml`.

## AlphaFlow-X (clean-latent / x-prediction)

AlphaFlow-X keeps the AlphaFlow data space, VAE, DiT backbone, time/`r`
sampling, alpha curriculum, FM/MF schedule, loss and optimizer unchanged.  The
only algorithmic change is the output parameterization: the single output head
predicts the clean latent `z0` instead of the mean velocity `u`.

```text
z_t = (1 - t) * z0 + t * z1,        v = z1 - z0
z0_hat = z_t + F_theta(z_t, t, r, y) # clean-latent residual head (unit skip)
u_theta = (z_t - z0_hat) / clip(t, xpred_t_eps, 1)
```

The unit skip keeps the zero-initialized head's initial velocity at zero
(`z0_hat = z_t` => `u_theta = 0`), matching AlphaFlow's velocity-head
initialization; the head itself learns `z0 - z_t`, not a velocity.  Here
`z0_hat` is the latent prediction obtained by extrapolating the interval mean
velocity to `t=0`: for `r=0` it is the clean-latent prediction, while for `r>0`
it must not be confused with the interval endpoint `z_r`.

The conversion back to velocity is part of the differentiable graph, so the
MeanFlow JVP differentiates the converted `u_theta` (including the explicit
`1/t` term), while the target-side bootstrap, stop-gradient placement, Euler
half-step and loss stay the same as AlphaFlow.  At inference the sampler decodes
the head's direct `z0_hat`; multi-step state updates still use the converted
velocity.

Select the new parameterization with `model=dit_alphaflow_x_ldm` (or
`model=dit_alphaflow_x` for a pixel-space model):

```bash
torchrun --max-restarts=0 --standalone --nproc-per-node=8 infra/launch.py \
  alphaflow-x-sigmoid-latentspace-B-2 direct_launch=true wandb.enabled=false
```

`xpred_t_eps` (default `1e-3`) is only a numerical floor for the conversion; it
does not change the AlphaFlow time distribution.  The head learns a different
target than a released AlphaFlow velocity checkpoint, so existing checkpoints
must be retrained rather than loaded into an `alphaflow_x` config.

## Citation
<details open>
<summary> bibtex </summary>

```latex
@article{zhang2025alphaflow,
  title={AlphaFlow: Understanding and Improving MeanFlow Models},
  author={Zhang, Huijie and Siarohin, Aliaksandr and Menapace, Willi and Vasilkovsky, Michael and Tulyakov, Sergey and Qu, Qing and Skorokhodov, Ivan},
  journal={arXiv preprint arXiv:2510.20771},
  year={2025}
}
```



