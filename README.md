# NCDiff

NCDiff is a novel framework for neuronal cluster generation. NCDiff formulates neuronal cluster generation as a spatial reassembly problem and represents each cluster as a spatial graph, whose topology is jointly determined by the spatial poses and connectivity relationships of individual neurons. By integrating graph neural networks with diffusion models, NCDiff learns the internal organizational patterns of neuronal clusters and iteratively generates structurally coherent clusters conditioned on neuronal morphology and spatial poses.

## Features

* Neuron cluster dataset loading from SWC files.

* Point-cloud sampling and augmentation with random translation and rotation.

* Graph construction between neurons in the same cluster.

* Diffusion model for predicting neuron poses.

* Multiple point-cloud encoders:

  * `morphognn`

  * `pointnet`

  * `vn_dgcnn`

* Multiple graph denoisers:

  * `mamba_gnn`

  * `transformer_gnn`

  * `gcn`

* Training, validation, checkpointing, TensorBoard logging, and evaluation output generation.

## Project Structure

```text
NCDiff/
+-- nc_diff/
|   +-- train.py
|   +-- dataset/
|   |   +-- dataset_utils.py
|   |   +-- neuron_cluster_dt.py
|   |   +-- objects_dataset.py
|   +-- model/
|       +-- nc_diffusion.py
|       +-- loss.py
|       +-- metrics.py
|       +-- denoisers/
|       +-- pcd_encoders/
+-- environment.yml
+-- requirements.txt
+-- pyproject.toml
+-- README.md
```

## Environment

The project was developed with Python 3.9, PyTorch 2.1.0, CUDA 11.8, PyTorch3D 0.7.8, and Mamba SSM 2.2.4.

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate ncdiff
```

If PyTorch3D or Mamba SSM cannot be installed automatically, install the local packages manually:

```bash
pip install ./mamba_ssm-2.2.4+cu11torch2.1cxx11abiFALSE-cp39-cp39-linux_x86_64.whl
conda install ./pytorch3d-0.7.8-py39_cu118_pyt210.tar.bz2
```

You can also install Python dependencies with:

```bash
pip install -r requirements.txt
```

Note: `requirements.txt` contains some local build paths from the original environment. If installation fails, prefer `environment.yml` and then install missing packages manually.

## Dataset

NCDiff currently supports the following dataset names:

* `NC_12_A`

* `NC_12_B`

The dataset directory should contain split files:

```text
data_dir/
+-- train.txt
+-- val.txt
+-- test.txt
+-- Category_1/
|   +-- cluster_1/
|       +-- neuron_1.swc
|       +-- neuron_2.swc
|       +-- ...
+-- Category_2/
    +-- cluster_2/
        +-- neuron_1.swc
        +-- ...
```

Each line in `train.txt`, `val.txt`, and `test.txt` should be a relative path to a neuron cluster directory, for example:

```text
Recon_4/4_connect_recon_1_split_result
Recon_8/8_connect_recon_2_split_result
```

Each cluster directory should contain several `.swc` files. The loader reads the x, y, and z coordinates from columns 3, 4, and 5 of each SWC row, skipping comments and invalid rows.

By default, clusters are filtered to contain between `min_num_part` and `max_num_part` neurons.

## Training

Run training from the project root:

```bash
python nc_diff/train.py \
  --data_dir /path/to/NC_12_B \
  --dataset NC_12_B \
  --batch_size 2 \
  --gpus 0 1 \
  --steps 300 \
  --num_points 1024 \
  --max_num_part 12 \
  --min_num_part 4 \
  --pcd_encoder morphognn \
  --denoiser mamba_gnn \
  --max_epochs 200
```

Useful options:

| Argument                           | Default                 | Description                               |
| ---------------------------------- | ----------------------- | ----------------------------------------- |
| `--data_dir` | `/data/clq/NC_12_B` | Dataset root directory. |                                           |
| `--dataset`                        | `NC_12_B`               | Dataset name.                             |
| `--batch_size`                     | `2`                     | Batch size.                               |
| `--gpus`                           | `0 1`                   | GPU device ids used by PyTorch Lightning. |
| `--steps`                          | `300`                   | Diffusion steps.                          |
| `--inference_ratio`                | `10`                    | DDIM sampling interval.                   |
| `--noise_weight`                   | `0.8`                   | Initial translation noise scale.          |
| `--pcd_encoder`                    | `morphognn`             | Point-cloud encoder.                      |
| `--denoiser`                       | `mamba_gnn`             | Graph denoiser.                           |
| `--n_layers`                       | `4`                     | Number of denoiser layers.                |
| `--lr`                             | `2e-5`                  | Learning rate.                            |
| `--category`                       | empty                   | Optional category filter.                 |
| `--num_points`                     | `1024`                  | Number of sampled points per neuron.      |
| `--max_epochs`                     | `200`                   | Maximum training epochs.                  |
| `--max_num_part`                   | `12`                    | Maximum neurons per cluster.              |
| `--min_num_part`                   | `4`                     | Minimum neurons per cluster.              |

Training logs and checkpoints are saved under:

```text
logs/
train_results/
validation_metrics.txt
```

## Resume Training

To resume from a checkpoint:

```bash
python nc_diff/train.py \
  --data_dir /path/to/NC_12_B \
  --dataset NC_12_B \
  --checkpoint_path /path/to/checkpoint.ckpt
```

## Evaluation

To evaluate a trained checkpoint:

```bash
python nc_diff/train.py \
  --data_dir /path/to/NC_12_B \
  --dataset NC_12_B \
  --evaluate True \
  --checkpoint_path /path/to/checkpoint.ckpt
```

Evaluation results are saved under:

```text
results/
validation_metrics.txt
```

The evaluation pipeline can write predicted poses, transformed SWC files, and reconstructed neuron outputs.

## Outputs

During training and evaluation, the project may generate:

* TensorBoard logs in `logs/`.

* Model checkpoints in the corresponding Lightning log directory.

* Training point-cloud previews in `train_results/`.

* Evaluation results in `results/`.

* Validation metrics in `validation_metrics.txt`.

View TensorBoard logs with:

```bash
tensorboard --logdir logs
```

## Uploading to GitHub

Before uploading, consider excluding generated files and large binary dependencies from Git:

```text
__pycache__/
*.pyc
logs/
results/
train_results/
validation_metrics.txt
*.ckpt
*.pth
*.pt
*.whl
*.tar.bz2
```

The repository currently contains large local package files:

* `mamba_ssm-2.2.4+cu11torch2.1cxx11abiFALSE-cp39-cp39-linux_x86_64.whl`

* `pytorch3d-0.7.8-py39_cu118_pyt210.tar.bz2`

If you want to keep the GitHub repository lightweight, upload these files to a release page, cloud storage, or document their installation source instead of committing them directly.

## Citation

If you use this project in academic work, please cite the related paper or add citation information here.

## License

Add a license before publishing the repository. If you are unsure, common choices include MIT, Apache-2.0, and GPL-3.0.
