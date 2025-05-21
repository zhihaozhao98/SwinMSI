# MSI Super-Resolution Reconstruction

A deep learning-based tool for Mass Spectrometry Imaging (MSI) data super-resolution using an enhanced U-Net architecture.

## Features

- Enhanced U-Net architecture with attention mechanisms and edge enhancement modules
- Multiple loss functions: MSE, SSIM, edge-aware, and frequency-domain loss
- Various normalization strategies: patch-level, image-level, channel-level, batch-level, and mixed normalization
- Efficient data processing: ImzML format support, multi-channel batch processing, memory optimization
- Flexible training strategies: early stopping, learning rate scheduling, multi-scale training
- Complete data processing pipeline: preprocessing, save/load optimization, data augmentation
- Detailed training monitoring and evaluation metrics

## Installation Requirements

```bash
# Core dependencies
pip install torch numpy matplotlib tqdm scikit-image pyimzml

# Optional dependencies (for advanced image processing)
pip install scipy
```

## Project Structure

```
.
├── models/                  # Model definitions
│   ├── __init__.py         # Model package initialization
│   ├── unet.py             # U-Net model implementation
│   └── attention.py        # Attention mechanism modules
├── data_utils/              # Data processing utilities
│   ├── dataset.py          # Dataset class definitions
│   ├── imzml_processing.py # ImzML file processing
│   └── patch_operations.py # Image patch operations
├── main.py                  # Main program entry
├── training.py              # Training functions
├── losses.py                # Loss function definitions
├── config.py                # Configuration parameters
└── __init__.py              # Package initialization
```

## Usage

### 1. Configure Parameters

Modify the `config.py` file to adapt to your data and requirements:

```python
# Path configuration
IMZML_FOLDER = "path_to_your_imzML_folder"
REF_MZ_FILE = "path_to_reference_mz_values"
LR_SUFFIX = "_downsampled_2_average.imzML"  # Low-resolution file suffix

# Data processing configuration
DOWNSAMPLE_FACTOR = 2  # Downsampling factor
PATCH_SIZE_LR = 32     # Low-resolution patch size
```

### 2. Run the Program

```bash
python main.py
```

The program will prompt you to choose a data loading method:

- Load from preprocessed data
- Reprocess data

### 3. Training Flow

The program will automatically:

- Load and process ImzML data
- Create training, validation, and test datasets
- Initialize and train the model
- Save the best model and training results
- Evaluate model performance on the test set

## Model Architecture

This project uses an enhanced U-Net architecture with the following improvements:

- **Multi-scale Feature Fusion**: Integrates features from different levels
- **Non-local Attention Module**: Captures global context information
- **Global Context Awareness**: Enhances the model's global understanding
- **Edge Enhancement Module**: Improves edge detail reconstruction
- **Dropout Regularization**: Improves model generalization
- **GroupNorm Normalization**: Better suited for small batch training

## Loss Functions

The project implements a combination of loss functions:

```python
def compute_loss(pred, target, loss_type='comprehensive'):
    if loss_type == 'comprehensive':
        # Combine multiple loss functions
        mse_loss = F.mse_loss(pred, target)
        ssim_loss = pytorch_ssim_loss(pred, target)
        edge_loss = edge_aware_loss(pred, target, edge_weight=5.0)
        freq_loss = frequency_loss(pred, target)

        # Balance weights of different losses
        return 0.5 * mse_loss + 0.2 * ssim_loss + 0.2 * edge_loss + 0.1 * freq_loss
```

## Data Processing Workflow

- **ImzML Loading**: Load MSI data from ImzML files into data cubes
- **Dimension Adjustment**: Ensure HR/LR data dimensions meet super-resolution requirements
- **Patch Extraction**: Extract image patches using overlapping strategy
- **Data Filtering**: Remove invalid or low-quality patches
- **Normalization**: Apply various normalization strategies
- **Data Augmentation**: Random rotation, flipping, contrast adjustment, noise addition

## Training Optimization Strategies

- **Early Stopping**: Prevent overfitting
- **Learning Rate Scheduling**: Adaptively adjust learning rate
- **Multi-scale Training**: Enhance model adaptability to different scales
- **Comprehensive Loss Function**: Balance pixel-level accuracy and perceptual quality
- **Batch Normalization Options**: Handle data with different intensity ranges

## Preprocessed Data Saving and Loading

For efficiency, the project supports saving and loading preprocessed data:

```python
# Save preprocessed data
dataset.save_processed_data(save_path)

# Load preprocessed data
dataset.load_processed_data(load_path)
```

## Example Results

Training will generate:

- Training and validation loss curve plots
- Best model weights file
- Detailed training logs

## Contribution Guidelines

Issue reports and improvement suggestions are welcome. To contribute code, please follow these steps:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgements

Thanks to everyone who provided support and suggestions for this project, especially the researchers in the Mass Spectrometry Imaging field for their valuable feedback.
