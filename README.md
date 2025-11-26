# Satellite Image Analysis for TIR Detection

## Project Overview
This project focuses on analyzing satellite images to detect Thermal Infrared (TIR) signatures. It includes machine learning models for image processing and a Streamlit-based web interface for interactive visualization and analysis.

## Dataset
- **Source**: [ISRO SIH Dataset](https://www.sac.gov.in/files/sih/ps-03-data.pdf)
- **Type**: Satellite Imagery (Optical RGB + Thermal Infrared)
- **Format**: GeoTIFF (.tif) for raw data
- **Contents**: High-resolution optical and thermal infrared satellite images

### Dataset Splitting
We provide a script to preprocess and split the dataset into training, validation, and test sets. The script performs the following operations:

1. **Input**: Raw GeoTIFF files from the dataset
2. **Processing**:
   - Normalizes image bands
   - Creates low-resolution thermal images (for super-resolution tasks)
   - Splits data into train/validation/test sets (70%/15%/15%)
   - Saves processed images in appropriate directories

#### Running the Splitting Script

1. **Prerequisites**:
   - Install required packages: `pip install rasterio opencv-python scikit-learn`
   - Download the dataset and update the `DATA_DIR` in `split_code/split.py`

2. **Directory Structure**:
   ```
   isro_dataset/
   └── ssl4eo_l_oli_tirs_toa_benchmark/
       ├── *.tif (raw GeoTIFF files)
   ```

3. **Run the script**:
   ```bash
   cd split_code
   python split.py
   ```

4. **Output Structure**:
   ```
   processed_dataset_final/
   ├── train/
   │   ├── Optical_RGB/
   │   ├── GT_thermal/
   │   └── LR_thermal/
   ├── val/
   │   ├── Optical_RGB/
   │   ├── GT_thermal/
   │   └── LR_thermal/
   └── test/
       ├── Optical_RGB/
       ├── GT_thermal/
       └── LR_thermal/
   ```

5. **Customization**:
   - Modify `SR_SCALE` in `split.py` to change the super-resolution scale factor
   - Adjust the train/val/test split ratio in the script if needed

## Project Structure
```
.
├── interface/           # Web interface components
├── models/              # Machine learning models and training code
├── split_code/          # Code for data splitting and preprocessing
└── split_dataset/       # Dataset split into training and testing
```

## Model 8: FusionSRNet for Satellite Image Enhancement

### Key Features
- **Super-Resolution**: Enhances the resolution of satellite images
- **TIR Analysis**: Specialized for Thermal Infrared (TIR) image processing
- **Interactive UI**: User-friendly web interface powered by Streamlit
- **Performance Metrics**: Includes PSNR, SSIM, and MSE calculations
- **Model Architecture**: Based on FusionSRNet for optimal image fusion and super-resolution

### Prerequisites for Model 8
- Python 3.8+
- CUDA-enabled GPU (recommended) for faster inference
- At least 8GB RAM
- 2GB free disk space for model weights and temporary files

## Getting Started

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Git (for cloning the repository)
- CUDA-compatible GPU (recommended for faster inference)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/SuyashGargote/TIR_SIH_ISRO_DATASET.git
   cd TIR_SIH_ISRO_DATASET
   ```

2. **Create a virtual environment (recommended)**:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate  # On Windows
   # or
   source venv/bin/activate  # On Linux/Mac
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Running Model 8 (FusionSRNet)

### Step 1: Setup Environment
1. Navigate to the model directory:
   ```bash
   cd models/model8
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   
   > **Note**: If you encounter any version conflicts, consider using a virtual environment.

### Step 2: Run the Streamlit Application
1. Navigate to the Streamlit app directory:
   ```bash
   cd interface/app
   ```

2. Start the Streamlit server:
   ```bash
   streamlit run streamlit_app.py
   ```

3. Access the application:
   - The application will automatically open in your default web browser at `http://localhost:8501`
   - If it doesn't open automatically, manually navigate to the URL shown in the terminal

### Using the Application
1. **Upload Images**:
   - Click on "Browse files" to upload your satellite/TIR images
   - Supported formats: JPG, PNG, TIFF
   - For best results, use images with dimensions that are multiples of 32

2. **Processing**:
   - The model will automatically process the uploaded images
   - Processing time depends on image size and available hardware
   - A progress bar will show the processing status

3. **View Results**:
   - **Original vs Enhanced**: Side-by-side comparison of input and output
   - **Performance Metrics**: PSNR, SSIM, and MSE values for quality assessment
   - **Download**: Save the enhanced images directly from the interface

### Advanced Options
- **Batch Processing**: Upload multiple images at once for batch processing
- **Model Parameters**: Adjust model parameters through the sidebar (if enabled in the interface)
- **Visualization**: Toggle between different visualization modes for better analysis

### Troubleshooting
- **CUDA Out of Memory**: Try reducing the batch size or input image dimensions
- **Import Errors**: Ensure all dependencies are installed with the correct versions
- **Slow Performance**: Enable GPU acceleration if available or reduce image dimensions

### Model Specifications
- **Framework**: PyTorch
- **Input Channels**: 3 (RGB) or 1 (Grayscale)
- **Output**: Enhanced super-resolution image
- **Supported Resolutions**: Flexible, but optimal for 256x256 to 1024x1024 pixels

## Contributing
Contributions are welcome! Please feel free to submit a Pull Request.


## Contact
Suyash Gargote - suyashgargote26@gmail.com
