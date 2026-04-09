# 🌱 Plant Disease Recognition - Model Training Guide

This guide will help you train your own plant disease recognition models using your dataset.

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Quick Start](#quick-start)
3. [Training Options](#training-options)
4. [Dataset Preparation](#dataset-preparation)
5. [Advanced Training](#advanced-training)
6. [Troubleshooting](#troubleshooting)

## 🔧 Prerequisites

### Required Software
- **Python 3.8+** - [Download here](https://python.org)
- **TensorFlow 2.10+** - Will be installed automatically
- **8GB+ RAM** - Recommended for training
- **5GB+ free disk space** - For models and datasets

### Install Dependencies

```bash
# Option 1: Install training dependencies
pip install -r training_requirements.txt

# Option 2: Install minimal requirements
pip install tensorflow matplotlib numpy pillow scikit-learn
```

## 🚀 Quick Start

### Method 1: Double-Click Training (Windows)
1. Double-click `train_model.bat`
2. Choose your training option (1-5)
3. Wait for training to complete
4. Your model will be saved as `trained_model.keras`

### Method 2: Command Line
```bash
# Quick training with default settings
python quick_train.py

# Custom training
python quick_train.py --epochs 30 --architecture vgg16 --pretrained
```

### Method 3: Advanced Training
```bash
# Full control over training parameters
python train_model.py --architecture resnet50 --epochs 50 --pretrained --fine_tune
```

## 🏗️ Training Options

### 1. Quick Training (Recommended for beginners)
- **Architecture**: Custom CNN
- **Epochs**: 25
- **Time**: ~30-60 minutes
- **Accuracy**: Good for most cases

```bash
python quick_train.py --epochs 25
```

### 2. Transfer Learning (Recommended for best results)
- **Architecture**: VGG16/ResNet50/MobileNetV2
- **Pretrained**: ImageNet weights
- **Epochs**: 30-50
- **Time**: ~45-90 minutes
- **Accuracy**: Excellent

```bash
# VGG16 (Balanced performance)
python quick_train.py --architecture vgg16 --pretrained --epochs 30

# ResNet50 (Best accuracy)
python quick_train.py --architecture resnet50 --pretrained --epochs 50

# MobileNetV2 (Fastest)
python quick_train.py --architecture mobilenetv2 --pretrained --epochs 30
```

### 3. Custom Training
Specify your own parameters:

```bash
python train_model.py \
    --architecture custom \
    --epochs 100 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --img_size 224 \
    --optimizer adam
```

## 📁 Dataset Preparation

### Current Dataset Structure
Your dataset should be in the `Plant_Disease_Dataset` folder:

```
Plant_Disease_Dataset/
├── Apple___Apple_scab/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── Apple___Black_rot/
│   ├── image1.jpg
│   └── ...
├── Apple___healthy/
│   └── ...
└── [other disease classes]/
    └── ...
```

### Dataset Requirements
- **Format**: JPG, PNG, or other common image formats
- **Size**: At least 50 images per class (more is better)
- **Resolution**: Any size (will be resized to 128x128 or 224x224)
- **Classes**: Each folder = one disease class

### Adding New Classes
1. Create a new folder in `Plant_Disease_Dataset/`
2. Name it: `PlantName___DiseaseName` (e.g., `Tomato___Bacterial_spot`)
3. Add images to the folder
4. Retrain the model

## 🎯 Training Parameters Explained

### Architecture Options
| Architecture | Speed | Accuracy | Size | Best For |
|-------------|-------|----------|------|----------|
| `custom` | ⭐⭐⭐ | ⭐⭐ | Small | Learning/Testing |
| `mobilenetv2` | ⭐⭐⭐ | ⭐⭐⭐ | Small | Mobile/Edge devices |
| `vgg16` | ⭐⭐ | ⭐⭐⭐⭐ | Medium | Balanced performance |
| `resnet50` | ⭐ | ⭐⭐⭐⭐⭐ | Large | Best accuracy |
| `efficientnet` | ⭐⭐ | ⭐⭐⭐⭐⭐ | Medium | Modern/Efficient |

### Key Parameters
- **`--epochs`**: Number of training cycles (25-100)
- **`--batch_size`**: Images processed together (16-64)
- **`--learning_rate`**: How fast the model learns (0.0001-0.01)
- **`--pretrained`**: Use weights from ImageNet (recommended)
- **`--fine_tune`**: Update pretrained layers (for advanced users)

## 📊 Understanding Training Output

### Training Metrics
- **Accuracy**: Percentage of correct predictions
- **Loss**: How "wrong" the model is (lower is better)
- **Val_accuracy**: Accuracy on validation data
- **Top_3_accuracy**: Correct answer in top 3 predictions

### Good Training Signs ✅
- Validation accuracy increasing
- Loss decreasing
- No huge gap between training and validation metrics

### Warning Signs ⚠️
- Validation accuracy not improving (add more data)
- Large gap between training and validation (overfitting)
- Loss not decreasing (try lower learning rate)

## 📈 After Training

### Files Created
- `trained_model.keras` - Your trained model (main)
- `models/` - Backup models with timestamps
- `plots/` - Training history graphs
- Model performance metrics

### Using Your Model
Your newly trained model will automatically replace the existing one and work with the Streamlit app immediately!

## 🛠️ Advanced Training Features

### Callbacks (Automatic)
- **Early Stopping**: Stops if no improvement
- **Model Checkpointing**: Saves best model
- **Learning Rate Reduction**: Adjusts learning rate

### Data Augmentation (Built-in)
- Rotation, flipping, zooming
- Improves model generalization
- Automatically applied during training

### Model Evaluation
- Accuracy metrics
- Confusion matrix
- Classification reports
- Training history plots

## 🔧 Troubleshooting

### Common Issues & Solutions

#### "No module named tensorflow"
```bash
pip install tensorflow
```

#### "Dataset not found"
- Ensure `Plant_Disease_Dataset` folder exists
- Check folder has subfolders with images

#### "Out of memory" error
- Reduce batch size: `--batch_size 16`
- Reduce image size: `--img_size 64`
- Close other applications

#### Training is very slow
- Use smaller model: `--architecture mobilenetv2`
- Reduce epochs: `--epochs 10`
- Enable GPU if available

#### Low accuracy
- Train longer: `--epochs 50`
- Use pretrained model: `--pretrained`
- Add more training data
- Use transfer learning

#### Model file corrupted
- Retrain the model
- Check disk space
- Use different save format

## 💡 Tips for Better Results

### Data Quality
- **High-quality images**: Clear, well-lit photos
- **Balanced dataset**: Similar number of images per class
- **Diverse images**: Different angles, lighting, backgrounds
- **Clean labels**: Correct folder names and classifications

### Training Strategy
1. **Start small**: 10 epochs to test setup
2. **Use pretrained**: Better starting point
3. **Monitor progress**: Watch accuracy and loss
4. **Save checkpoints**: Don't lose progress
5. **Experiment**: Try different architectures

### Performance Optimization
- **GPU Training**: Much faster if available
- **Batch Size**: Larger = faster, but uses more memory
- **Mixed Precision**: Faster training with newer GPUs
- **Data Pipeline**: Optimized data loading

## 📞 Getting Help

### If Training Fails
1. Check the error message carefully
2. Ensure all dependencies are installed
3. Verify dataset structure
4. Try with smaller parameters first
5. Check available disk space and memory

### Performance Issues
- Monitor system resources during training
- Use Task Manager to check CPU/Memory usage
- Consider training in smaller batches
- Use cloud platforms for heavy training

## 🎉 Success!

Once training completes successfully:

1. ✅ Your model is saved as `trained_model.keras`
2. ✅ Training plots show your model's performance
3. ✅ The Streamlit app will use your new model automatically
4. ✅ You can immediately test predictions!

**Happy Training! 🚀🌱**

---

*For more advanced features, check out the `train_model.py` script which offers full customization options.*