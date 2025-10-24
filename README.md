# Anime Face Generation with GANs

**Deep Learning for Generative AI**

![Anime Header](./images/anime.jpg)

## 🎯 Project Overview

This project demonstrates the implementation of a **Deep Convolutional Generative Adversarial Network (DCGAN)** to generate realistic anime-style character faces from random noise. Through adversarial training on 63,565 anime face images, the model learned to create novel character faces that capture the distinctive artistic style of anime illustration.

## 🏆 Key Achievements

✅ **End-to-End Implementation**: Built complete DCGAN architecture from scratch using PyTorch  
✅ **Successful Training**: Completed 50 epochs (9.85 hours on Apple M3 GPU) with stable convergence  
✅ **Quality Generation**: Produced 64×64 RGB anime faces with recognizable features  
✅ **Comprehensive Analysis**: Thorough EDA, preprocessing pipeline, and training documentation

## 📊 Results

### Real vs Generated Comparison

![Real vs Generated Images](./images/output.png)
_Top row: Real anime faces from dataset | Bottom row: Generated faces from trained model_

### Training Progression

![Generated Faces Evolution](./images/image_progression.png)
_Evolution of generated faces across training epochs showing quality improvement_

### Dataset Analysis

![Dataset Analysis](./images/dataset_analysis.png)
_Comprehensive exploratory data analysis of 63,565 anime face images_

## 🔧 Technical Specifications

### Architecture

- **Model**: Deep Convolutional GAN (DCGAN)
- **Generator**: 12,705,536 parameters (transposed convolutions)
- **Discriminator**: 11,036,160 parameters (convolutional layers)
- **Total Parameters**: 23,741,696
- **Image Resolution**: 64×64 RGB

### Training Configuration

- **Dataset**: 63,565 anime face images (~400 MB)
- **Epochs**: 50
- **Batch Size**: 128
- **Optimizer**: Adam (learning rate: 0.0002, β₁: 0.5)
- **Training Time**: 591 minutes (9.85 hours)
- **Hardware**: Apple M3 GPU (MPS backend)
- **Processing Speed**: ~81 images/second

### Key Techniques

- **Label Smoothing** (0.9/0.1) to prevent mode collapse
- **Batch Normalization** for training stability
- **Proper Weight Initialization** (DCGAN guidelines)
- **Data Augmentation** (horizontal flips, color jitter)

## 📁 Project Structure

```
gan/
├── anime-face.ipynb          # Main Jupyter notebook with full analysis
├── README.md                 # This file
├── images/                   # Visualizations and outputs
│   ├── anime.jpg            # Header image
│   ├── output.png           # Real vs generated comparison
│   ├── generated faces.png  # Training progression
│   ├── dataset_analysis.png # EDA visualizations
│   └── sample_images.png    # Dataset samples
└── data/                     # Dataset directory (not included)
    └── images/              # 63,565 anime face images
```

## 🚀 Getting Started

### Prerequisites

```bash
python >= 3.8
torch >= 2.0
torchvision
pillow
numpy
matplotlib
seaborn
```

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/gan.git
cd gan

# Install dependencies
pip install torch torchvision pillow numpy matplotlib seaborn

# Download the Anime Face Dataset
# Place images in data/images/ directory
```

### Running the Project

```bash
# Open Jupyter Notebook
jupyter notebook anime-face.ipynb

# Or convert to Python script
jupyter nbconvert --to python anime-face.ipynb
python anime-face.py
```

## 📈 Training Results

### Loss Metrics

- **Final Generator Loss**: 5.13
- **Final Discriminator Loss**: 1.20
- **Training Stability**: Achieved healthy GAN equilibrium
- **Mode Collapse**: Successfully prevented through label smoothing

### Performance Metrics

- **Discriminator Score on Real Images**: 0.47 ± 0.03
- **Discriminator Score on Fake Images**: 0.10 ± 0.02
- **Separation**: 0.37 (moderate - typical for GANs)

## 🎓 Key Learnings

### What Worked Well

✅ Label smoothing dramatically improved training stability  
✅ Batch normalization essential for convergence  
✅ DCGAN architecture guidelines prevent common pitfalls  
✅ Apple M3 GPU (MPS) provides 6x speedup vs CPU

### Challenges Overcome

⚠️ **Mode Collapse**: Prevented through label smoothing (0.9/0.1)  
⚠️ **Discriminator Dominance**: Balanced via proper learning rates  
⚠️ **Training Instability**: Solved with BatchNorm and weight initialization

### Limitations

- 64×64 resolution limits fine detail quality
- 50 epochs sufficient for stability but more could refine details
- No quantitative metrics (FID, IS) calculated
- Single domain (anime faces only)

## 🔮 Future Improvements

### Short-Term (1-2 weeks)

- [ ] Extend training to 100-200 epochs for detail refinement
- [ ] Implement Inception Score (IS) and FID metrics
- [ ] Experiment with different architectures (SAGAN, Progressive GAN)
- [ ] Create Streamlit/Gradio web demo

### Long-Term (1-3 months)

- [ ] Upgrade to 128×128 or 256×256 resolution
- [ ] Implement conditional GAN (control hair/eye color, expressions)
- [ ] Try StyleGAN2 architecture for photorealistic results
- [ ] Deploy as interactive web application

## 📚 References

- **DCGAN Paper**: [Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434) (Radford et al., 2015)
- **Original GAN**: [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) (Goodfellow et al., 2014)
- **Dataset**: [Anime Face Dataset](https://www.kaggle.com/datasets/splcher/animefacedataset) (Kaggle)

## 🛠️ Technologies Used

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)

- **Deep Learning**: PyTorch, torchvision
- **Data Processing**: NumPy, PIL
- **Visualization**: Matplotlib, Seaborn
- **Computing**: Apple M3 GPU (MPS backend)

## 📬 Contact

For questions, suggestions, or collaboration opportunities, please reach out through GitHub issues or direct contact.

📩 **Email**: [john@johnpospisil.com](mailto:john@johnpospisil.com)  
🐦 **Twitter/X**: [@audiofreak7](https://x.com/audiofreak7)  
🔗 **LinkedIn**: [John Pospisil](https://www.linkedin.com/in/johnpospisil/)

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Anime Face Dataset creators
- PyTorch team for excellent deep learning framework
- DCGAN paper authors for architectural guidelines
- Header image by [luxurygraphics](https://pixabay.com/users/luxurygraphics-47179803/) from Pixabay

---

⭐ **Star this repository** if you found it helpful!

📧 **Questions?** Feel free to open an issue or reach out directly.
