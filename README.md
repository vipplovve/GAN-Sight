# 👁️ GAN-Sight: Multi-Stage Generative Platform for Visual Analysis

## 💡 Project Overview
**GAN-Sight** is a sophisticated, research-oriented deep learning platform that implements a sequential pipeline of **three distinct Generative Adversarial Networks (GANs)** to perform visual enhancement, translation, and automated anomaly detection.

It demonstrates how a multi-stage generative process can create a robust environment for detecting anomalies in high-resolution, synthesized images.

---

## ⚙️ The Core Pipeline
The system automatically processes a low-fidelity input image through the following three stages in an end-to-end flow:

1.  **Stage 1: Image Translation (Pix2Pix GAN)**: Translates the low-fidelity input (e.g., a sketch) into a photorealistic image.
    * *Generator:* U-Net architecture.
    * *Discriminator:* PatchGAN for local realism.
2.  **Stage 2: Image Super-Resolution (ESRGAN)**: Upscales the translated image to a higher resolution, "hallucinating" fine-grained details.
    * *Generator:* Residual-in-Residual Dense Blocks (RRDBs).
    * *Discriminator:* Relativistic GAN (RaGAN) for stable training.
3.  **Stage 3: Anomaly Detection (GANomaly)**: Takes the final enhanced image and evaluates it for anomalies.
    * Trained exclusively on "normal" images.
    * Uses reconstruction error to generate an **anomaly score and heatmap**, localizing the flaw.

---

## ✨ Key Capabilities
* **Creative Translation:** Transforms low-fidelity inputs (sketches, diagrams) into detailed, photorealistic images.
* **Image Enhancement:** Automatic quality improvement through super-resolution, resulting in sharper and richer visuals.
* **Automated Integrity Check:** Provides a final high-resolution image with an **overlaid heatmap**, highlighting detected anomalies or flaws.

---

## 🎯 Use Cases
This project explores potential solutions for real-world problems:
* **Manufacturing Quality Control:** Automating product defect inspection.
* **Architectural Design:** Translating simple sketches into photorealistic renderings for flaw checks.
* **Digital Forensics:** Enhancing low-quality media for inconsistency and tampering verification.

---

## 🚀 Future Scope
* Investigate a single, multi-task GAN to perform all three steps simultaneously.
* Optimize the models for real-time application (e.g., live security feeds).
* Apply the multi-stage pipeline concept to other data types, such as video or 3D models.

## References

[1] I. J. Goodfellow et al., “Generative Adversarial Networks,” Arxiv, Jun. 2014, doi: https://doi.org/10.48550/arxiv.1406.2661.

[2] X. Mao, Q. Li, H. Xie, R. Y. K. Lau, Z. Wang, and S. P. Smolley, “Least Squares Generative Adversarial Networks,” arXiv.org, Apr. 05, 2017. https://arxiv.org/abs/1611.04076

[3] J. C. Johnson, Alexandre Alahi, and L. Fei-Fei, “Perceptual Losses for Real-Time Style Transfer and Super-Resolution,” arXiv (Cornell University), Mar. 2016, doi: https://doi.org/10.48550/arxiv.1603.08155.

[4] Zhou Wang, A. C. Bovik, H. R. Sheikh and E. P. Simoncelli, "Image quality assessment: from error visibility to structural similarity," in IEEE Transactions on Image Processing, vol. 13, no. 4, pp. 600-612, April 2004, doi: https://doi.org/10.1109/TIP.2003.819861.

[5] X. Wang et al., “ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks,” Sep. 2018, doi: https://doi.org/10.48550/arxiv.1809.00219.

[6] Federico Di Mattia, P. Galeone, Michele De Simoni, and E. Ghelfi, “A Survey on GANs for Anomaly Detection,” arXiv (Cornell University), Jan. 2019, doi: https://doi.org/10.48550/arxiv.1906.11632.

[7] A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” arXiv (Cornell University), Dec. 2019, doi: https://doi.org/10.48550/arxiv.1912.01703.

‌

