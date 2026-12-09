# Advanced Data Science 2026
## DS-UA-301 — NYU Paris

Sources for the *Advanced Data Science* course taught at NYU Paris in fall 2026.

Advanced methods in data science and neural networks.
Most case studies are drawn from healthcare and biomedical research; but the theory is domain-general.
Applications transfers to finance, industry, climate, etc.

Each week has a **lecture** (2.5h, slides/code along) and a **recitation** (1.5h, notebook), over 14.5 weeks.

### Kaggle competitions
- [Basic Deep Learning: fitting a noised 1D functions](https://www.kaggle.com/competitions/nyu-2026-fitting-a-1-d-1-d-function-with-deep-learning)
- [Classic Deep Learning: binary image classification](https://www.kaggle.com/competitions/nyu-2026-binary-classification-glasses-no-glasses)
- [Applied Deep Learning: activity classification](https://www.kaggle.com/competitions/nyu-2026-activity-recognition-from-phone-sensors);
[Recording tool](https://pauldubois98.github.io/AdcancedTopicsDataScience2026/kaggle-phone_sensor/recorder/)

### Sessions

- Session 1: What makes data science hard
    - Slides ([pptx](Course01/slides.pptx))
    - [Notebook](Course01/notebook.ipynb)
    - [Notebook solutions](Course01/notebook_solutions.ipynb)
- Session 2: Feature engineering and missing data
    - Slides ([pptx](Course02/slides.pptx))
    - Advanced slides ([pptx](Course02/slides-advanced.pptx))
    - [Notebook — backpropagation from scratch](Course02/numpy_backpropagation.ipynb)
    - [Notebook class — backpropagation from scratch](Course02/numpy_backpropagation-class.ipynb)
    - [Notebook solutions — backpropagation from scratch](Course02/numpy_backpropagation-solutions.ipynb)
- Session 3: Generalization, regularization and ensembles
    - Slides ([pptx](Course03/slides.pptx))
    - [Notebook — decision trees from scratch](Course03/numpy_trees.ipynb)
    - [Notebook class — decision trees from scratch](Course03/numpy_trees-class.ipynb)
    - [Notebook solutions — decision trees from scratch](Course03/numpy_trees-solutions.ipynb)
- Session 4: Evaluating clinical prediction models
    - Slides ([pptx](Course04/slides.pptx))
    - [Notebook — Boosting](Course04/boosting.ipynb)
    - [Notebook class — Boosting](Course04/boosting-class.ipynb)
    - [Notebook solutions — Boosting](Course04/boosting-solutions.ipynb)
- Session 5: Automatic Differentiation
    - Slides ([pptx](Course05/slides.pptx))
    - [Notebook — Numpy to PyTorch](Course05/numpy_to_torch.ipynb)
    - [Notebook class — Numpy to PyTorch](Course05/numpy_to_torch-class.ipynb)
    - [Notebook solutions — Numpy to PyTorch](Course05/numpy_to_torch-solutions.ipynb)
- Session 5 bis: Time Series
    - Slides ([pptx](CourseTS/slides1.pptx))
- Session 6: Evaluating clinical prediction models
    - Slides ([pptx](Course06/slides.pptx))
    - [Notebook — PyTorch practice](Course06/pytorch_practice.ipynb)
    - [Script - Download Food3 dataset](Course06/download_food3_script.py)
    - [Notebook class — PyTorch practice](Course06/pytorch_practice-solutions.ipynb.ipynb)
    - [Notebook solutions — PyTorch practice](Course06/pytorch_practice-solutions.ipynb.ipynb)
    - [Notebook — Batch, Optimizer, Loss](Course06/batch_optimizer_loss.ipynb)
    - [Notebook class — Batch, Optimizer, Loss](Course06/batch_optimizer_loss-class.ipynb)
    - [Notebook solutions — Batch, Optimizer, Loss](Course06/batch_optimizer_loss_solutions.ipynb)
- Session 07: Width vs Depth
    - Slides([pptx](Course07/slides.pptx))
    - [Live proof](https://pauldubois98.github.io/NeuralNetworkLiveProof)
    - [Notebook — Width vs Depth](Course07/width_vs_depth.ipynb)
    - [Notebook class — Width vs Depth](Course07/width_vs_depth-class.ipynb)
    - [Notebook solutions — Width vs Depth](Course07/width_vs_depth-solutions.ipynb)
    - [Kaggle: 1D -> 1D](https://www.kaggle.com/competitions/nyu-2026-fitting-a-1-d-1-d-function-with-deep-learning)
- Session 08: Continuous Bag Of Word (Guest lecture)
    - [Notebook - CBOW](Course08/cbow.ipynb)
    - [Notebook - CBOW with explainations](Course08/cbow-expl.ipynb)
    - [Notebook - Covariance](Course08/cov.ipynb)
- Session 09: Linear vs Convolutional
    - Slides([pptx](Course09/slides.pptx))
    - [Notebook — Linear vs Convolutional](Course09/linear_vs_conv.ipynb)
    - [Notebook class — Linear vs Convolutional](Course09/linear_vs_conv-class.ipynb)
    - [Notebook solutions — Linear vs Convolutional](Course09/linear_vs_conv-solutions.ipynb)
    - [Kaggle: binary image classification](https://www.kaggle.com/competitions/nyu-2026-binary-classification-glasses-no-glasses)
- Session 10: Recurrent Neural Networks
    - Slides([pptx](Course10/slides.pptx))
    - [Notebook — Predicting the next word with an RNN](Course10/rnn_next_word.ipynb)
    - [Notebook solutions — Predicting the next word with an RNN](Course10/rnn_next_word-solutions.ipynb)
- Session 11: Datasets & 1D Convolutions
    - Slides([pptx](Course11/slides.pptx))
    - [Notebook — 1D Convolutions](Course11/temporal_signal.ipynb)
    - [Notebook class — 1D Convolutions](Course11/temporal_signal-class.ipynb)
    - [Notebook solutions — 1D Convolutions](Course11/temporal_signal-solutions.ipynb)
- Session 12: Segmentation & 3D U-nets
    - Slides([pptx](Course12/slides.pptx))
    - [Notebook — 3D Unet](Course12/unet_3D.ipynb)
    - [Notebook class — 3D Unet](Course12/unet_3D-class.ipynb)
    - [Notebook solutions — 3D Unet](Course12/unet_3D-solutions.ipynb)
- Session 13: Attention & Transformers
    - Slides([pptx](Course13/slides.pptx))
    - [Notebook — Recurrence vs Attention](Course13/attention_vs_rnn.ipynb)
    - [Notebook class — Recurrence vs Attention](Course13/attention_vs_rnn-class.ipynb)
    - [Notebook solutions — Recurrence vs Attention](Course13/attention_vs_rnn-solutions.ipynb)
- Session 14: Diffusion Models
    - Slides([pptx](Course14/slides.pptx))
    - [Practice — Image generation with ComfyUI](Course14/comfyui_practice.md) ([pdf](Course14/comfyui_practice.pdf))
    - [Practice solutions — Image generation with ComfyUI](Course14/comfyui_practice-solutions.md) ([pdf](Course14/comfyui_practice-solutions.pdf))

## Bonus notebooks
- [Notebook — SVM](CourseNB/numpy_svm.ipynb)
- [Notebook solutions — SVM](CourseNB/numpy_svm-solutions.ipynb)
- [Notebook — Letters RNN](CourseNB/characters_rnn.ipynb)
- [Notebook solutions — Letters RNN](CourseNB/characters_rnn-solutions.ipynb)
