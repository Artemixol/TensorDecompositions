# TensorDecompositions

## Abstract

Algebra provides an extensive framework for solving problems in various fields. In particular, tensor algebra, represented by tensor decompositions, finds application in the task of neural network compression. Using the ResNet50 model [fine-tuned](https://github.com/Amirali-SoltaniRad/cifar100-classification) on CIFAR100 dataset, we have demonstrated that Tucker decomposition and tensor train can effectively compress neural networks and reduce the memory footprint of tensors by several orders of magnitude. However, the loss in accuracy requires further training and proper selection of training parameters.

The weights of trained models are available on [HuggingFace](https://huggingface.co/Artemixol/TensorDecompositions).

## Project structure

```
TensorDecompositions
|--csv_data                  # model performance metrics in csv format
|--models                    # original and decomposed models
|--src
   |--utils.py               # auxiliary module
   |--Experiments.ipynb      # experiments to study tensor decompositions for compressing model weights
```