import torch
from torch import nn
from torch.utils.data import DataLoader

from torchvision.datasets import CIFAR100
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

from tltorch import FactorizedConv, FactorizedLinear

import gc

ModelLayers = list[tuple[str, nn.Module, nn.Module]]


def get_cifar100_data(path: str, batch_size: int, train: bool, seed: int = 77) -> DataLoader:
    '''
        Obtaining CIFAR100 training or test dataset
        Preprocessing is taken from https://github.com/Amirali-SoltaniRad/cifar100-classification
    '''
    torch.manual_seed(seed)

    if train:
        transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
            transforms.RandomGrayscale(0.2),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1)),
            transforms.RandomPerspective(0.5, 0.2),
            transforms.GaussianBlur(3, (0.1, 0.2)),
            transforms.ToTensor(),
            transforms.Normalize((0.5071,0.4867,0.4408),(0.2675,0.2565,0.2761)),
            transforms.RandomErasing(0.3, (0.05, 0.2))
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize((0.5071,0.4867,0.4408),(0.2675,0.2565,0.2761))
        ])

    dataset = CIFAR100(path, train=train, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True if train else False)

    return dataloader


def get_posttrained_resnet50(path: str):
    '''
        Loading scales of ResNet50 model fine-tuned for CIFAR100
        https://github.com/Amirali-SoltaniRad/cifar100-classification
    '''
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 100)

    state_dict = torch.load(path + r'\model_checkpoint.pth', weights_only=False, map_location='cpu')
    model.load_state_dict(state_dict["model_state_dict"])

    return model


def get_conv_and_linear_model_layers(model: nn.Module) -> list:
    '''
        Getting references to all convolutional and linear layers of the model
        in the form: [(layer_name, layer, parent_layer), ...]
    '''
    
    res_list = list()
    modules = model.named_children()

    for name, module in modules:
        if len(list(module.children())) != 0:
            res_list += get_conv_and_linear_model_layers(module) # adding a list of sublayers

        else:
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                res_list.append((name, module, model)) # tuple of form: (layer_name, layer, parent_layer)

    return res_list


def decompose_conv_or_linear_layer(model_layers: ModelLayers, idx: int, rank: float | int, factorization: str):
    '''
        Decomposition of convolutional or linear layer by index
    '''

    # Replacing a layer in model using link
    if isinstance(model_layers[idx][1], nn.Conv2d):
        setattr(model_layers[idx][2],
                model_layers[idx][0],
                FactorizedConv.from_conv(
                        model_layers[idx][1],
                        rank=rank,
                        factorization=factorization if factorization != 'TT' else 'tt',
                        decompose_weights=True, # decomposition that approximates original tensor
                        implementation='reconstructed' # using decomposed convolution with original tensor restored during forward pass
                    ))
        
    elif isinstance(model_layers[idx][1], nn.Linear):
        setattr(model_layers[idx][2],
                model_layers[idx][0],
                FactorizedLinear.from_linear(
                    model_layers[idx][1],
                    rank=rank,
                    factorization=factorization if factorization != 'TT' else 'blocktt',
                    implementation='reconstructed'
                ))
        

def decompose_layers(model_layers: ModelLayers, indexes: list[int], rank: float | int, factorization: str):
    '''
        Decomposition of multiple convolutional or linear layers by index
    '''

    for idx in indexes:
        decompose_conv_or_linear_layer(model_layers, idx, rank, factorization)


def get_metrics(model: nn.Module, data: DataLoader) -> dict:
    '''
        Calculating model performance metrics on dataset
    '''
    
    model.cuda()

    metrics = {
        'parameters': sum([params.numel() for params in model.parameters()]),
        'acc_top1': None,
        'acc_top5': None,
        'time': None,
        'peak_memory': None
    }

    time_list = []
    count_true_top1 = 0
    count_true_top5 = 0
    count_samples = 0

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # Warm-up start
    with torch.no_grad():
        for images, labels in data:
            images, labels = images.cuda(), labels.cuda()
            _ = model(images)

    # Direct measurements
    with torch.no_grad():
        
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        for images, labels in data:
            images, labels = images.cuda(), labels.cuda()

            start.record()
            outputs = model(images)
            end.record()

            torch.cuda.synchronize()

            time_list.append(start.elapsed_time(end))

            preds_top1 = torch.topk(outputs, k=1, dim=1)[1]
            preds_top5 = torch.topk(outputs, k=5, dim=1)[1]

            count_true_top1 += sum([labels[i] in preds_top1[i] for i in range(len(labels))])
            count_true_top5 += sum([labels[i] in preds_top5[i] for i in range(len(labels))])

            count_samples += len(labels)

    peak_memory = torch.cuda.max_memory_allocated() # peak memory in bytes

    # Calculation of final values
    metrics['acc_top1'] = count_true_top1 / count_samples * 100 # accuracy top-1 (%)
    metrics['acc_top5'] = count_true_top5 / count_samples * 100 # accuracy top-5 (%)

    metrics['time'] = sum(time_list) / len(time_list) # average batch time in milliseconds
    metrics['peak_memory'] = peak_memory / 1024 ** 3 # Gb

    return metrics