import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_train_transforms():
    """
    Возвращает трансформации для тренировочного датасета с аугментацией.
    
    Returns:
        transforms.Compose: Композиция трансформаций для обучения
    """
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])


def get_test_transforms():
    """
    Возвращает трансформации для тестового датасета без аугментации.
    
    Returns:
        transforms.Compose: Композиция трансформаций для тестирования
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])


def load_cifar10_data(batch_size=128):
    """
    Загружает датасет CIFAR-10 и создает загрузчики данных.
    
    Args:
        batch_size (int): Размер батча
    
    Returns:
        tuple: (train_loader, test_loader, classes)
    """
    train_transforms = get_train_transforms()
    test_transforms = get_test_transforms()
    
    train_dataset = datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=train_transforms
    )
    
    test_dataset = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=test_transforms
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    
    classes = ('plane', 'car', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')
    
    return train_loader, test_loader, classes
