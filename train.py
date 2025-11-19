import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import json
import os


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """
    Обучает модель на одной эпохе.
    
    Args:
        model (nn.Module): Модель для обучения
        train_loader (DataLoader): Загрузчик тренировочных данных
        criterion: Функция потерь
        optimizer: Оптимизатор
        device: Устройство для вычислений
    
    Returns:
        tuple: (средние потери, точность на эпохе)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in tqdm(train_loader, desc='Training'):
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100.0 * correct / total
    
    return epoch_loss, epoch_acc


def evaluate(model, test_loader, criterion, device):
    """
    Оценивает модель на тестовом датасете.
    
    Args:
        model (nn.Module): Модель для оценки
        test_loader (DataLoader): Загрузчик тестовых данных
        criterion: Функция потерь
        device: Устройство для вычислений
    
    Returns:
        tuple: (средние потери, точность)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Testing'):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    test_loss = running_loss / len(test_loader)
    test_acc = 100.0 * correct / total
    
    return test_loss, test_acc


def train_model(model, train_loader, test_loader, epochs=20, learning_rate=0.001, device='cpu'):
    """
    Обучает модель заданное количество эпох.
    
    Args:
        model (nn.Module): Модель для обучения
        train_loader (DataLoader): Загрузчик тренировочных данных
        test_loader (DataLoader): Загрузчик тестовых данных
        epochs (int): Количество эпох обучения
        learning_rate (float): Скорость обучения
        device: Устройство для вычислений
    
    Returns:
        dict: История обучения с метриками
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }
    
    best_acc = 0.0
    
    for epoch in range(epochs):
        print(f'\nEpoch {epoch + 1}/{epochs}')
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        print(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%')
        print(f'Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%')
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'models/best_model.pth')
            print(f'Saved best model with accuracy: {best_acc:.2f}%')
    
    with open('results/training_history.json', 'w') as f:
        json.dump(history, f, indent=4)
    
    return history
