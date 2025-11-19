import matplotlib.pyplot as plt
import json
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


def plot_training_history(history_path='results/training_history.json'):
    """
    Визуализирует историю обучения модели.
    
    Args:
        history_path (str): Путь к файлу с историей обучения
    """
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    ax1.plot(epochs, history['test_loss'], 'r-', label='Test Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Test Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy')
    ax2.plot(epochs, history['test_acc'], 'r-', label='Test Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Test Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('results/training_history.png', dpi=300, bbox_inches='tight')
    print('Training history plot saved to results/training_history.png')
    plt.close()


def plot_confusion_matrix(model, test_loader, classes, device):
    """
    Строит матрицу ошибок для модели.
    
    Args:
        model (nn.Module): Обученная модель
        test_loader (DataLoader): Загрузчик тестовых данных
        classes (list): Список названий классов
        device: Устройство для вычислений
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print('Confusion matrix saved to results/confusion_matrix.png')
    plt.close()
    
    report = classification_report(all_labels, all_preds, target_names=classes)
    print('\nClassification Report:')
    print(report)
    
    with open('results/classification_report.txt', 'w') as f:
        f.write(report)


def visualize_predictions(model, test_loader, classes, device, num_images=16):
    """
    Визуализирует предсказания модели на случайных изображениях.
    
    Args:
        model (nn.Module): Обученная модель
        test_loader (DataLoader): Загрузчик тестовых данных
        classes (list): Список названий классов
        device: Устройство для вычислений
        num_images (int): Количество изображений для визуализации
    """
    model.eval()
    
    images, labels = next(iter(test_loader))
    images = images[:num_images]
    labels = labels[:num_images]
    
    with torch.no_grad():
        outputs = model(images.to(device))
        _, predictions = outputs.max(1)
        predictions = predictions.cpu()
    
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.ravel()
    
    for idx in range(num_images):
        img = images[idx].numpy().transpose(1, 2, 0)
        img = img * 0.5 + 0.5
        img = np.clip(img, 0, 1)
        
        axes[idx].imshow(img)
        axes[idx].axis('off')
        
        true_label = classes[labels[idx]]
        pred_label = classes[predictions[idx]]
        color = 'green' if labels[idx] == predictions[idx] else 'red'
        axes[idx].set_title(f'True: {true_label}\nPred: {pred_label}', 
                           color=color, fontsize=9)
    
    plt.tight_layout()
    plt.savefig('results/predictions.png', dpi=300, bbox_inches='tight')
    print('Predictions visualization saved to results/predictions.png')
    plt.close()


def generate_report(history_path='results/training_history.json'):
    """
    Генерирует текстовый отчет с результатами обучения.
    
    Args:
        history_path (str): Путь к файлу с историей обучения
    """
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    best_train_acc = max(history['train_acc'])
    best_test_acc = max(history['test_acc'])
    final_train_loss = history['train_loss'][-1]
    final_test_loss = history['test_loss'][-1]
    
    report = f"""
=== ОТЧЕТ О РЕЗУЛЬТАТАХ ОБУЧЕНИЯ ===

Количество эпох: {len(history['train_loss'])}

Лучшая точность на тренировочном датасете: {best_train_acc:.2f}%
Лучшая точность на тестовом датасете: {best_test_acc:.2f}%

Финальные потери на тренировочном датасете: {final_train_loss:.4f}
Финальные потери на тестовом датасете: {final_test_loss:.4f}

Финальная точность на тренировочном датасете: {history['train_acc'][-1]:.2f}%
Финальная точность на тестовом датасете: {history['test_acc'][-1]:.2f}%

Графики обучения сохранены в: results/training_history.png
Матрица ошибок сохранена в: results/confusion_matrix.png
Примеры предсказаний сохранены в: results/predictions.png
"""
    
    print(report)
    
    with open('results/training_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print('Report saved to results/training_report.txt')
