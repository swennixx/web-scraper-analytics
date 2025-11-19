import torch
from model import SimpleCNN
from dataset import load_cifar10_data
from train import train_model
from visualize import (plot_training_history, plot_confusion_matrix, 
                       visualize_predictions, generate_report)


def main():
    """
    Основная функция для запуска обучения и визуализации результатов.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    print('\n=== Загрузка данных ===')
    train_loader, test_loader, classes = load_cifar10_data(batch_size=128)
    print(f'Train samples: {len(train_loader.dataset)}')
    print(f'Test samples: {len(test_loader.dataset)}')
    
    print('\n=== Создание модели ===')
    model = SimpleCNN(num_classes=10)
    print(model)
    
    print('\n=== Обучение модели ===')
    history = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=20,
        learning_rate=0.001,
        device=device
    )
    
    print('\n=== Визуализация результатов ===')
    plot_training_history()
    
    model.load_state_dict(torch.load('models/best_model.pth'))
    model = model.to(device)
    
    plot_confusion_matrix(model, test_loader, classes, device)
    visualize_predictions(model, test_loader, classes, device)
    generate_report()
    
    print('\n=== Обучение завершено ===')
    print('Все результаты сохранены в папке results/')


if __name__ == '__main__':
    main()
