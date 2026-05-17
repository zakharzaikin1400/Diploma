multimodal_vae_project/
├── config.py                # Параметры модели и данных
├── data_generation.py       # Генерация  данных
├── models/
│   ├── __init__.py
│   ├── vae.py               # Классы VAE (StandardVAE, RobustVAE)
│   └── aggregator.py        # Класс AttentionAggregator
├── utils.py                 # Вспомогательные функции (метрики, визуализация)
└── train.py                 # Cкрипт обучения и оценки