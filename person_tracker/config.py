# Rozdzielczość wejściowa sieci podzielna przez 32
IMG_WIDTH = 320
IMG_HEIGHT = 320

# Rozmiar siatki wyjściowej
GRID_W = IMG_WIDTH // 32   # 10
GRID_H = IMG_HEIGHT // 32  # 10

# Flaga: True jeśli model zwraca surowe logity
MODEL_OUTPUT_IS_LOGITS = True

# Normalizacja wejścia wewnątrz adaptera (dataset i detector zawsze podają RGB w [0.0, 1.0])
USE_IMAGENET_NORM = True

# Trening
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3