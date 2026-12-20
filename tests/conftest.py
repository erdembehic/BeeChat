import os

# Testler yerel modelleri yüklemez: tüm model çağrıları sahte nesnelerle değiştirilir.
os.environ.setdefault("LOCAL_WARMUP", "0")
