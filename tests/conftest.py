import os

# Testler yerel modelleri yüklemez: tüm model çağrıları sahte nesnelerle değiştirilir.
os.environ.setdefault("LOCAL_WARMUP", "0")
os.environ.setdefault("GUARD_TOPIC", "0")  # yerel konu sınıflandırıcısı test_guard'da sahte skorla denenir
