# AgriScan Mobile (Flutter)

Application mobile Flutter connectée à l'API REST FastAPI AgriScan (`backend/main.py`).

## Lancer le projet Flutter (sur une machine avec Flutter SDK installé)

```bash
cd mobile_flutter
flutter create . --platforms=android
flutter pub get
flutter run
```

## Configuration de l'URL de l'API
Modifiez `lib/config/api_config.dart` :
- **Émulateur Android :** `http://10.0.2.2:8000/api/v1`
- **Téléphone physique (même Wi-Fi que le PC) :** `http://<IP_LOCALE_DU_PC>:8000/api/v1`

Démarrez le backend sur le PC avec :
```bash
.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
