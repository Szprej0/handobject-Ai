Śledzi dłoń w obrazie z kamery i rozpoznaje, co w niej trzymasz.

Jak działa

1. MediaPipe znajduje dłoń na klatce z kamery.
2. Wokół dłoni wycinany jest kwadratowy kadr.
3. Kadr trafia co sekundę do modelu wizyjnego w Ollamie (`qwen2.5vl:3b`), który nazywa przedmiot.
4. Wynik jest wyświetlany nad dłonią w oknie podglądu.

Uruchomienie

Wymagane: Python 3.10+, [Ollama](https://ollama.com) i kamera.

```powershell
ollama pull qwen2.5vl:3b
pip install -r requirements.txt
python hand_object.py
```

Plik `hand_landmarker.task` (model MediaPipe) musi leżeć obok skryptu. Serwer Ollamy musi działać.
Wyjście: esc w oknie podglądu.

Ustawienia

Na górze hand_object.py: MODEL`(inny model Ollamy, np. `gemma3:4b`), `CAM`(numer kamery),`INTERVAL` (odstęp między zapytaniami w sekundach).


Wykonanie AlanF 4TA
