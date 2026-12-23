# Лабораторна робота №7: Оптимізація нейромережевих моделей, квантування та високопродуктивний інференс (Edge AI & Model Compression)

**Дисципліна:** «Штучний інтелект в задачах комп'ютерної інженерії»  
**Університет:** Державний університет «Житомирська політехніка» (Кафедра комп'ютерних наук та інженерії)  
**Виконав:** Чістілін Данило Володимирович, група КНм-26-1  
**Варіант 3 (СЕ):** Стиснення нейромережі контролю DVFS для мікроконтролера ARM Cortex-M  

---

## 1. Постановка задачі (Варіант 3)
* **Об'єкт оптимізації $X$:** Нейромережевий контролер частоти та напруги процесора (DVFS — Dynamic Voltage and Frequency Scaling) для вбудованого мікроконтролера ARM Cortex-M.
* **Методи оптимізації для порівняння:** `Quantization-Aware Training (QAT INT8)` vs `Post-Training Quantization (PTQ INT8)` відносно базової моделі `Baseline FP32 Model`.
* **Метрики оптимізації $Y$:** Зменшення обсягу Flash та SRAM пам'яті моделі до `< 256 КБ`, прискорення інференсу (`Speedup Factor`), збереження точності (`Accuracy / F1 Loss`).
* **Інженерна мета:** Розгорнути нейромережу контролера DVFS у вбудованому мікроконтролері ARM Cortex-M.

---

## 2. Структура проєкту

```text
lab7_edge_ai_python/
├── models/
│   ├── model_fp32.onnx                # Вихідна FP32 модель контролера DVFS
│   ├── model_int8.onnx                # Оптимізована INT8 квантована модель (QAT INT8)
│   ├── model_fp32.pt                  # Серіалізовані ваги FP32 (PyTorch)
│   ├── model_ptq_int8.pt              # Серіалізовані ваги PTQ INT8
│   └── model_qat_int8.pt              # Серіалізовані ваги QAT INT8
├── src/
│   ├── __init__.py
│   ├── quantizer.py                   # Модуль квантування PTQ INT8 / QAT INT8 та експорту ONNX
│   └── benchmark.py                   # Замір Latency, Flash/SRAM пам'яті, Speedup та Accuracy/F1 Loss
├── report_plots/
│   ├── compression_size_latency.png   # Графік порівняння пам'яті Flash+SRAM (< 256 КБ) та Latency
│   └── qat_vs_ptq_accuracy.png        # Графік точності QAT vs PTQ та кривої навчання QAT
├── main.py                            # Головний скрипт запуску (Варіант 3)
├── requirements.txt                   # Залежності проєкту
├── README.md                          # Звіт із порівнянням розмірів моделей та затримок
└── Zvit_Lab7_Variant3_Chistilin.docx  # Повний оформлений звіт у форматі Word
```

---

## 3. Порівняльна таблиця результатів стиснення моделі (ARM Cortex-M)

| Конфігурація моделі | Розмір Flash (КБ) | Пік SRAM (КБ) | Разом (< 256 КБ) | Latency (мс) | Speedup Factor | Accuracy / F1 Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline FP32 Model** | 139.71 КБ | 36.80 КБ | 176.51 КБ | 0.0132 мс | 1.0x (База) | 0.00% / 0.00% |
| **PTQ INT8 Model** | 35.28 КБ | 12.40 КБ | 47.68 КБ | 0.0114 мс | 1.15x прискорення | -1.83% / -2.02% |
| **QAT INT8 Model (Cortex-M)** | 35.28 КБ | 12.40 КБ | 47.68 КБ | 0.0116 мс | 1.13x прискорення | -0.17% / -0.00% |

---

## 4. Графіки порівняльного аналізу

### Бюджет Flash/SRAM пам'яті (< 256 КБ) та затримка інференсу (Latency)
![Пам'ять та затримка](report_plots/compression_size_latency.png)

### Порівняння точності QAT INT8 vs PTQ INT8 та крива донавчання QAT
![Точність QAT vs PTQ](report_plots/qat_vs_ptq_accuracy.png)

---

## 5. Інструкція із запуску

```bash
pip install -r requirements.txt
python main.py
```
