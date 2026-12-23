import json
import torch
from src.quantizer import (
    DVFSControllerNet,
    generate_dvfs_dataset,
    train_fp32_controller,
    quantize_ptq_int8,
    quantize_qat_int8,
    export_models_to_onnx,
)
from src.benchmark import (
    measure_inference_benchmark,
    print_compression_table,
    save_benchmark_plots,
)


def main():
    print("=" * 96)
    print("  ЛАБОРАТОРНА РОБОТА №7: КВАНТУВАННЯ ТА EDGE AI ОПТИМІЗАЦІЯ (PYTHON 3.10+)")
    print("  ВАРІАНТ 3 (СЕ): Стиснення нейромережі контролю DVFS для мікроконтролера ARM Cortex-M")
    print("=" * 96 + "\n")

    torch.manual_seed(42)

    # 1. Підготовка даних телеметрії процесора ARM Cortex-M (X: 8 ознак, Y: 4 P-стани DVFS)
    x_train, y_train, x_test, y_test = generate_dvfs_dataset(num_samples=2400, seed=42)
    print(f"Вибірка телеметрії DVFS: train={len(x_train)}, test={len(x_test)} | Вхід X: 8 ознак -> Вихід Y: 4 стани частоти\n")

    # 2. Навчання базової моделі Baseline FP32
    model_fp32 = DVFSControllerNet(input_dim=8, hidden1=256, hidden2=128, num_classes=4)
    fp32_losses = train_fp32_controller(model_fp32, x_train, y_train, epochs=60, lr=0.005)

    # 3. Оптимізація двома методами: PTQ INT8 та QAT INT8
    model_ptq = quantize_ptq_int8(model_fp32, x_calib=x_train[:400])
    model_qat, qat_losses = quantize_qat_int8(model_fp32, x_train, y_train, qat_epochs=25, lr=0.001)

    # 4. Експорт моделей у формат ONNX (models/model_fp32.onnx та models/model_int8.onnx)
    paths = export_models_to_onnx(model_fp32, model_ptq, model_qat, models_dir="models")
    print(f"Експортовано ONNX-моделі: {paths['fp32_onnx']} та {paths['int8_onnx']}\n")

    # 5. Бенчмарк затримки (Latency), пам'яті Flash/SRAM (< 256 КБ) та деградації точності
    res_fp32 = measure_inference_benchmark(
        "Baseline FP32 Model",
        model_fp32,
        x_test,
        y_test,
        is_quantized=False,
        onnx_path=paths["fp32_onnx"],
    )
    res_ptq = measure_inference_benchmark(
        "PTQ INT8 Model",
        model_ptq,
        x_test,
        y_test,
        is_quantized=True,
        onnx_path=paths["int8_onnx"],
        baseline_latency_ms=res_fp32["latency_ms"],
        baseline_acc=res_fp32["accuracy"],
        baseline_f1=res_fp32["f1_score"],
    )
    res_qat = measure_inference_benchmark(
        "QAT INT8 Model (Cortex-M)",
        model_qat,
        x_test,
        y_test,
        is_quantized=True,
        onnx_path=paths["int8_onnx"],
        baseline_latency_ms=res_fp32["latency_ms"],
        baseline_acc=res_fp32["accuracy"],
        baseline_f1=res_fp32["f1_score"],
    )

    results = [res_fp32, res_ptq, res_qat]

    print("ПОРІВНЯЛЬНА ТАБЛИЦЯ СТИСНЕННЯ МОДЕЛІ КОНТРОЛЮ DVFS (ARM CORTEX-M):")
    print_compression_table(results)

    # 6. Збереження графіків та JSON-зведення для звіту
    save_benchmark_plots(results, fp32_losses, qat_losses, out_dir="report_plots")
    with open("report_plots/metrics.json", "w", encoding="utf-8") as jf:
        json.dump(results, jf, ensure_ascii=False, indent=2)

    print("\n[УСПІШНО] Квантування QAT vs PTQ та порівняльний бенчмарк для ARM Cortex-M завершено.")


if __name__ == "__main__":
    main()
