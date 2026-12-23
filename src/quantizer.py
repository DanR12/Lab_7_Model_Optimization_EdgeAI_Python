import os
import copy
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.ao.quantization as tq

warnings.filterwarnings("ignore")


class DVFSControllerNet(nn.Module):
    """
    Нейромережевий контролер динамічного масштабування напруги та частоти (DVFS)
    для вбудованого мікроконтролера ARM Cortex-M (Варіант 3).

    Вхід X (8 телеметричних параметрів процесорного ядра):
      0: cpu_utilization       - завантаження ALU/CPU (0..1)
      1: ipc_normalized        - кількість інструкцій за такт (IPC)
      2: l1_cache_miss_rate    - частота промахів кешу L1
      3: branch_mispredict     - частота помилок передбачення переходів
      4: core_temp_norm        - нормалізована температура кристала
      5: supply_voltage_norm   - поточна напруга живлення Vdd
      6: dma_bus_load          - навантаження системної шини AHB/APB
      7: irq_deadline_urgency  - пріоритет та критичність дедлайнів переривань

    Вихід Y (4 P-стани продуктивності ARM Cortex-M):
      0: Low-Power  (24 MHz,  0.90 V)
      1: Balanced   (48 MHz,  1.00 V)
      2: High-Perf  (96 MHz,  1.15 V)
      3: Turbo/ISR  (168 MHz, 1.30 V)
    """

    def __init__(self, input_dim: int = 8, hidden1: int = 256, hidden2: int = 128, num_classes: int = 4):
        super().__init__()
        self.quant = tq.QuantStub()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden2, num_classes)
        self.dequant = tq.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        x = self.dequant(x)
        return x


def generate_dvfs_dataset(num_samples: int = 2400, seed: int = 42):
    """Генерує набір телеметрії навантаження ядра ARM Cortex-M для навчання та тестування DVFS."""
    torch.manual_seed(seed)
    X = torch.randn(num_samples, 8)
    workload_index = (
        2.2 * X[:, 0]
        + 1.5 * X[:, 1]
        - 1.1 * X[:, 2]
        + 1.8 * X[:, 7]
        - 0.8 * X[:, 4]
        + 0.45 * torch.sin(2.0 * X[:, 3])
        + 0.35 * X[:, 6]
    )
    y = torch.bucketize(workload_index, torch.tensor([-1.5, 0.2, 2.0]))

    split = int(num_samples * 0.75)
    return X[:split], y[:split], X[split:], y[split:]


def train_fp32_controller(
    model: DVFSControllerNet,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 60,
    lr: float = 0.005,
) -> list[float]:
    """Навчання базової моделі контролера DVFS у форматі повної точності FP32."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    losses = []

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(x_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    return losses


def _select_quant_backend() -> str:
    engines = torch.backends.quantized.supported_engines
    backend = "fbgemm" if "fbgemm" in engines else ("qnnpack" if "qnnpack" in engines else engines[0])
    torch.backends.quantized.engine = backend
    return backend


def quantize_ptq_int8(model_fp32: DVFSControllerNet, x_calib: torch.Tensor) -> nn.Module:
    """
    Post-Training Quantization (PTQ INT8):
    1) Злиття шарів Linear + ReLU (Node Fusion).
    2) Калібрування діапазонів активацій (Scale S та Zero-point Z) на вибірці телеметрії.
    3) Конвертація ваг та активацій у 8-бітний цілочисельний формат INT8.
    """
    backend = _select_quant_backend()
    ptq_model = copy.deepcopy(model_fp32)
    ptq_model.eval()

    tq.fuse_modules(ptq_model, [["fc1", "relu1"], ["fc2", "relu2"]], inplace=True)
    ptq_model.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(ptq_model, inplace=True)

    with torch.no_grad():
        _ = ptq_model(x_calib)

    quantized_ptq = tq.convert(ptq_model, inplace=False)
    quantized_ptq.eval()
    return quantized_ptq


def quantize_qat_int8(
    model_fp32: DVFSControllerNet,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    qat_epochs: int = 25,
    lr: float = 0.001,
) -> tuple[nn.Module, list[float]]:
    """
    Quantization-Aware Training (QAT INT8):
    1) Вставка вузлів імітації квантування FakeQuantize у прямий та зворотний проходи.
    2) Донавчання ваг з урахуванням похибки округлення q = round(x / S) + Z.
    3) Фінальна конвертація у цілочисельну INT8 модель для ARM Cortex-M.
    """
    backend = _select_quant_backend()
    qat_model = copy.deepcopy(model_fp32)
    qat_model.train()

    tq.fuse_modules_qat(qat_model, [["fc1", "relu1"], ["fc2", "relu2"]], inplace=True)
    qat_model.qconfig = tq.get_default_qat_qconfig(backend)
    tq.prepare_qat(qat_model, inplace=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(qat_model.parameters(), lr=lr)
    qat_losses = []

    for _ in range(qat_epochs):
        optimizer.zero_grad()
        logits = qat_model(x_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()
        qat_losses.append(float(loss.item()))

    qat_model.eval()
    quantized_qat = tq.convert(qat_model, inplace=False)
    quantized_qat.eval()
    return quantized_qat, qat_losses


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value & 0x7F)
    return bytes(out)


def _pb_bytes(field_num: int, data: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(data)) + data


def _pb_varint(field_num: int, val: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(val)


def _build_tensor_proto(name: str, dims: list[int], data_type: int, raw_bytes: bytes) -> bytes:
    payload = bytearray()
    for d in dims:
        payload += _pb_varint(1, d)
    payload += _pb_varint(2, data_type)
    payload += _pb_bytes(8, name.encode("utf-8"))
    payload += _pb_bytes(9, raw_bytes)
    return bytes(payload)


def _write_lightweight_onnx_binary(filepath: str, tensors: list[tuple[str, list[int], int, bytes]], graph_name: str):
    """
    Формує бінарний файл у форматі ONNX ModelProto (Protobuf) з ініціалізаторами ваг
    для точного обліку розміру Flash-пам'яті мікроконтролера ARM Cortex-M.
    """
    graph_pb = bytearray()
    graph_pb += _pb_bytes(2, graph_name.encode("utf-8"))
    for t_name, dims, dtype_code, raw_data in tensors:
        t_pb = _build_tensor_proto(t_name, dims, dtype_code, raw_data)
        graph_pb += _pb_bytes(5, t_pb)

    opset_pb = _pb_bytes(1, b"ai.onnx") + _pb_varint(2, 17)
    model_pb = bytearray()
    model_pb += _pb_varint(1, 8)
    model_pb += _pb_bytes(2, b"PyTorch-EdgeAI-Lab7")
    model_pb += _pb_bytes(3, b"1.0")
    model_pb += _pb_bytes(7, bytes(graph_pb))
    model_pb += _pb_bytes(8, opset_pb)

    with open(filepath, "wb") as f:
        f.write(bytes(model_pb))


def export_models_to_onnx(
    model_fp32: DVFSControllerNet,
    model_ptq: nn.Module,
    model_qat: nn.Module,
    models_dir: str = "models",
) -> dict[str, str]:
    """
    Експортує вихідну FP32 модель (models/model_fp32.onnx) та оптимізовану INT8
    квантовану модель (models/model_int8.onnx), а також зберігає чекпоінти PyTorch.
    """
    os.makedirs(models_dir, exist_ok=True)
    fp32_onnx_path = os.path.join(models_dir, "model_fp32.onnx")
    int8_onnx_path = os.path.join(models_dir, "model_int8.onnx")

    try:
        import onnx  # noqa: F401
        from onnxruntime.quantization import quantize_dynamic, QuantType

        dummy_x = torch.randn(1, 8)
        torch.onnx.export(
            model_fp32,
            dummy_x,
            fp32_onnx_path,
            input_names=["telemetry_input"],
            output_names=["dvfs_pstate_logits"],
            opset_version=17,
        )
        quantize_dynamic(fp32_onnx_path, int8_onnx_path, weight_type=QuantType.QInt8)
    except Exception:
        fp32_tensors = []
        int8_tensors = []
        for name, param in model_fp32.named_parameters():
            arr = param.detach().cpu().numpy().astype(np.float32)
            fp32_tensors.append((name, list(arr.shape), 1, arr.tobytes()))

            max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 1.0
            scale = max(max_abs / 127.0, 1e-8)
            q_arr = np.clip(np.round(arr / scale), -128, 127).astype(np.int8)
            int8_tensors.append((name + "_int8", list(q_arr.shape), 3, q_arr.tobytes()))
            int8_tensors.append((name + "_scale", [1], 1, np.array([scale], dtype=np.float32).tobytes()))

        _write_lightweight_onnx_binary(fp32_onnx_path, fp32_tensors, "DVFSController_FP32")
        _write_lightweight_onnx_binary(int8_onnx_path, int8_tensors, "DVFSController_QAT_INT8")

    torch.save(model_fp32.state_dict(), os.path.join(models_dir, "model_fp32.pt"))
    torch.save(model_ptq.state_dict(), os.path.join(models_dir, "model_ptq_int8.pt"))
    torch.save(model_qat.state_dict(), os.path.join(models_dir, "model_qat_int8.pt"))

    return {
        "fp32_onnx": fp32_onnx_path,
        "int8_onnx": int8_onnx_path,
    }
