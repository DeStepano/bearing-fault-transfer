"""Entry point for the minimal CPU Space assembled by scripts.build_space."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

import gradio as gr
from src.models.harmonic import diagnose
from src.models.reference import read_signals
from src.data.catalog import CONDITIONS


def prepare_weights():
    """Only load our own joblib artifacts pinned by the bundle builder."""
    for filename, digest in json.loads(Path("checksums.json").read_text()).items():
        target = Path("outputs/order/cyclic") / filename
        if not target.exists():
            from huggingface_hub import hf_hub_download
            source = hf_hub_download(os.environ["MODEL_REPO"], filename,
                                     token=os.environ.get("HF_TOKEN"))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        if sha256(target.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Model checksum mismatch")


def predict(path, mode):
    try:
        (signal, rpm), = read_signals([path] if path else [], mode)
        label, scores = diagnose(signal, rpm)
    except (ValueError, OSError, IndexError) as exc:
        raise gr.Error("Проверьте CSV, длину сигнала и скорость вращения.") from exc
    return ("Норма", "Дефект внутреннего кольца", "Дефект наружного кольца")[label], *map(float, scores)


def build():
    prepare_weights()
    with gr.Blocks(analytics_enabled=False) as demo:
        gr.Markdown("""# Диагностика подшипника по вибрации
Учебная модель для стенда Paderborn. Выберите режим и загрузите один CSV.
В первой строке укажите скорость, например `rpm=899.7`, во второй напишите `vibration`.
Далее по одному значению на строку, 64 кГц, 224 000–256 000 отсчётов.
Используем первые 3,5 с. Оценки двух детекторов не являются вероятностями поломки.
Результат не предназначен для принятия решений о безопасности оборудования.""")
        mode = gr.Dropdown(list(CONDITIONS), value="N09_M07_F10", label="Режим Paderborn")
        record = gr.File(label="Вибрация", file_types=[".csv"], type="filepath")
        run = gr.Button("Проверить запись", variant="primary")
        label = gr.Textbox(label="Решение")
        inner = gr.Number(label="Внутреннее кольцо")
        outer = gr.Number(label="Наружное кольцо")
        run.click(predict, [record, mode], [label, inner, outer], api_name="predict")
    return demo


if __name__ == "__main__":
    build().launch(share=False, max_file_size="16mb")
