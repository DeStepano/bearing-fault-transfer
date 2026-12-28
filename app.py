"""Local Gradio demo for independent CWRU and Paderborn experiments. No fitting or network downloads."""
import csv
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import torch
from src.data.catalog import CONTRACT_CHANNELS, FS_TARGET
from src.data.paderborn import to_12khz, select_intervals, block_indices_512
from src.models.inference import BearingPredictor
from src.models.joint import JointPredictor

LABELS = ("Норма", "Дефект внутреннего кольца", "Дефект наружного кольца")
CHECKPOINT = Path("outputs/kaggle/main_S_42.pt")


def read_record(path, rate, corpus="Paderborn", joint=False):
    if not path or Path(path).stat().st_size > 16 * 1024**2:
        raise ValueError("Выберите CSV до 16 МБ.")
    if corpus not in ("Paderborn", "CWRU"):
        raise ValueError("Неизвестный корпус.")
    single = corpus == "CWRU"
    if joint and not single and rate != 64000:
        raise ValueError("Для командной модели Paderborn нужны исходные данные 64 кГц.")
    if rate not in ((12000, 48000) if single else (12000, 64000)):
        raise ValueError("Для CWRU выберите 12 или 48 кГц, для Paderborn 12 или 64 кГц.")
    rate = int(rate)
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        names = [s.strip() for s in next(reader, [])]
        if not names or len(set(names)) != len(names) or set(names) - set(CONTRACT_CHANNELS):
            raise ValueError("Заголовки должны быть уникальными. Разрешены vibration, current_1, current_2.")
        if single and names != ["vibration"]:
            raise ValueError("Для CWRU оставьте только столбец vibration.")
        limit = rate * (12 if single else 4)
        values = np.empty((len(names), limit), dtype=np.float64 if single else np.float32)
        n = 0
        for n, row in enumerate(reader, 1):
            if n > limit or len(row) != len(names):
                raise ValueError(f"Проверьте длину записи и число столбцов в строке {n+1}.")
            try:
                values[:, n-1] = row
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Нужно число в каждой ячейке строки {n+1}.") from exc
    values = values[:, :n]
    if single and n < rate:
        raise ValueError("Для CWRU требуется от 1 до 12 секунд измерений.")
    if joint and not single and (n < 512 or n % 512):
        raise ValueError("Для MantisPlus Paderborn нужно кратное 512 количество отсчётов.")
    if not joint and not single and n != rate * 4:
        raise ValueError(f"Для четырёх секунд ожидается {rate*4} строк данных, получено {n}.")
    if not np.isfinite(values).all() or (np.ptp(values, axis=1) == 0).any():
        raise ValueError("Уберите пустой или постоянный датчик из CSV. Проверьте NaN и Inf.")
    if single:
        signal = to_12khz(values,rate)[0]
        n = len(signal)//2048 * 2048
        blocks = torch.from_numpy(signal[:n].reshape(-1, 1, 512))
        return blocks, torch.ones(len(blocks),1,dtype=torch.bool)
    if joint:
        blocks = torch.zeros(n//512,3,512)
        for i,key in enumerate(names):
            blocks[:,CONTRACT_CHANNELS.index(key)] = torch.from_numpy(values[i].reshape(-1,512))
        mask = torch.tensor([k in names for k in CONTRACT_CHANNELS]).expand(len(blocks),-1)
        return blocks,mask
    x = np.zeros((3, 4*FS_TARGET), dtype=np.float32)
    x[[CONTRACT_CHANNELS.index(k) for k in names]] = to_12khz(values, rate)
    starts = block_indices_512(x.shape[1], select_intervals(x.shape[1] // 2048))
    blocks = torch.from_numpy(np.stack([x[:, i:i+512] for i in starts]))
    mask = torch.tensor([k in names for k in CONTRACT_CHANNELS]).expand(len(blocks), -1)
    return blocks, mask


@lru_cache(maxsize=5)
def predictor(corpus="pilot", joint=False):
    if joint:
        return JointPredictor(corpus)
    if corpus == "pilot":
        return BearingPredictor.load(CHECKPOINT)
    return BearingPredictor.load(Path("outputs/final") / f"{corpus.lower()}_S_42.pt")


def predict(path, rate, corpus="Paderborn", joint=True, baseline=False):
    import gradio as gr
    try:
        blocks, mask = read_record(path, rate, corpus, joint)
    except (ValueError, csv.Error, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    try:
        model = predictor(corpus,joint)
        scores = model.predict_record(blocks,mask,baseline=True) if baseline else model.predict_record(blocks,mask)
    except (FileNotFoundError, StopIteration) as exc:
        raise gr.Error("Отсутствуют локальные веса. См. reports/demo.md.") from exc
    if not torch.isfinite(scores).all():
        raise gr.Error("Не удалось вычислить оценки. Проверьте диапазон значений.")
    sensors = ", ".join(k for k, present in zip(CONTRACT_CHANNELS, mask[0]) if present)
    if not mask.all() and not joint:
        sensors += ". Часть каналов отсутствует. Модель обучалась на полном наборе."
    labels = (LABELS[0],LABELS[2],LABELS[1],"Комбинированный дефект") if joint and corpus=="Paderborn" else LABELS
    return dict(zip(labels, scores.tolist())), sensors


def allowed_rates(corpus, joint):
    if corpus == "CWRU":
        return [12000,48000]
    return [64000] if joint else [12000,64000]


METHODS = ["MantisPlus и логистическая регрессия", "MantisPlus с вниманием и адаптером", "Mantis-8M с адаптером"]


def classify(path, rate, corpus, method):
    if method not in METHODS:
        raise ValueError(method)
    return predict(path,rate,corpus,method!=METHODS[2],method==METHODS[0])


def diagnose_series(paths,mode):
    import gradio as gr
    from src.models.reference import series
    try:
        distances = series(paths,mode)
    except (ValueError,OSError) as exc:
        raise gr.Error(str(exc)) from exc
    summary = np.median(distances,axis=0)
    result = LABELS[summary.argmin()]
    return result, [[name,float(value)] for name,value in zip(LABELS,summary)]


def harmonic_demo(paths,mode):
    import gradio as gr
    from src.models.reference import read_signals
    from src.models.harmonic import diagnose
    try:
        rows = []
        for i,(signal,rpm) in enumerate(read_signals(paths,mode),1):
            pred,scores = diagnose(signal,rpm)
            rows.append([i,LABELS[pred],float(scores[0]),float(scores[1])])
        return rows
    except (ValueError,OSError) as exc:
        raise gr.Error(str(exc)) from exc


def build():
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr
    with gr.Blocks(title="Диагностика подшипников", analytics_enabled=False) as demo:
        gr.Markdown("# Диагностика подшипников")
        with gr.Accordion("Paderborn · диагностика по гармоникам",open=True):
            gr.Markdown("""Загрузите одну запись или 3–5 замеров одного подшипника в одном режиме. Для каждого CSV первая строка содержит среднюю скорость, например `rpm=899.7`, вторая — `vibration`. Далее по одному значению на строку, 64 кГц, 3,5–4 с. Используем первые 3,5 с.

Код режима задаёт скорость (N09 или N15), момент (M01 или M07) и силу (F04 или F10). Чем меньше расстояние, тем ближе сигнал к эталону. Для серии берём медиану по каждому классу. Метод может пропускать повреждения.""")
            from src.data.catalog import CONDITIONS
            regime = gr.Dropdown(choices=list(CONDITIONS),value=CONDITIONS[1],label="Режим стенда")
            records = gr.File(label="Замеры",file_count="multiple",file_types=[".csv"],type="filepath")
            gr.Markdown("Ансамбль оценивает каждую запись отдельно. Тревога возникает, когда хотя бы одна оценка превышает 0,5. Оценки двух колец независимы и не являются вероятностями поломки.")
            detect = gr.Button("Проверить каждую запись",variant="primary")
            details = gr.Dataframe(headers=["№","Решение","Внутреннее","Наружное"],
                                   datatype=["number","str","number","number"],interactive=False)
            detect.click(harmonic_demo,[records,regime],details)
            run = gr.Button("Сравнить с эталонами")
            answer = gr.Textbox(label="Ближайший класс",interactive=False)
            table = gr.Dataframe(headers=["Класс","Расстояние"],datatype=["str","number"],interactive=False)
            run.click(diagnose_series,[records,regime],[answer,table])
        gr.Markdown("""## Сравнение моделей Mantis
Модели обучены отдельно для каждого корпуса. Для демонстрации выбран seed 42.

**Paderborn** · Для MantisPlus выберите 64 кГц и кратное 512 число отсчётов до 4 секунд. Для Mantis-8M нужны 4 секунды, 12 или 64 кГц. Столбцы `vibration,current_1,current_2`. Пропущенные датчики можно убрать.

**CWRU** · 1–12 секунд, 12 или 48 кГц. Один столбец `vibration` со стороны привода.

CSV с запятыми и десятичной точкой, без столбца времени. Оценки не калиброваны. Модель пропускала дефекты даже при высоком балле класса «Норма». Результат не подтверждает исправность оборудования.""")
        with gr.Row():
            with gr.Column():
                corpus = gr.Radio(["Paderborn", "CWRU"], value="Paderborn", label="Корпус обучения")
                method = gr.Radio(METHODS, value=METHODS[0], label="Модель")
                file = gr.File(label="Сигналы CSV", file_types=[".csv"], type="filepath")
                rate = gr.Radio([12000, 48000, 64000], value=64000, label="Частота дискретизации, Гц")
                submit = gr.Button("Определить состояние", variant="primary")
            with gr.Column():
                label = gr.Label(label="Оценки классов", num_top_classes=4)
                sensors = gr.Textbox(label="Каналы", interactive=False)
        def configure(corpus, method):
            rates = allowed_rates(corpus,method!=METHODS[2])
            return gr.Radio(choices=rates,value=rates[-1]), None, ""
        for selector in (corpus,method):
            selector.change(configure,[corpus,method],[rate,label,sensors])
        submit.click(classify, [file, rate, corpus, method], [label, sensors], api_name="predict")
    return demo


if __name__ == "__main__":
    build().launch(share=False, server_name="127.0.0.1", max_file_size="16mb")
