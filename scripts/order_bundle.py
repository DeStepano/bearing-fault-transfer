"""Build private Kaggle inputs and a lightweight Colab notebook."""
import hashlib
import json
from pathlib import Path
import shutil
import nbformat as nb


def build():
    source = Path("scripts/order_train.py").read_text()
    root = Path("outputs/order-input")
    root.mkdir(exist_ok=True)
    data = root / "orders.npz"
    shutil.copyfile("outputs/order/orders.npz", data)
    dataset = "stepandem/bearing-envelope-orders"
    (root/"dataset-metadata.json").write_text(json.dumps(dict(
        title="Bearing Envelope Orders",id=dataset,licenses=[{"name":"other"}])))
    kernel = Path("kaggle/bearing-order-models")
    kernel.mkdir(exist_ok=True, parents=True)
    (kernel/"experiment.py").write_text(source)
    (kernel/"kernel-metadata.json").write_text(json.dumps(dict(
        id="stepandem/bearing-order-models",title="Bearing Order Models",language="python",
        kernel_type="script",code_file="experiment.py",is_private=True,enable_gpu=True,
        enable_internet=False,dataset_sources=[dataset],competition_sources=[],kernel_sources=[])))
    code = source.split('if __name__ == "__main__":')[0]
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    cells = [
        nb.v4.new_markdown_cell('''# Paderborn · диагностика по спектру
Выберите **Среда выполнения → Сменить среду выполнения → T4 GPU**. Нажмите **Выполнить все**. Когда появится кнопка выбора файла, укажите **orders.npz**. Результат сохранится в **order_results.zip**.

В проверке участвуют три модели и четыре группы подшипников. На восьми тестовых подшипниках проверяем только победителя.'''),
        nb.v4.new_code_cell('''import torch
from pathlib import Path
from google.colab import files
import hashlib
import numpy as np

if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
    raise RuntimeError("Выберите T4 GPU в настройках среды выполнения и запустите блокнот заново.")
print("Подключён", torch.cuda.get_device_name(), flush=True)'''),
        nb.v4.new_code_cell(f'''expected = "{digest}"
data_path = Path("orders.npz")
def valid_data(path):
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected

if not valid_data(data_path):
    print("Выберите файл orders.npz", flush=True)
    uploaded = files.upload()
    matches = [v for v in uploaded.values() if hashlib.sha256(v).hexdigest() == expected]
    if not matches:
        raise ValueError("Выберите orders.npz из комплекта этого блокнота и повторите ячейку.")
    data_path.write_bytes(matches[0])
with np.load(data_path, allow_pickle=False) as data:
    print("Загружено записей", len(data["ids"]), "из них тестовых", int((data["split"]=="test").sum()))'''),
        nb.v4.new_markdown_cell("## Подготовка признаков и моделей"),
        nb.v4.new_code_cell(code.split("def run(path):")[0]),
        nb.v4.new_code_cell("def run(path):"+code.split("def run(path):")[1]),
        nb.v4.new_markdown_cell("## Обучение и проверка"),
        nb.v4.new_code_cell('''run(data_path)
import zipfile
with zipfile.ZipFile("order_results.zip","w") as archive:
    for item in ["order_predictions.csv","order_run.json","linear_oof.csv","mlp_oof.csv","wide_oof.csv",
                 "order_42.pt","order_123.pt","order_2026.pt"]:
        archive.write(item)
print("Архив готов. Если скачивание не началось, откройте слева вкладку Файлы.")'''),
        nb.v4.new_code_cell('files.download("order_results.zip")')]
    for cell in cells:
        if cell.cell_type == "code":
            compile(cell.source,"colab","exec")
    book = nb.v4.new_notebook(cells=cells,metadata={"accelerator":"GPU","colab":{"gpuType":"T4"},
        "kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})
    nb.validate(book)
    nb.write(book,"outputs/Order_Colab.ipynb")
    nb.write(book,"outputs/Order_T4.ipynb")


if __name__=="__main__":
    build()
