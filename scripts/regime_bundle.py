"""Generate a standalone T4 notebook, with the dataset uploaded separately."""
from pathlib import Path
import hashlib
import nbformat as nb


def build():
    digest = hashlib.sha256(Path("outputs/order/regimes.npz").read_bytes()).hexdigest()
    common = Path("scripts/order_train.py").read_text().split("def run(path):")[0]
    source = Path("scripts/regime_train.py").read_text().split("def transform(",1)[1]
    md,code = nb.v4.new_markdown_cell,nb.v4.new_code_cell
    book = nb.v4.new_notebook(metadata={"accelerator":"GPU","colab":{"gpuType":"T4"},
        "kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},cells=[
        md("""# Диагностика на новых подшипниках в четырёх известных режимах
Выберите T4 GPU и нажмите «Выполнить все». Загрузите regimes.npz по запросу. Результат скачивается как regime_results.zip.

Сравниваем линейную модель и три MLP. Выбираем модель и единый порог по прогнозам на отложенных подшипниках. Сначала максимизируем худшую чувствительность и специфичность до 90%, затем худший macro-F1. На тесте проверяем выбранный вариант."""),
        code("""import torch
from google.colab import files
from pathlib import Path
import hashlib
if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
    raise RuntimeError("Выберите GPU T4 и повторите запуск.")
print(torch.cuda.get_device_name())"""),
        code(f'''data_path = Path("regimes.npz")
expected = "{digest}"
if not data_path.exists() or hashlib.sha256(data_path.read_bytes()).hexdigest()!=expected:
    print("Выберите regimes.npz",flush=True)
    payload = [b for b in files.upload().values() if hashlib.sha256(b).hexdigest()==expected]
    if not payload:
        raise ValueError("Нужен файл regimes.npz из этого комплекта.")
    data_path.write_bytes(payload[0])'''),
        code(common),code("def transform("+source),
        code('''run(data_path)
import zipfile
with zipfile.ZipFile("regime_results.zip","w",zipfile.ZIP_DEFLATED) as z:
    for item in ["compact_cv.csv","full_cv.csv","impact_cv.csv","linear_cv.csv","centers.npz",
                 "regime_42.pt","regime_123.pt","regime_2026.pt","test.csv","results.json"]:
        z.write(item)
print("Готово. Архив также доступен на вкладке Файлы.")'''),
        code('files.download("regime_results.zip")')])
    for cell in book.cells:
        if cell.cell_type=="code":
            compile(cell.source,"regime","exec")
    nb.validate(book)
    nb.write(book,"Regime_T4.ipynb")


if __name__=="__main__":
    build()
