"""Generate the team notebook from the same definitions as the two GPU jobs."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from scripts.team_kernel import source

INPUTS = [Path("outputs")/s for s in (
    "team-input/team.npz","team-input/plus-model.safetensors","final-input/cwru.npz",
    "final-input/paderborn_test.npz","upload/paderborn_dev.npz","upload/model.safetensors",
    "upload/mantis_tsfm-1.1.0-py3-none-any.whl")]
BUNDLE = Path("outputs/bearing_inputs.zip")
NOTEBOOK = Path("Bearing_Colab.ipynb")


def build():
    cells=[]
    def add(kind, text):
        cell=dict(cell_type=kind,metadata={},source=text.strip().splitlines(True),id=f"bearing-{len(cells):02}")
        if kind=="code":
            compile(text,"cell","exec")
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    def code(text):
        add("code",text)
    def md(text):
        add("markdown",text)

    md("""# Диагностика подшипников · Paderborn и CWRU
**Один запуск в Google Colab.** Выберите среду с GPU T4. Загрузите `bearing_inputs.zip` в панель «Файлы» в /content, дождитесь загрузки и нажмите «Выполнить все». Если файл ещё не загружен, появится диалог выбора. Интернет для загрузки весов и доступ к GitHub или Kaggle не требуются.

В конце скачайте **bearing_results.zip**. Он содержит прогнозы, метрики и обученные параметры. Не публикуйте оба архива. Для сохранения прогресса после сброса среды включите USE_DRIVE до запуска.

Сначала идут модели команды с MantisPlus, затем отдельная проверка адаптера с Mantis-8M. Две выборки обучаются независимо. Для полноценного сравнения оставьте все три seed.""")
    code('''from pathlib import Path
import sys, os, hashlib, json, zipfile, shutil, importlib.util, subprocess, gc
import torch
USE_DRIVE = False  # True — сохранять завершённые запуски в личном Google Drive
if not torch.cuda.is_available():
    raise RuntimeError("В меню «Среда выполнения» выберите графический ускоритель T4.")
GPU = torch.cuda.get_device_name()
print("GPU", GPU, "PyTorch",torch.__version__)
BASE = Path("/content")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE = Path("/content/drive/MyDrive/BearingProject")
BASE.mkdir(parents=True,exist_ok=True)
INPUT = Path("/content/bearing_input")
INPUT.mkdir(exist_ok=True)
SEEDS = (42,123,2026)''')
    checks={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}
    md("## 1. Данные и контроль целостности\nСверяем SHA-256 всех семи файлов до импорта кода Mantis. Рабочая копия входов остаётся в Colab.")
    code("EXPECTED = "+json.dumps(checks,indent=2)+'''
def extract_inputs(archive, dest):
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(EXPECTED):
            raise ValueError("Нужен исходный bearing_inputs.zip")
        for name,digest in EXPECTED.items():
            if z.getinfo(name).file_size > 150_000_000:
                raise ValueError(name)
            with z.open(name) as src, (dest/name).open("wb") as out:
                shutil.copyfileobj(src,out)
            if hashlib.sha256((dest/name).read_bytes()).hexdigest()!=digest:
                raise ValueError("Не прошла проверка файла "+name)
archive = next((d/"bearing_inputs.zip" for d in (BASE,Path("/content")) if (d/"bearing_inputs.zip").exists()),None)
if archive is None:
    from google.colab import files
    uploaded = files.upload()
    if len(uploaded)!=1:
        raise ValueError("Выберите только bearing_inputs.zip")
    archive=Path(next(iter(uploaded))).resolve()
    del uploaded
extract_inputs(archive,INPUT)
print("Входы проверены")''')
    code('''packages = {"safetensors":"safetensors","huggingface_hub":"huggingface_hub","einops":"einops>=0.8",
            "sklearn":"scikit-learn","pandas":"pandas","matplotlib":"matplotlib"}
missing = [pkg for name,pkg in packages.items() if importlib.util.find_spec(name) is None]
if missing:
    subprocess.check_call([sys.executable,"-m","pip","install","-q",*missing])
sys.path.insert(0,str(next(INPUT.glob("mantis*.whl"))))
import pandas as pd
import numpy as np
import sklearn
from mantis.architecture import Mantis8M
from contextlib import contextmanager
from sklearn.metrics import confusion_matrix
from IPython.display import display
INFO = dict(gpu=GPU,torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__,seeds=list(SEEDS))
print(INFO)
for name in ["team","cwru","paderborn_dev","paderborn_test"]:
    with np.load(INPUT/(name+".npz")) as d:
        print(name, d["x"].shape, "метки",np.bincount(d["y"]))
        assert np.isfinite(d["x"]).all() and len(set(d["ids"]))==len(d["ids"])
with np.load(INPUT/"paderborn_dev.npz") as dev,np.load(INPUT/"paderborn_test.npz") as test:
    assert not {r.split(":")[1] for r in dev["ids"]} & {r.split(":")[1] for r in test["ids"]}''')
    md("""## 2. Модели и обучение
Вход спектрального адаптера — 512 отсчётов каждого датчика. Обучаемая сеть усиливает или ослабляет 16 полос. Замороженный энкодер передаёт градиенты адаптеру. Модуль Ульяны воспроизводит логистическую регрессию при инициализации и учит остаточную поправку с вниманием и случайным отключением датчиков.""")
    team = source().split('if __name__ == "__main__":')[0]
    code(team[:team.index('"""Run with scripts.team_kernel')])
    code(team[team.index('"""Run with scripts.team_kernel'):])
    other = Path("scripts/final_train.py").read_text().split("def main():")[0]
    code(other[other.index("def experiment("):])
    md("""## 3. Запуски с сохранением прогресса
Каждая пара моделей сохраняется отдельно для корпуса и seed. При повторном запуске ячейки завершённые пары пропускаются. Для каждой модели MantisPlus выбирается лучшая эпоха по validation macro-F1. В контроле Mantis-8M заранее установлено пять эпох.""")
    version = hashlib.sha256((team+other+str(checks)).encode()).hexdigest()[:12]
    code(f'RUN = BASE/"bearing_{version}"\n'+'''OUT=RUN/"outputs"
for group in ("team","final"):
    (OUT/group).mkdir(exist_ok=True,parents=True)
@contextmanager
def working(path):
    prev=Path.cwd()
    path.mkdir(parents=True,exist_ok=True)
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(prev)

def run_pairs(group, corpus, enc):
    if not torch.cuda.is_available() or not next(enc.parameters()).is_cuda:
        raise RuntimeError("Нужен GPU")
    for seed in SEEDS:
        folder=RUN/"parts"/group/corpus/str(seed)
        marker=folder/"done.json"
        if marker.exists() and all((folder/n).is_file() and (folder/n).stat().st_size==size
                                    for n,size in json.loads(marker.read_text()).items()):
            print("Уже готово",group,corpus,seed)
            continue
        print("Запуск",group,corpus,seed,flush=True)
        with working(folder):
            if group=="team":
                run_team(INPUT,enc,corpus,seeds=(seed,))
            else:
                experiment(INPUT,INPUT,enc,corpus,seeds=(seed,))
        manifest={p.name:p.stat().st_size for p in folder.iterdir() if p.suffix in (".pt",".csv")}
        assert len(manifest)==(3 if group=="team" else 4)
        marker.write_text(json.dumps(manifest))
        torch.cuda.empty_cache()
    parts=[RUN/"parts"/group/corpus/str(s) for s in SEEDS]
    dest=OUT/group
    for path in parts:
        for file in path.glob("*.pt"):
            shutil.copyfile(file,dest/file.name)
    if group=="team":
        name=corpus+"_team.csv"
        data=pd.concat([pd.read_csv(p/name,dtype={"mask":str}) for p in parts],ignore_index=True)
        data.to_csv(dest/name,index=False)
    else:
        for path in parts:
            for file in path.glob("*.csv"):
                shutil.copyfile(file,dest/file.name)
    print("Сохранено",dest,corpus)''')
    md("""### Командная модель
На Paderborn обучаем на двух режимах 1500 об/мин, выбираем эпоху при 400 Н и тестируем на 900 об/мин. В тесте те же 31 подшипник. Четыре класса в порядке норма, наружное кольцо, внутреннее кольцо, комбинированное повреждение. На CWRU обучаем при 0 и 1 HP, валидация 2 HP, тест 3 HP. Один датчик и три класса. Межканальное взаимодействие здесь проверить нельзя.""")
    code('''plus = load_plus(INPUT/"plus-model.safetensors","cuda")
for corpus in ("paderborn","cwru"):
    run_pairs("team",corpus,plus)
(OUT/"team/device.json").write_text(json.dumps(INFO))
del plus
gc.collect()
torch.cuda.empty_cache()''')
    md("""### Контроль на новых физических экземплярах
На Paderborn обучаем на 20 подшипниках, тестируем на восьми новых при четырёх режимах. На CWRU обучение на 0–2 HP, проверка при 3 HP. Порядок трёх классов в этом протоколе — норма, внутреннее и наружное кольцо.""")
    code('''def control_encoder(device):
    enc=Mantis8M(device=device)
    state=load_file(str(INPUT/"model.safetensors"))
    for i in range(2):
        key=f"tokgen_unit.scalar_encoders.{i}.scales"
        state.setdefault(key,dict(enc.named_buffers())[key])
    enc.load_state_dict(state,strict=True)
    return enc.to(device).eval().requires_grad_(False)

control=control_encoder("cuda")
for corpus in ("paderborn","cwru"):
    run_pairs("final",corpus,control)
(OUT/"final/run.json").write_text(json.dumps(dict(INFO,epochs=5)))
del control
gc.collect()
torch.cuda.empty_cache()''')
    md("""## 4. Проверка предсказаний и результаты
Сравнивайте строки только внутри одного корпуса и протокола. LR — логистическая регрессия, channel — остаточная модель Ульяны, joint — совместный вариант с адаптером. В контрольной проверке B и S отличаются наличием адаптера. Макро-F1 сначала считается отдельно по seed. Для CWRU всего пять тестовых файлов.""")
    code(Path("scripts/colab_metrics.py").read_text())
    code('''metrics = summarize(INPUT,OUT)
metrics.to_csv(RUN/"metrics.csv",index=False)
full=metrics[~metrics["mask"].str.contains("0")]
table=full.groupby(["group","corpus","condition","model"])[["macro_f1","accuracy","missed"]].mean()
display(table.round(4))
for key,part in full.groupby(["group","corpus","condition"]):
    scores=part.groupby("model").macro_f1.mean()
    delta = scores["joint"]-scores["LR"] if key[0]=="team" else scores["S"]-scores["B"]
    print(*key, "Δ macro-F1",f"{delta:+.4f}")
    if key[0]=="team":
        print("Вклад адаптера относительно channel",f"{scores['joint']-scores['channel']:+.4f}")
import matplotlib.pyplot as plt
m=metrics[(metrics.group=="team")&(metrics.corpus=="paderborn")]
ax=m.groupby(["mask","model"]).macro_f1.mean().unstack().plot.bar(figsize=(9,4),ylim=(0,1),rot=0)
ax.set(xlabel="Маска датчиков (вибрация, ток 1, ток 2)",ylabel="Macro-F1",title="Paderborn · 900 об/мин")
plt.tight_layout()
plt.savefig(RUN/"masks.png",dpi=160)
plt.show()''')
    md("""## 5. Скачать результаты
Дождитесь сообщения о готовности ZIP. Если браузер блокирует скачивание, откройте панель «Файлы» и скачайте /content/bearing_results.zip. Верните этот файл для финальной сверки прогнозов и подключения обученных моделей к демо.""")
    code('''def export_results(run,target):
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for group in ("team","final"):
            for p in sorted((run/"outputs"/group).iterdir()):
                if p.suffix in (".pt",".csv",".json"):
                    z.write(p,p.relative_to(run))
        for name in ("metrics.csv","masks.png"):
            z.write(run/name,name)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and sum(n.endswith(".pt") for n in z.namelist())==24
result=Path("/content/bearing_results.zip")
export_results(RUN,result)
print("Готово",result,round(result.stat().st_size/1e6,1),"МБ")
from google.colab import files
files.download(str(result))''')
    notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(
        kernelspec=dict(name="python3",display_name="Python 3",language="python"),
        accelerator="GPU",colab=dict(name=NOTEBOOK.name,provenance=[],gpuType="T4")))
    NOTEBOOK.write_text(json.dumps(notebook,ensure_ascii=False,indent=1))
    BUNDLE.parent.mkdir(exist_ok=True,parents=True)
    with ZipFile(BUNDLE,"w",compression=ZIP_DEFLATED,compresslevel=1) as z:
        for p in INPUTS:
            z.write(p,p.name)
    print(NOTEBOOK,BUNDLE,BUNDLE.stat().st_size)


if __name__=="__main__":
    build()
