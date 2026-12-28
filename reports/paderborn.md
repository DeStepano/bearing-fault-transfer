# Paderborn · воспроизведение пилота

Данные — [версия Zenodo 15845309](https://zenodo.org/records/15845309) из [KAt DataCenter, Paderborn University](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter). Christian Lessmeier, James K. Kimotho, Detmar Zimmer, Walter Sextro, *Condition Monitoring of Bearing Damage in Electromechanical Drive Systems Using Motor Current Signals: A Benchmark Data Set for Data-Driven Classification*, PHME 2016. Учебный проект. На странице KAt указана CC BY-NC 4.0. Не публикуйте исходные записи в Git.

## Подготовка без обучения

Используйте Python 3.12 с зависимостями из requirements.txt, curl и unar или unrar. Из корня проекта выполните

```sh
python -m scripts.fetch
python -m scripts.prepare
python -m scripts.bundle
python -m scripts.kernel
python -m unittest discover -s tests -p test_data.py
```

Подготовка использует только 20 подшипников train и validation. Для повторной обработки после изменения предобработки переместите каталог data/paderborn/blocks в резервную папку. Номинальные 64 кГц уточняются по общим временным меткам. После интерполяции с шагом 1/64000 с и фильтрации до 12 кГц выбираются четыре непересекающихся интервала по 2048 отсчётов. Каждый даёт четыре блока длиной 512. Пропуски в исходных каналах останавливают подготовку. Синтетические отказы датчиков предстоит проверить отдельно.

Внутри каждой группы сохранена первая по номеру запись для каждого уникального хеша сигнала. По результатам проверки осталось 897 обучающих и 300 валидационных записей. Скорость 900 об/мин и восемь подшипников финального теста исключены.

## Kaggle

В скриптах сборки указан владелец stepandem. Для переноса под другой аккаунт согласованно измените идентификаторы в scripts/bundle.py и scripts/kernel.py до сборки. Авторизуйтесь через окружение. Не записывайте токены в код. Набор приватный. Если он уже создан и исходные данные не изменились, пропустите первую команду.

```sh
kaggle datasets create -p outputs/upload
kaggle datasets status stepandem/bearing-development-windows-512
kaggle kernels push -p kaggle/bearing-spectral-review --accelerator NvidiaTeslaT4 -t 2700
kaggle kernels status stepandem/bearing-spectral-review
```

Запускать ядро только после готовности набора. Скрипт содержит проверку GPU до обучения, интернет отключён. Веса [Mantis-8M](https://huggingface.co/paris-noah/Mantis-8M) и mantis-tsfm 1.1.0 загружаются при подготовке. Веса проверяются по SHA-256 и загружаются со строгой проверкой имён параметров. После завершения скачайте результаты в чистую папку outputs/kaggle и пересчитайте метрики.

```sh
kaggle kernels output stepandem/bearing-spectral-review -p outputs/kaggle --page-size 200
python -m scripts.review
```

В main все три режима участвуют в выборе эпохи на валидации. В shift режим N15_M07_F04 исключён из обучения и выбора эпохи. V использует только вибрацию, B усредняет три эмбеддинга, S добавляет спектральный адаптер перед тем же энкодером. Контрольные точки содержат MLP и при наличии адаптер. Энкодер заморожен и загружается отдельно. Время V и B не включает общее предварительное вычисление эмбеддингов. Оценки относятся только к пилоту.

## Перекрёстная проверка по подшипникам

В [отдельном запуске](https://www.kaggle.com/code/stepandem/bearing-spectral-folds) используем тот же приватный набор. Все 20 экземпляров разработки распределены по четырём группам в [folds.py](../src/data/folds.py). В каждой группе один исправный подшипник и по два с каждым типом повреждения. На каждом шаге обучаемся на остальных 15 экземплярах только при 1000 Н. Оцениваем все режимы пяти отложенных экземпляров. Модели B и S обучаются с полным набором датчиков ровно пять эпох без выбора по отложенной группе. Для оценки пропусков усредняются только эмбеддинги доступных датчиков. Каналы кодируются независимо, поэтому для всех масок можно использовать один набор эмбеддингов. Для каждого seed собираем прогнозы по всем четырём группам, затем считаем macro-F1 отдельно по режимам. После удаления дубликатов при 400 Н остаётся 397 записей, при каждом из двух режимов 1000 Н по 400.

В каталоге outputs/folds после проверки scores.csv содержит оценки отдельно для групп и объединённых прогнозов, bearings.csv содержит числа решений каждого класса по подшипникам. Столбец missed — доля дефектов, принятых за норму, false_alarm — доля исправных записей, принятых за дефектные. Метрики inner_recall и outer_recall требуют правильной локализации.

```sh
python -m scripts.kernel --folds
kaggle kernels push -p kaggle/bearing-spectral-folds --accelerator NvidiaTeslaT4 -t 2700
kaggle kernels status stepandem/bearing-spectral-folds
kaggle kernels output stepandem/bearing-spectral-folds -p outputs/folds --page-size 200
python -m scripts.check_folds
```
