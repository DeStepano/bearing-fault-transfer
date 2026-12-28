# Воспроизведение двух проверок

Понадобятся полный клон Git с историей, Python 3.12, curl и unar, а также приватные наборы и GPU T4 в Kaggle. Команды запускаются из корня. CLI Kaggle должен быть авторизован через окружение. Владельца stepandem при переносе замените согласованно во всех сборщиках. Исходные сигналы и параметры моделей остаются вне репозитория.

Для запуска через Google Colab после этапа подготовки перейдите к [сборке Colab](colab.md). Аккаунт Kaggle в этом случае не нужен.

## Подготовка без обучения

```sh
python -m pip install -r requirements-demo.txt
python -m scripts.fetch
python -m scripts.prepare
python -m scripts.bundle
python -c 'from scripts.prepare import ROOT,c,p; [p.download_archive(b, ROOT/"archives") for b in c.TEST_BEARINGS]'
python -m scripts.final_data
python -m scripts.team_data
python -m scripts.final_kernel
python -m scripts.team_kernel
python -m scripts.verify_build
```

Командная выборка восстанавливается из Git-объекта `7257a1979f66f4c1d3948b6d6da098f126890d06:paderborn.csv`. В main на момент проверки файл data/paderborn.csv содержал только CRLF. Сборщик сверяет SHA-256 и схему, сохраняет рабочую копию в data/team_paderborn.csv. История отсутствует в ZIP GitHub и поверхностных клонах. В таком случае требуется полная история или исходный CSV того же хеша. Ноутбуки ожидают team_paderborn.csv, для скриптов Kaggle используется team.npz с сохранением порядка строк.

Загрузка MantisPlus закреплена на ревизии c379ffe7c68dd1eb35afbc9b2c8e112425b01db4, версия mantis-tsfm 1.1.0. Код joint берёт определения channel_dropout и ResidualChannelMantis из mantis_ctf.ipynb, обрабатывает каждый канал в общем замороженном энкодере. Прямой дифференцируемый вызов сохраняет градиент до спектральной сети. Вызов transform из ноутбука для обучения адаптера не подходит.

## Обучение на Kaggle

Создавайте только отсутствующие наборы. После загрузки дождитесь ready у всех трёх. Указанные команды создания оставляют наборы приватными.

```sh
kaggle datasets create -p outputs/upload
kaggle datasets create -p outputs/final-input
kaggle datasets create -p outputs/team-input
kaggle datasets status stepandem/bearing-development-windows-512
kaggle datasets status stepandem/bearing-paired-holdouts
kaggle datasets status stepandem/bearing-team-plus
kaggle kernels push -p kaggle/bearing-paired-final --accelerator NvidiaTeslaT4 -t 2700
kaggle kernels push -p kaggle/bearing-team-joint --accelerator NvidiaTeslaT4 -t 5400
kaggle kernels status stepandem/bearing-paired-final
kaggle kernels status stepandem/bearing-team-joint
```

Оба скрипта отключают внешний интернет и проверяют устройство перед обучением. Различия протоколов описаны в [protocol.md](protocol.md).

## Проверка готовых запусков

Скачайте результаты завершённых версий в чистые каталоги.

```sh
kaggle kernels output stepandem/bearing-paired-final -p outputs/final --page-size 200
kaggle kernels output stepandem/bearing-team-joint -p outputs/team --page-size 200
python -m scripts.final_review
python -m scripts.team_review
python -m scripts.team_examples
python -m unittest discover -s tests -v
python app.py
```

Скрипты проверки сверяют идентификаторы и метки с локальными источниками, вероятности и решения, пересчитывают macro-F1, accuracy, пропуски и матрицы ошибок. Интеграционные тесты с необязательными файлами пилота пропускаются в их отсутствие. Для проверки пилота отдельно см. [paderborn.md](paderborn.md).
