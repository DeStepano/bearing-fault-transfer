# Диагностика дефектов подшипников по вибрации

[Презентация для защиты · 19 слайдов](reports/defense.pdf) · [Google Slides](https://docs.google.com/presentation/d/1NtUBZsbCgfTCMFeBh8K-FybwAGXINo_BCaqP7EjKpvY/edit?usp=sharing) · [Результаты на новых типоразмерах](reports/transfer.md)

Определяем, исправен ли подшипник и какое кольцо повреждено. Проверяем, как меняется качество при смене скорости, нагрузки, датчиков и стенда. Для сравнения используем три открытых корпуса.

## Главные результаты

| Условия проверки | Специфичность | Чувствительность | Macro-F1 |
|---|---:|---:|---:|
| [Paderborn](https://zenodo.org/records/15845309), новые подшипники при знакомых 900 об/мин | 94,7% | 91,1% | 0,852 |
| Paderborn, новые подшипники и переход с 1500 на 900 об/мин | 94,7% | 84,2% | 0,787 |
| [CWRU](https://engineering.case.edu/bearingdatacenter/download-data-file), ансамбль с Paderborn без дообучения | 0/4 | 16/16 | 0,387 |
| [HUST](https://data.mendeley.com/datasets/cbv7jyx4p9/3), тип 6205, тот же ансамбль | 0/3 | 6/6 | 0,556 |
| HUST, четыре новых типоразмера, отдельный детектор модуляции | 12/12 | 17/24 | 0,807 |

Специфичность измеряет долю исправных записей без тревоги, чувствительность — долю обнаруженных повреждений. Macro-F1 учитывает и правильность выбора кольца. Строки описывают разные условия оценки.

**Для знакомого стенда выбрали ансамбль** логистической регрессии и Extra Trees по гармоникам вибрации. На 2208 записях 28 подшипников в каждом из четырёх знакомых режимов обе метрики обнаружения превысили 90%. Разделяли по физическим экземплярам, усреднили три повтора шестикратной проверки. На неизвестной скорости провели отдельную проверку с одним разбиением. [Метод и результаты](reports/harmonic.md) · [Проверка устойчивости и интервалы](reports/qualification.md).

**Перенос между стендами остаётся ограничением.** После обучения на самом CWRU ансамбль распознал 20 из 20 записей при поочерёдном исключении нагрузок. При прямом переносе с Paderborn он поднял тревогу на всех записях. Для отдельного спектрального детектора подобрали порог на 29 файлах 6205 из CWRU и HUST. Затем проверили его на 36 других файлах HUST. Детектор пропустил семь повреждений. [Сравнение методов](reports/transfer.md) · [Прогнозы](reports/transfer.csv).

## Нейросети на одинаковых признаках

Два детектора получают по 174 признака. В таблице показана групповая проверка на Paderborn при знакомых 900 об/мин. Разбиения и порог 0,5 общие. Сравниваем системы целиком, поскольку различаются и архитектуры, и способы усреднения.

| Метод | Специфичность | Чувствительность | Macro-F1 |
|---|---:|---:|---:|
| [MLP 64 → 32](reports/harmonic_mlp.md) | 79,2% | 93,9% | 0,837 |
| [Ансамбль MLP 16 → 8](reports/harmonic_mlp_regularized.md) | 85,1% | 91,4% | 0,792 |
| LR + Extra Trees | 94,7% | 91,1% | 0,852 |

Компактная сеть достигла обеих целей во всех трёх режимах 1500 об/мин. При 900 об/мин она реже поднимала ложную тревогу, но хуже определяла классы по macro-F1. Анализ ошибок исходного теста повлиял на разработку. Повторная групповая проверка измеряет устойчивость на том же корпусе и не подтверждает перенос на другой стенд.

![Сравнение моделей по четырём режимам](reports/harmonic_mlp_regularized_comparison.png)

## Проверка таблиц без обучения

Из корня проекта на Python 3.12 выполните

```sh
python -m pip install -r requirements.txt
python -m scripts.audit_defense
```

Скрипт проверяет [решения по записям](reports/harmonic_decisions.csv), метрики гармонических моделей, матрицы ошибок Mantis и перенос. [Описание колонок и границ проверки](reports/evaluation.md).

## Запуск

Для эксперимента на CWRU и HUST достаточно CPU и Python 3.12. Сохраните [ZIP HUST V3](https://data.mendeley.com/datasets/cbv7jyx4p9/3) как outputs/hust.zip. Файлы CWRU загрузятся автоматически.

```sh
python -m pip install -r requirements.txt
python -m scripts.transfer
```

Для ансамбля Paderborn нужны unar и исходные архивы. Для восстановления командного CSV нужен полный клон с историей. Выполните [подготовку данных](reports/reproduce.md) до scripts.final_data включительно, затем из корня проекта запустите

```sh
python -m pip install -r requirements-check.txt
python -m scripts.order_data
python -m scripts.regime_data
python -m scripts.cyclic_data
python -m scripts.bag_check
python -m scripts.qualification
python -m scripts.qualification_summary
python -m scripts.harmonic_mlp
python -m scripts.harmonic_mlp_learning
python -m scripts.harmonic_mlp_regularized
python -m scripts.harmonic_mlp_plot_comparison
python -m scripts.audit_defense --local
python -m scripts.cwru_external
python -m scripts.hust_external
python -m scripts.regime_examples
python -m unittest discover -s tests
python app.py
```

[Локальное приложение Gradio](reports/harmonic.md) использует обученные веса Paderborn. Сырые данные и веса создаются локально. Часть тестов без них пропускается. Для Mantis и сравнения с эталонами нужны дополнительные артефакты. [Сборка Gradio для Spaces](reports/space.md) запускает только ансамбль. Публичное развёртывание не подтверждено.

## Эксперименты с Mantis

Ульяна Дмитриева работала над базовой моделью и вниманием между каналами. Степан Демьянов — над спектральным адаптером, гармоническими признаками и проверкой переноса.

В командном опыте MantisPlus на четырёх классах Paderborn лучший macro-F1 при 900 об/мин дала логистическая регрессия (0,414). В отдельном опыте Mantis-8M на трёх классах адаптер повысил macro-F1 с 0,356 до 0,448. Различаются каналы, классы, окна и разбиения. Прямое сравнение этих значений с ансамблем некорректно.

- [Результаты Mantis](reports/results.md) · [Протоколы](reports/protocol.md) · [Спектральный адаптер](reports/spectral.md)
- [Блокнот Colab](Bearing_Colab.ipynb) · [Подготовка входов](reports/colab.md) · [Воспроизведение на T4](reports/reproduce.md)
- [Предварительные эксперименты с гармониками](reports/orders.md) · [Модели CPU и эталоны](reports/regimes.md)
