[Все практические работы](../README.md)

# Практическая работа № 4. Сбор и первичный анализ показаний DS18B20

**Вариант 1 повышенного уровня**

<details>
<summary>Авторы и сведения об отчёте</summary>

- **Выполнили** Зорькин Арсений Станиславович, Мовсесян Самвел Джонович, Сусло Антон Игоревич
- **Группа** ПИЖ-б-о-25-2(1)
- **Проверил** Самойлов Филипп Владимирович, доцент МИБК
- **Вуз** Северо-Кавказский федеральный университет, Ставрополь, 2026

</details>

## 1. План эксперимента
Имитационный эксперимент состоит из 200 последовательных виртуальных отсчётов с периодом 1 с. Первые 100 относятся к стационарному режиму при 25 °C. Следующие 100 описывают нагрев от 25 °C к 30 °C с постоянной времени 28 с. Тепловая кривая служит эталоном модели.

В модель добавлены смещение +0,06 °C, гауссовский шум с СКО 0,045 °C на плато и 0,085 °C при нагреве, квантование с шагом 0,0625 °C и семь импульсных отсчётов, включая одну пару. Паспортное максимальное время преобразования на 12 бит составляет 750 мс. Интервал 1 с оставляет время для чтения при реальном подключении. Временные метки относятся к виртуальным измерениям.

## 2. Сбор и хранение
Программа записывает каждый отсчёт в SQLite с уникальной временной меткой. Измерения выгружаются в CSV с двумя колонками. Отдельный CSV хранит режимы, эталон, ряд без импульсов и маску помех. Проверка обратного чтения подтверждает совпадение записей и единичный шаг времени.

**Первые пять строк CSV**

| timestamp | value |
| --- | ---: |
| 2026-11-29T10:00:00+03:00 | 25.0625 |
| 2026-11-29T10:00:01+03:00 | 25.1250 |
| 2026-11-29T10:00:02+03:00 | 25.0625 |
| 2026-11-29T10:00:03+03:00 | 25.0625 |
| 2026-11-29T10:00:04+03:00 | 25.0000 |

**Последние пять строк CSV**

| Индекс | timestamp | value |
| ---: | --- | ---: |
| 195 | 2026-11-29T10:03:15+03:00 | 29.8750 |
| 196 | 2026-11-29T10:03:16+03:00 | 29.8750 |
| 197 | 2026-11-29T10:03:17+03:00 | 29.9375 |
| 198 | 2026-11-29T10:03:18+03:00 | 29.8750 |
| 199 | 2026-11-29T10:03:19+03:00 | 29.8750 |

<details>
<summary>Код расчёта</summary>

~~~python
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

plt.rcParams.update({'figure.figsize': (8.2, 3.1), 'figure.dpi': 125,
                     'axes.grid': True, 'axes.spines.top': False,
                     'axes.spines.right': False, 'grid.alpha': 0.25})
pd.set_option('display.precision', 5)

import sqlite3

Q = 0.0625
SEED = 20261002
~~~

~~~python
def quantize(values):
    return np.rint(values / Q) * Q


def demo_data():
    """Generate two independent 100-point regimes at 1 Hz."""
    rng = np.random.default_rng(SEED)
    t = np.arange(100)
    ref = np.r_[np.full(100, 25.0), 25 + 5 * (1 - np.exp(-t / 28))]
    noise = rng.normal(0, np.repeat([0.045, 0.085], 100))
    clean = quantize(ref + 0.06 + noise)
    pulses = np.zeros(200)
    pulses[[17, 41, 74, 114, 150, 151, 184]] = [1, -1, 2, 1, -1.5, -1.5, 2]
    times = pd.date_range('2026-11-29T10:00:00+03:00', periods=200, freq='s')
    frame = pd.DataFrame({'timestamp': [stamp.isoformat() for stamp in times],
                          'value': clean + pulses})
    reference = frame[['timestamp']].assign(
        regime=np.repeat(['Стационар', 'Нагрев'], 100), reference=ref,
        clean=clean, impulse=pulses)
    return frame, reference


def write_demo(folder=Path('.')):
    frame, reference = demo_data()
    path = folder / 'ds18b20.sqlite'
    with sqlite3.connect(path) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS measurements (timestamp TEXT PRIMARY KEY, value REAL NOT NULL)')
        conn.executemany('INSERT OR REPLACE INTO measurements VALUES (?, ?)',
                         frame.itertuples(index=False, name=None))
        roundtrip = pd.read_sql_query('SELECT timestamp, value FROM measurements ORDER BY timestamp', conn)
    pd.testing.assert_frame_equal(frame, roundtrip)
    frame.to_csv(folder / 'ds18b20.csv', index=False)
    reference.to_csv(folder / 'ds18b20_reference.csv', index=False, float_format='%.10f')
    return frame, reference
~~~

~~~python
values, reference = write_demo()
assert len(values) == 200 and values.timestamp.is_unique
assert pd.to_datetime(values.timestamp).diff().dropna().dt.total_seconds().eq(1).all()
print('Первые пять строк CSV')
display(values.head())
print('Последние пять строк CSV')
display(values.tail())
~~~

</details>

## 3. Динамический график

Анимация показывает, как в ряд добавляются новые отсчёты. Управление воспроизведением доступно в ноутбуке.

![Поступление 200 показаний виртуального датчика](assets/acquisition.gif)

*Поступление 200 показаний виртуального датчика*

<details>
<summary>Код расчёта</summary>

~~~python
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

fig, ax = plt.subplots(figsize=(7.2, 2.8))
ax.set(xlim=(0,199), ylim=(22,33), xlabel='Время, с', ylabel='Температура, °C')
line, = ax.plot([], [], color='#15595f')
label = ax.text(0.02,0.90,'', transform=ax.transAxes)

def update(k):
    line.set_data(np.arange(k), values.value.iloc[:k])
    label.set_text(f'Получено {k} из 200 отсчётов')
    return line, label

animation = FuncAnimation(fig, update, frames=range(10,201,10), interval=250)
plt.close(fig)
display(HTML('<div class="animation">'+animation.to_jshtml(default_mode='once')+'</div>'))
~~~

</details>

## 4. Временной ряд и стационарность

![Измерения, эталон и внесённые импульсы](assets/temperature.png)

*Измерения, эталон и внесённые импульсы*

**Описательные статистики температуры**

| Индекс | Среднее | СКО | min | max | Размах |
| --- | ---: | ---: | ---: | ---: | ---: |
| Все | 26.8775 | 2.04532 | 24.0625 | 31.8750 | 7.8125 |
| Нагрев | 28.6800 | 1.33396 | 25.1875 | 31.8750 | 6.6875 |
| Стационар | 25.0750 | 0.25654 | 24.0625 | 27.0625 | 3.0000 |

**Описательные статистики ошибки**

| Индекс | Среднее | СКО | min | max | Размах |
| --- | ---: | ---: | ---: | ---: | ---: |
| Нагрев | 0.06508 | 0.31171 | -1.37853 | 2.12394 | 3.50246 |
| Стационар | 0.07500 | 0.25654 | -0.93750 | 2.06250 | 3.00000 |

![Распределения и скользящее среднее в двух режимах](assets/stationarity.png)

*Распределения и скользящее среднее в двух режимах*

<details>
<summary>Код расчёта</summary>

~~~python
t = np.arange(len(values))
bad = reference.impulse.ne(0)
fig, ax = plt.subplots()
ax.plot(t, values.value, lw=1, label='Наблюдение')
ax.plot(t, reference.reference, lw=1.3, label='Эталон модели')
ax.scatter(t[bad], values.value[bad], color='#b44c2c', s=18, label='Внесённый импульс')
ax.axvline(99.5, linestyle=':', color='0.35')
ax.set(xlabel='Время, с', ylabel='Температура, °C')
ax.legend(loc='upper left', ncols=2, fontsize=8)
plt.tight_layout()
plt.show()

joined = values.assign(regime=reference.regime, error=values.value-reference.reference)
def summarize(s):
    return pd.Series({'Среднее':s.mean(),'СКО':s.std(ddof=1),'min':s.min(),
                      'max':s.max(),'Размах':s.max()-s.min()})

print('Статистика температуры, °C')
display(pd.DataFrame({'Все':summarize(joined.value), **{
    name:summarize(g.value) for name,g in joined.groupby('regime')}}).T)
print('Статистика отклонений от эталона, °C')
display(pd.DataFrame({name:summarize(g.error)
                      for name,g in joined.groupby('regime')}).T)
~~~

~~~python
fig, axes = plt.subplots(1, 2, figsize=(8.2,3.1))
for name, g in joined.groupby('regime', sort=False):
    axes[0].hist(g.value, bins=np.arange(22,33,.25), alpha=.55, label=name)
    axes[1].plot(g.index, g.value.rolling(15, min_periods=15).mean(), label=name)
axes[0].set(xlabel='Температура, °C', ylabel='Число отсчётов')
axes[1].set(xlabel='Время, с', ylabel='Скользящее среднее, °C')
for ax in axes:
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
~~~

</details>

## 5. Вывод
На плато скользящее среднее колеблется около постоянного уровня. В режиме нагрева оно растёт из-за изменения самого эталона. Этого достаточно для наглядного выявления тренда, а формальный тест стационарности здесь не проводился. СКО температуры на нагреве учитывает тренд, поэтому шум в режимах сопоставляется по отклонениям от эталона. На временном графике видны единичные скачки и пара соседних отклонений.

## Контрольные вопросы

<details>
<summary>Ответы на вопросы</summary>

1. **Из чего состоит эксперимент?** Задаём условия, опрашиваем датчик, сохраняем данные, проверяем качество и анализируем результат.

2. **Чем симулировать датчик?** Подходят численная модель в Python и эмуляторы микроконтроллеров, например Wokwi при наличии модели нужного компонента.

3. **Почему CSV?** Это простой переносимый формат, который читают таблицы и библиотеки обработки данных.

4. **Как записать CSV в Python?** Используют csv.writer или DataFrame.to_csv с заголовком и без служебного индекса.

5. **Чем строить графики?** Matplotlib строит статические и динамические графики. Для статистических графиков также применяют Seaborn.

6. **Что означает частота дискретизации?** Это число отсчётов в секунду. Высокая частота лучше разрешает быстрые события при условии, что датчик успевает преобразовать сигнал.

7. **Как передавать показания Arduino?** Через последовательный порт отправляют одну строку на отсчёт. На ПК логгер с согласованной скоростью обмена читает и проверяет её.

8. **Зачем временные метки?** По ним определяют интервал, обнаруживают пропуски и сопоставляют измерения с другими рядами.

9. **Какие статистики считать первыми?** Количество, среднее, выборочное СКО, минимум, максимум и размах.

10. **Как увидеть выброс?** Он даёт отделённый от соседних точек скачок. Для подтверждения сверяют условия измерения и применяют локальную оценку отклонения.

</details>

## Источники

1. [Analog Devices. DS18B20 Data Sheet, Rev. 6, разделы Electrical Characteristics и Operation](https://www.analog.com/media/en/technical-documentation/data-sheets/ds18b20.pdf)
2. [Python. sqlite3](https://docs.python.org/3/library/sqlite3.html)

## Воспроизведение расчётов

Откройте [ноутбук Jupyter](repro/analysis.ipynb) из папки `repro` и выполните все ячейки по порядку. [Зависимости](../README.md#запуск-ноутбуков).

- [ds18b20.csv](repro/ds18b20.csv)
- [ds18b20_reference.csv](repro/ds18b20_reference.csv)
- [ds18b20.sqlite](repro/ds18b20.sqlite)
