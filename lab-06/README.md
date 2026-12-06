[Все практические работы](../README.md)

# Практическая работа № 6. Фильтрация показаний и подбор параметров

**Вариант 1 повышенного уровня**

<details>
<summary>Авторы и сведения об отчёте</summary>

- **Выполнили** Зорькин Арсений Станиславович, Мовсесян Самвел Джонович, Сусло Антон Игоревич
- **Группа** ПИЖ-б-о-25-2(1)
- **Проверил** Самойлов Филипп Владимирович, доцент МИБК
- **Вуз** Северо-Кавказский федеральный университет, Ставрополь, 2026

</details>

## 1. Условие и критерий
Используем CSV занятия № 4 с гауссовским шумом, квантованием и импульсами. Эталон модели позволяет оценить отклонения даже на нагреве. В каждой серии отсчёты 1-70 отведены на подбор, 71-100 - на контроль. Алгоритм применяется отдельно в каждом режиме. Он использует только текущий и предыдущие отсчёты.

Выбор по сетке минимизирует объединённое СКО ошибки на участках подбора. Первые 20 отсчётов исключаем из подбора для одинакового периода прогрева всех фильтров. Веса режимов равны. Для SNR в качестве полезного сигнала используем эталон в °C на заданном общем масштабе. SNR равен 10 log₁₀ отношения средней мощности эталона к средней мощности ошибки. Абсолютный SNR зависит от нуля шкалы. Его прирост при фиксированном эталоне определяется отношением мощностей ошибок.

<details>
<summary>Перебор параметров</summary>

| Фильтр | Параметры | СКО ошибки подбора, °C |
| --- | --- | ---: |
| Скользящее среднее | (3,) | 0.15980 |
| Скользящее среднее | (5,) | 0.13020 |
| Скользящее среднее | (7,) | 0.11307 |
| Скользящее среднее | (11,) | 0.09726 |
| Скользящее среднее | (21,) | 0.14772 |
| Медианный | (3,) | 0.20533 |
| Медианный | (5,) | 0.05616 |
| Медианный | (7,) | 0.06332 |
| Экспоненциальный | (0.1,) | 0.12583 |
| Экспоненциальный | (0.3,) | 0.11630 |
| Экспоненциальный | (0.5,) | 0.15348 |
| Экспоненциальный | (0.7,) | 0.18672 |
| Медиана + среднее | (3, 3) | 0.14909 |
| Медиана + среднее | (3, 5) | 0.11859 |
| Медиана + среднее | (3, 7) | 0.10270 |
| Медиана + среднее | (5, 3) | 0.06249 |
| Медиана + среднее | (5, 5) | 0.07295 |
| Медиана + среднее | (5, 7) | 0.08511 |
| Медиана + среднее | (7, 3) | 0.07046 |
| Медиана + среднее | (7, 5) | 0.08138 |
| Медиана + среднее | (7, 7) | 0.09404 |

</details>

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

from itertools import product
from collections import deque
import json
from numpy.lib.stride_tricks import sliding_window_view

Q = 0.0625
SEED = 20261002
~~~

~~~python
def load_demo():
    values = pd.read_csv('ds18b20.csv', parse_dates=['timestamp'])
    reference = pd.read_csv('ds18b20_reference.csv', parse_dates=['timestamp'])
    data = values.merge(reference, on='timestamp', validate='one_to_one').sort_values('timestamp')
    assert len(data) == len(values) == len(reference) == 200
    assert data.timestamp.diff().dropna().dt.total_seconds().eq(1).all()
    np.testing.assert_allclose(data.value, data.clean + data.impulse)
    return data.assign(error=data.value - data.reference)


def causal_mean(x, w):
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


def causal_median(x, w):
    return pd.Series(x).rolling(w, min_periods=1).median().to_numpy()


def exp_filter(x, alpha):
    return pd.Series(x).ewm(alpha=alpha, adjust=False).mean().to_numpy()


def hampel(x, floor=0., confirm=False, fixed=None):
    """Use previous raw samples. Accept the third compatible new-level candidate."""
    x = np.asarray(x, dtype=float)
    if len(x) < 10:
        return x.copy()
    windows = sliding_window_view(x, 9)[:-1]
    medians = np.median(windows, axis=1)
    mads = np.median(np.abs(windows - medians[:, None]), axis=1)
    threshold = np.maximum(3 * 1.4826 * mads, floor) if fixed is None else np.full_like(mads, fixed)
    out = x.copy()
    if not confirm:
        out[9:] = np.where(abs(x[9:] - medians) > threshold, medians, x[9:])
        return out
    candidates = deque(maxlen=3)
    override = None
    for i in range(9, len(x)):
        val = x[i]
        m, h = medians[i-9], threshold[i-9]
        if override is not None:
            w = np.array(override)
            m = np.median(w)
            h = max(3 * 1.4826 * np.median(abs(w-m)), floor)
        if abs(val-m) <= h:
            candidates.clear()
        else:
            out[i] = m
            sign = np.sign(val-m)
            if candidates and sign != candidates[-1][1]:
                candidates.clear()
            candidates.append((val, sign, m, h))
            if len(candidates) == 3:
                triple = np.array([c[0] for c in candidates])
                first = candidates[0]
                if np.all(first[1] * (triple-first[2]) > first[3]) and np.ptp(triple) <= 2*Q:
                    out[i] = val
                    override = deque([float(np.median(triple))]*9, maxlen=9)
                    end = i + 9
                    candidates.clear()
                    continue
        if override is not None:
            override.append(val)
            if i >= end:
                override = None
    return out


def rmse(y, x):
    return np.sqrt(np.mean((y-x)**2))
~~~

~~~python
d = load_demo()
regimes = [g for _,g in d.groupby('regime',sort=False)]
grids = {
    'Скользящее среднее': [((w,),lambda x,w=w:causal_mean(x,w)) for w in [3,5,7,11,21]],
    'Медианный': [((w,),lambda x,w=w:causal_median(x,w)) for w in [3,5,7]],
    'Экспоненциальный': [((a,),lambda x,a=a:exp_filter(x,a)) for a in [.1,.3,.5,.7]],
    'Медиана + среднее': [((m,w),lambda x,m=m,w=w:causal_mean(causal_median(x,m),w))
                          for m,w in product([3,5,7],[3,5,7])],
}
def apply(fn):
    return [fn(g.value.to_numpy()) for g in regimes]

def sq_std(outputs, part):
    pieces = [(y-g.reference.to_numpy())[part] for y,g in zip(outputs,regimes)]
    return np.sqrt(np.mean([e.var(ddof=1) for e in pieces]))

best = {}
search = []
for family, candidates in grids.items():
    ranking = []
    for params, fn in candidates:
        output = apply(fn)
        score = sq_std(output,slice(20,70))
        search.append([family,str(params),score])
        ranking.append((score,params,output))
    best[family] = min(ranking,key=lambda item:item[0])
display(pd.DataFrame(search, columns=['Фильтр','Параметры','СКО ошибки подбора, °C']))
~~~

</details>

## 2. Контрольная выборка

**Метрики на контрольной выборке**

| Метод | Параметры | СКО, °C | Улучшение, % | SNR, дБ | RMSE, °C |
| --- | --- | ---: | ---: | ---: | ---: |
| Вход | - | 0.37782 | 0.00000 | 36.96386 | 0.38970 |
| Скользящее среднее | (11,) | 0.08608 | 77.21793 | 46.41775 | 0.13123 |
| Медианный | (5,) | 0.03699 | 90.20874 | 54.63602 | 0.05095 |
| Экспоненциальный | (0.3,) | 0.14180 | 62.46876 | 43.79582 | 0.17748 |
| Медиана + среднее | (5, 3) | 0.03219 | 91.48004 | 55.58053 | 0.04570 |
| Модификация Хэмпела | фикс. | 0.05726 | 84.84453 | 51.76677 | 0.07089 |

На контроле наименьший RMSE у метода «Медиана + среднее» с параметрами (5, 3). RMSE составляет 0.0457 °C. Это сравнение на контрольном отрезке. Подбор внутри семейств завершён до него.

<details>
<summary>Код расчёта</summary>

~~~python
best['Модификация Хэмпела'] = (np.nan,'фикс.',apply(lambda x:hampel(x,2*Q,True)))
raw = [g.value.to_numpy() for g in regimes]
ref = np.concatenate([g.reference.to_numpy()[70:] for g in regimes])
raw_sigma = sq_std(raw,slice(70,None))
def metrics(name, params, outputs):
    y = np.concatenate([a[70:] for a in outputs])
    sigma = sq_std(outputs,slice(70,None))
    error_power = np.mean((y-ref)**2)
    return [name,str(params),sigma,100*(1-sigma/raw_sigma),
            10*np.log10(np.mean(ref**2)/error_power),np.sqrt(error_power)]
rows = [metrics('Вход','-',raw)]+[metrics(name,entry[1],entry[2]) for name,entry in best.items()]
result = pd.DataFrame(rows,columns=['Метод','Параметры','СКО, °C','Улучшение, %','SNR, дБ','RMSE, °C'])
display(result)
winner = result.iloc[1:].sort_values('RMSE, °C').iloc[0]
display(Markdown(f'На контроле наименьший RMSE у метода «{winner["Метод"]}» '
                 f'с параметрами {winner["Параметры"]}. RMSE составляет {winner["RMSE, °C"]:.4f} °C. '
                 'Это сравнение на контрольном отрезке. Подбор внутри семейств завершён до него.'))
~~~

</details>

## 3. Временные ряды, остатки и спектр

![Сравнение выходов фильтров и остатков при нагреве](assets/filter-comparison.png)

*Сравнение выходов фильтров и остатков при нагреве*

![Односторонние спектры ошибок на стационарном участке](assets/error-spectrum.png)

*Односторонние спектры ошибок на стационарном участке*

<details>
<summary>Код расчёта</summary>

~~~python
fig, axes = plt.subplots(2,1,figsize=(8.2,5.3),sharex=True)
g=regimes[1]
t=np.arange(len(g))
axes[0].plot(t,g.value,label='Вход',lw=0.9,color='0.55')
axes[0].plot(t,g.reference,label='Эталон',lw=1.8,color='#183657')
for name,(_,_,outputs) in best.items():
    axes[0].plot(t,outputs[1],label=name,lw=1)
    axes[1].plot(t,g.value.to_numpy()-outputs[1],label=name,lw=.9)
for ax in axes:
    ax.axvline(69.5,ls=':',color='0.3')
axes[0].set(ylabel='Температура, °C')
axes[0].legend(ncols=3,fontsize=7)
axes[1].set(xlabel='Время с начала нагрева, с',ylabel='Вход − выход, °C')
plt.tight_layout()
plt.show()

# One-sided amplitude spectrum of mean-centered stationary errors.
fig, ax=plt.subplots()
g=regimes[0]
def spectrum(y):
    e = y - g.reference.to_numpy()
    e = e - e.mean()
    a = 2*np.abs(np.fft.rfft(e))/len(e)
    a[[0,-1]] /= 2
    return np.fft.rfftfreq(len(e),d=1),a
for name,y in [('Вход',g.value.to_numpy())]+[(k,v[2][0]) for k,v in best.items()]:
    f,a = spectrum(y)
    ax.plot(f,a,label=name,lw=1)
ax.set(xlabel='Частота, Гц',ylabel='Амплитуда, °C')
ax.legend(fontsize=8,ncols=2)
plt.tight_layout()
plt.show()
~~~

</details>

## 4. Вывод
Уменьшение СКО после удачной фильтрации означает более стабильную ошибку. RMSE учитывает ещё смещение и задержку относительно эталона. Большое окно сильнее сглаживает высокие частоты, но запаздывает на нагреве. Медиана устойчива к короткой группе, пока она занимает меньше половины окна. Каскад проверен с подбором двух окон. Подавление спектральных компонентов на стационарном участке не подтверждает сохранение перехода. Поэтому оценка включает обе части ряда.

## Контрольные вопросы

<details>
<summary>Ответы на вопросы</summary>

1. **Какие шумы встречаются?** Гауссовский шум, импульсные выбросы, периодическая наводка, дрейф и квантование.

2. **Что такое SNR?** Отношение мощности сигнала к мощности шума, обычно в децибелах. Оно растёт, если остаточная ошибка уменьшается при том же эталоне.

3. **Как работает скользящее среднее?** Усредняет текущий и предыдущие отсчёты окна. Размер окна определяет сглаживание и запаздывание.

4. **Чем отличается медиана?** Медиана зависит от порядков, поэтому единичное крайнее значение не тянет результат за собой.

5. **Какой шум подавляет медиана?** В первую очередь импульсы и короткие группы, не составляющие большинство в окне.

6. **Как устроено экспоненциальное сглаживание?** Новый выход равен сумме текущего входа с весом α и прошлого выхода с весом 1 − α. Большое α ускоряет реакцию.

7. **Зачем нечётное окно?** Оно даёт единственный центральный порядковый элемент. При чётном окне обычно усредняют два средних элемента.

8. **Как оценить эффект?** Сравнивают СКО ошибки, RMSE, SNR, задержку и ложные исправления относительно одинаковой базы.

9. **Что лучше при импульсе?** Локальная медиана или робастное правило Хэмпела, если помеха короче эффективной длины окна.

10. **Что даёт большое окно?** Сильнее сглаживает и задерживает быстрые изменения.

11. **Когда удобно экспоненциальное сглаживание?** В потоке с ограниченной памятью, где достаточно одного предыдущего выхода.

12. **Как понимать остаток?** Разность входа и выхода показывает удалённую часть, куда может попасть полезный сигнал.

13. **Что происходит с разрешением во времени?** Фильтр теряет часть быстрых изменений и вводит задержку.

14. **Когда полезен каскад?** Медиана может подавить импульсы, а последующее среднее сгладить остаточный шум. Задержки проверяют на переходах.

15. **Как подобрать α?** Перебрать значения по фиксированной метрике на участке подбора и проверить выбранное значение на отложенных данных.

</details>

## Источники

1. [Analog Devices. DS18B20 Data Sheet, Rev. 6, разделы Electrical Characteristics и Operation](https://www.analog.com/media/en/technical-documentation/data-sheets/ds18b20.pdf)
2. [Pearson R. K. и др. Generalized Hampel Filters. 2016. DOI 10.1186/s13634-016-0383-6](https://doi.org/10.1186/s13634-016-0383-6)
3. [Liu H., Shah S., Jiang W. On-line outlier detection and data cleaning. 2004. DOI 10.1016/j.compchemeng.2004.01.009](https://doi.org/10.1016/j.compchemeng.2004.01.009)

## Приложение А. Проверка на открытом журнале DS18B20
Использован журнал физических измерений E-Tinkers на Raspberry Pi с номинальным периодом 10 мин. [Исходный журнал](repro/e-tinkers_ds18b20.log) и [лицензия](repro/e-tinkers_LICENSE.txt) находятся в папке расчётов. Берём первые 144 строки по порядку. Группу значений 85 °C отмечаем как подозрительную, когда показания до и после неё отличаются от 85 °C больше чем на 10 °C. Это правило учитывает и одиночные, и соседние скачки. Температура 85 °C входит в рабочий диапазон DS18B20, поэтому само числовое совпадение не доказывает ошибку.

Для численного контроля отдельно создаём копию физического ряда с известными искусственными импульсами. Показания 85 °C имеют неизвестный статус, поэтому в копии их замещаем интерполяцией для непрерывности и исключаем из метрик. Для настройки используем первую часть, для оценки вторую. Проверка относится к восстановлению записанного ряда. Истинная температура воздуха и метрологическая погрешность по этому журналу неизвестны.

Источник. [E-Tinkers. DS18B20 data analysis using Pandas](https://www.e-tinkers.com/2017/09/ds18b20-data-analysis-using-pandas/). [Исходный журнал и лицензия](https://github.com/e-tinkers/ds18b20).

**Метрики на открытом журнале**

| Метод | Параметры | СКО, °C | RMSE, °C |
| --- | --- | ---: | ---: |
| Вход | - | 0.64051 | 0.63246 |
| Скользящее среднее | (3,) | 0.60055 | 0.59612 |
| Медианный | (3,) | 0.63349 | 0.64114 |
| Экспоненциальный | (0.7,) | 0.54283 | 0.53648 |
| Медиана + среднее | (3, 3) | 0.78336 | 0.79830 |
| Модификация Хэмпела | фикс. | 0.91931 | 0.91376 |

~~~text
Минимальный RMSE на контрольной части: Экспоненциальный, 0.5365 °C.
Длина фрагмента: 144 . Подозрительных отсчётов: 17
Заменено из подозрительных: 17
Медианный интервал, с: 600.0
~~~

![Исходный журнал DS18B20 и результат адаптивной обработки](assets/sensor-log.png)

*Исходный журнал DS18B20 и результат адаптивной обработки*

<details>
<summary>Код расчёта</summary>

~~~python
log = pd.read_csv('e-tinkers_ds18b20.log',sep=r'\s+',names=['timestamp','millidegrees']).iloc[:144].copy()
time = pd.to_datetime(log.timestamp,format='%Y-%m-%d_%H:%M:%S')
assert time.is_monotonic_increasing
y = log.millidegrees.astype(float)/1000
at_85 = y.eq(85).to_numpy()
positions = np.flatnonzero(at_85)
groups = np.split(positions, np.flatnonzero(np.diff(positions)>1)+1)
suspicious = np.zeros(len(y), dtype=bool)
for group in groups:
    if not len(group):
        continue
    first,last = group[0],group[-1]
    if first>0 and last<len(y)-1 and abs(y.iloc[first-1]-85)>10 and abs(y.iloc[last+1]-85)>10:
        suspicious[group] = True
pre = y.mask(at_85).interpolate(limit_direction='both').to_numpy()
usable = ~at_85
injected_at = np.array([20,40,60,80,104,124,125,134])
assert usable[injected_at].all()
corrupted = pre.copy()
corrupted[injected_at] += [2,-2,2,-2,2,-2,-2,2]
train = usable & (np.arange(len(y))>=20) & (np.arange(len(y))<96)
test = usable & (np.arange(len(y))>=96)
methods = [('Вход','-',corrupted)]
for name,options in grids.items():
    params,fn = min(options,key=lambda item:np.std((item[1](corrupted)-pre)[train],ddof=1))
    methods.append((name,str(params),fn(corrupted)))
methods.append(('Модификация Хэмпела','фикс.',hampel(corrupted,2*Q,True)))
field = pd.DataFrame([(name,params,np.std((out-pre)[test],ddof=1),rmse(out[test],pre[test]))
                      for name,params,out in methods],
                     columns=['Метод','Параметры','СКО, °C','RMSE, °C'])
display(field)
lowest = field.loc[field['RMSE, °C'].idxmin()]
print(f'Минимальный RMSE на контрольной части: {lowest["Метод"]}, {lowest["RMSE, °C"]:.4f} °C.')
corrected = hampel(y.to_numpy(),2*Q,True)
print('Длина фрагмента:',len(y),'. Подозрительных отсчётов:',int(suspicious.sum()))
print('Заменено из подозрительных:',int(np.sum(corrected[suspicious] != y[suspicious])))
print('Медианный интервал, с:',time.diff().dt.total_seconds().median())
fig,ax=plt.subplots()
ax.plot(np.arange(len(y)),y,label='Физический журнал',lw=1)
ax.plot(np.arange(len(y)),corrected,label='После адаптивной обработки',lw=1.2)
ax.set(xlabel='Номер отсчёта',ylabel='Температура, °C')
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
~~~

</details>

Шаг между измерениями в журнале существенно больше, чем в опыте № 4. Для физического журнала сравнивается локальная форма и ошибка восстановления на общей шкале °C. Порог задержки в секундах из итоговой статьи к нему не применяется.

## Приложение Б. Расчёт для итоговой статьи
Это отдельный имитационный опыт по плану занятия № 1. Он не используется в подборе выше. Модель включает 72 000 отсчётов, четыре режима, десять повторов на режим и три виртуальных экземпляра. Первые два повтора каждого режима оставлены предварительными. Настройки адаптивного алгоритма фиксированы. Остальные восемь повторов используются для проверки. Для каждого плато применены одиночные и парные импульсы амплитуд 0,5, 1 и 2 °C при долях 1 % и 5 %.

**Метрики расширенного эксперимента для статьи**

| Фильтр | RMSE, °C | Минимум R, % | Среднее R, % | Макс. среднее ложных исправлений, % | Макс. задержка, с |
| --- | ---: | ---: | ---: | ---: | ---: |
| Вход | 0.19020 | 0.00000 | 0.00000 | 0.00000 | 0.0 |
| Медиана 5 | 0.04509 | -21.50334 | 62.41093 | 50.02820 | 2.0 |
| Модификация | 0.01085 | 65.29461 | 91.57090 | 0.74732 | 2.0 |
| Порог 0,25 | 0.00764 | 86.41438 | 94.61185 | 0.00000 | 4.0 |
| Среднее 5 | 0.11105 | -25.59064 | 34.55150 | 90.58094 | 3.0 |
| Только минимум | 0.01087 | 65.10047 | 91.54870 | 0.75437 | 2.0 |
| Только три отсчёта | 0.03683 | 13.42900 | 68.94351 | 33.39679 | 2.0 |
| Хэмпел | 0.03577 | 18.67452 | 69.86012 | 32.60011 | 2.0 |

~~~text
95-процентный бутстрэп-интервал объединённого уменьшения ошибки: [94.03669123164035, 94.57059004501136]
Худшее сочетание (температура, доля, амплитуда, длина группы): [30, 0.01, 0.5, 2]
В стресс-тесте сохранилось импульсных отсчётов: 1
~~~

<details>
<summary>Код расчёта</summary>

~~~python
def quantize(values):
    return np.rint(values / Q) * Q


def make_mask(n, fraction, amplitude, width, seed):
    rng = np.random.default_rng(seed)
    count = round(n * fraction) // width
    compressed = np.sort(rng.choice(np.arange(9, n-width+1-(count-1)*(width+8)),
                                    size=count, replace=False))
    starts = compressed + np.arange(count)*(width+8)
    mask = np.zeros(n)
    for start, sign in zip(starts, rng.choice([-1, 1], count)):
        mask[start:start+width] = sign * amplitude
    assert np.count_nonzero(mask) == count*width
    assert np.all(np.diff(starts) >= width+9)
    return mask


def filters_for_article(z):
    return {
        'Вход': z,
        'Среднее 5': causal_mean(z, 5),
        'Медиана 5': causal_median(z, 5),
        'Порог 0,25': hampel(z, fixed=0.25),
        'Хэмпел': hampel(z),
        'Только минимум': hampel(z, floor=2*Q),
        'Только три отсчёта': hampel(z, confirm=True),
        'Модификация': hampel(z, floor=2*Q, confirm=True),
    }


def first_cross(x, threshold=29.5, start=60):
    crosses = np.flatnonzero(np.all(sliding_window_view(x >= threshold, 3), axis=1))
    return int(next(i for i in crosses if i >= start))


def experiment():
    """Run frozen settings on held-out repetitions, then bootstrap whole repetitions."""
    rng = np.random.default_rng(SEED+10000)
    values = []
    false = []
    delays = []
    sample = {}
    scenario = 0
    t = np.arange(600)
    # The two initial repetitions are reserved for smoke tests.
    for regime, rep, sensor in product(range(4), range(10), range(3)):
        ref = np.full(600, 20.+5*regime) if regime < 3 else 25+5*(1-np.exp(-np.maximum(t-60, 0)/(12+sensor)))
        x = quantize(ref + (sensor-1)*Q + rng.normal(0, [0.025, 0.04, 0.06, 0.04][regime], 600))
        clean_results = filters_for_article(x)
        if rep < 2:
            assert all(np.isfinite(y).all() for y in clean_results.values())
            continue
        if regime == 3:
            for name, y in clean_results.items():
                delays.append((rep, sensor, name, first_cross(y)-first_cross(x)))
            if not sample.get('heat'):
                sample['heat'] = {k: v[52:116].tolist() for k, v in clean_results.items()}
            continue
        for name, y in clean_results.items():
            false.append((regime, rep, sensor, name, 100*np.mean(y[9:] != x[9:])))
        for fraction, amplitude, width in product([.01,.05], [.5,1.,2.], [1,2]):
            scenario += 1
            z = x + make_mask(len(x), fraction, amplitude, width, SEED+scenario)
            filtered = filters_for_article(z)
            for name, y in filtered.items():
                values.append((20+5*regime, fraction, amplitude, width, rep, sensor, name, rmse(y[9:],x[9:])))
            if regime == 1 and rep == 2 and sensor == 1 and fraction == .05 and amplitude == 2 and width == 2:
                begin = max(9, int(np.flatnonzero(z != x)[0]) - 8)
                sample['pulse'] = {'t': t[begin:begin+55].tolist(), 'Эталон': x[begin:begin+55].tolist()}
                sample['pulse'].update({k:v[begin:begin+55].tolist() for k,v in filtered.items()})
    details = pd.DataFrame(values, columns=['T','fraction','A','width','rep','sensor','method','RMSE'])
    false = pd.DataFrame(false, columns=['regime','rep','sensor','method','false'])
    delays = pd.DataFrame(delays, columns=['rep','sensor','method','delay'])
    keys = ['T','fraction','A','width']
    grouped = details.groupby(keys+['method']).RMSE.mean().unstack()
    reduction = 100*(1-grouped.div(grouped['Вход'], axis=0))
    effects = []
    for name in grouped:
        phase = float(delays.loc[delays.method==name, 'delay'].max())
        effects.append({'method': name, 'rmse': float(grouped[name].mean()),
                        'r_min': float(reduction[name].min()), 'r_avg': float(reduction[name].mean()),
                        'false_max': float(false[false.method==name].groupby('regime')['false'].mean().max()),
                        'delay': phase})
    pairs = (details.groupby(['rep','method']).RMSE.mean().unstack()
             [['Вход','Модификация']].to_numpy())
    idx = np.random.default_rng(SEED+20000).integers(0, len(pairs), (4000,len(pairs)))
    sampled = pairs[idx].mean(axis=1)
    ci = np.quantile(100*(1-sampled[:,1]/sampled[:,0]), [.025,.975]).tolist()
    temperature, fraction, amplitude, width = reduction['Модификация'].idxmin()
    worst = [int(temperature),float(fraction),float(amplitude),int(width)]
    stress = np.full(60, 25.)
    stress[26:29] += 2
    remaining = int(np.count_nonzero(hampel(stress, 2*Q, True)[26:29] != 25.))
    return details, false, delays, {
        'methods': effects, 'bootstrap': ci, 'worst': worst, 'examples': sample,
        'stress_remaining': remaining, 'evaluated': len(grouped),
        'ratio_reduction': float(100*(1-pairs[:,1].mean()/pairs[:,0].mean())),
    }
~~~

~~~python
details, false_flags, delays, article = experiment()
assert article['evaluated'] == 36
assert len(details) == 36*8*3*8
assert len(delays) == 8*3*8
assert len(false_flags) == 3*8*3*8
assert all(np.isfinite(v['rmse']) for v in article['methods'])
# Evidence tables exported by the same cell that generates the article metrics.
details.to_csv('article_rmse.csv',index=False)
false_flags.to_csv('article_false_flags.csv',index=False)
delays.to_csv('article_delays.csv',index=False)
Path('article_metrics.json').write_text(json.dumps(article,ensure_ascii=False,indent=2),encoding='utf-8')
display(pd.DataFrame(article['methods']).rename(columns={
    'method':'Фильтр','rmse':'RMSE, °C','r_min':'Минимум R, %','r_avg':'Среднее R, %',
    'false_max':'Макс. среднее ложных исправлений, %','delay':'Макс. задержка, с'}))
print('95-процентный бутстрэп-интервал объединённого уменьшения ошибки:',article['bootstrap'])
print('Худшее сочетание (температура, доля, амплитуда, длина группы):',article['worst'])
print('В стресс-тесте сохранилось импульсных отсчётов:',article['stress_remaining'])
~~~

</details>

## Воспроизведение расчётов

Откройте [ноутбук Jupyter](repro/analysis.ipynb) из папки `repro` и выполните все ячейки по порядку. [Зависимости](../README.md#запуск-ноутбуков).

- [ds18b20.csv](repro/ds18b20.csv)
- [ds18b20_reference.csv](repro/ds18b20_reference.csv)
- [e-tinkers_ds18b20.log](repro/e-tinkers_ds18b20.log)
- [e-tinkers_LICENSE.txt](repro/e-tinkers_LICENSE.txt)
- [article_rmse.csv](repro/article_rmse.csv)
- [article_false_flags.csv](repro/article_false_flags.csv)
- [article_delays.csv](repro/article_delays.csv)
