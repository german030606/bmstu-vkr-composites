# -*- coding: utf-8 -*-
"""Веб-приложение для прогнозирования свойств композиционных материалов.

Запуск из корня проекта:
    streamlit run app/app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / 'models'
RESULT_DIR = ROOT / 'results'

st.set_page_config(
    page_title='Прогнозирование свойств композитов',
    page_icon='🧪',
    layout='wide',
)

# ---------------------------------------------------------------------------
# Загрузка моделей и метаданных
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    reg_features = json.loads((MODEL_DIR / 'reg_features.json').read_text(encoding='utf-8'))
    nn_features = json.loads((MODEL_DIR / 'nn_features.json').read_text(encoding='utf-8'))
    artifacts = {
        'reg_features': reg_features,
        'nn_features': nn_features,
        'modulus': joblib.load(MODEL_DIR / 'best_modulus.joblib'),
        'strength': joblib.load(MODEL_DIR / 'best_strength.joblib'),
        'nn': None,
        'x_scaler': joblib.load(MODEL_DIR / 'nn_x_scaler.joblib'),
        'y_scaler': joblib.load(MODEL_DIR / 'nn_y_scaler.joblib'),
    }
    return artifacts


@st.cache_resource
def load_nn():
    """Нейросеть и TensorFlow загружаются лениво — только при первом обращении."""
    import keras
    return keras.models.load_model(MODEL_DIR / 'nn_matrix_filler.keras')


@st.cache_data
def load_metrics():
    path = RESULT_DIR / 'final_metrics.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    return {}


ART = load_artifacts()
METRICS = load_metrics()

RU = {
    'ratio': 'Соотношение матрица-наполнитель',
    'density': 'Плотность, кг/м3',
    'fiber_modulus': 'Модуль упругости волокна, ГПа',
    'hardener': 'Количество отвердителя, м.%',
    'epoxy': 'Содержание эпоксидных групп, %',
    'flash_point': 'Температура вспышки, °C',
    'surface_density': 'Поверхностная плотность, г/м2',
    'tensile_modulus': 'Модуль упругости при растяжении, ГПа',
    'tensile_strength': 'Прочность при растяжении, МПа',
    'resin': 'Потребление смолы, г/м2',
    'angle': 'Угол нашивки, град',
    'step': 'Шаг нашивки',
    'stitch_density': 'Плотность нашивки',
}

# Границы и шаг ползунков соответствуют диапазонам очищенного датасета
RANGES = {
    'ratio': (0.39, 5.60, 2.93, 0.01),
    'density': (1730.0, 2210.0, 1975.0, 1.0),
    'fiber_modulus': (2.0, 1912.0, 740.0, 1.0),
    'hardener': (17.0, 199.0, 110.0, 0.5),
    'epoxy': (14.2, 33.0, 22.2, 0.1),
    'flash_point': (100.0, 414.0, 286.0, 1.0),
    'surface_density': (0.6, 1400.0, 483.0, 1.0),
    'resin': (33.8, 415.0, 218.0, 0.5),
    'angle': (0.0, 90.0, 0.0, 1.0),
    'step': (0.0, 14.5, 6.9, 0.1),
    'stitch_density': (0.0, 104.0, 57.2, 0.1),
    'tensile_modulus': (64.0, 82.7, 73.3, 0.1),
    'tensile_strength': (1036.0, 3850.0, 2467.0, 1.0),
}


def feature_inputs(features, prefix, columns=3):
    """Формирует поля ввода для списка признаков."""
    values = {}
    cols = st.columns(columns)
    for i, name in enumerate(features):
        low, high, default, step = RANGES[name]
        with cols[i % columns]:
            if name == 'angle':
                values[name] = st.selectbox(RU[name], options=[0, 90], index=0, key=f'{prefix}_angle')
            else:
                values[name] = st.number_input(
                    RU[name], min_value=float(low), max_value=float(high),
                    value=float(default), step=float(step),
                    format='%.2f', key=f'{prefix}_{name}',
                )
    return values


def predict_regression(model, features_order, values):
    X = pd.DataFrame([[values[name] for name in features_order]], columns=features_order)
    return float(model.predict(X)[0])


def predict_ratio(values):
    X = pd.DataFrame([[values[name] for name in ART['nn_features']]], columns=ART['nn_features'])
    Xs = ART['x_scaler'].transform(X)
    pred_scaled = ART['nn'].predict(Xs, verbose=0)
    return float(ART['y_scaler'].inverse_transform(pred_scaled).ravel()[0])


# ---------------------------------------------------------------------------
# Интерфейс
# ---------------------------------------------------------------------------
st.title('Прогнозирование конечных свойств композиционных материалов')
st.caption(
    'ВКР по курсу «Наука о данных: профессиональный уровень (Data Science PRO)», '
    'МГТУ им. Н.Э. Баумана, 2026'
)

with st.sidebar:
    st.header('О приложении')
    st.markdown(
        'Приложение использует модели, обученные на датасете свойств композитов '
        '(1023 наблюдения, 13 переменных). Доступны три режима прогноза.'
    )
    st.markdown('**Модели:**')
    st.markdown('- модуль упругости — SVR;')
    st.markdown('- прочность — случайный лес;')
    st.markdown('- соотношение матрица–наполнитель — нейронная сеть MLP.')
    st.divider()
    st.caption(
        'Точность моделей ограничена качеством исходных данных: '
        'синтетическая часть датасета не содержит устойчивой связи признаков с откликом.'
    )

tab1, tab2, tab3 = st.tabs([
    'Модуль упругости при растяжении',
    'Прочность при растяжении',
    'Соотношение матрица–наполнитель',
])

with tab1:
    st.subheader('Прогноз модуля упругости при растяжении')
    st.write('Введите характеристики материала и нажмите кнопку расчёта.')
    values1 = feature_inputs(ART['reg_features'], 'mod')
    if st.button('Рассчитать модуль упругости', type='primary', key='btn_modulus'):
        prediction = predict_regression(ART['modulus'], ART['reg_features'], values1)
        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric('Прогноз', f'{prediction:.2f} ГПа')
        with col2:
            r2 = METRICS.get('modulus', {}).get('R2 test')
            st.info(f'Коэффициент детерминации на тестовой выборке: R² = {r2:+.3f}. '
                    'Прогноз носит справочный характер.')

with tab2:
    st.subheader('Прогноз прочности при растяжении')
    st.write('Введите характеристики материала и нажмите кнопку расчёта.')
    values2 = feature_inputs(ART['reg_features'], 'str')
    if st.button('Рассчитать прочность', type='primary', key='btn_strength'):
        prediction = predict_regression(ART['strength'], ART['reg_features'], values2)
        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric('Прогноз', f'{prediction:.0f} МПа')
        with col2:
            r2 = METRICS.get('strength', {}).get('R2 test')
            st.info(f'Коэффициент детерминации на тестовой выборке: R² = {r2:+.3f}. '
                    'Прогноз носит справочный характер.')

with tab3:
    st.subheader('Рекомендация соотношения матрица–наполнитель')
    st.write(
        'Введите двенадцать характеристик материала, включая модуль упругости и прочность '
        'при растяжении. Нейронная сеть рекомендует соотношение матрица–наполнитель.'
    )
    values3 = feature_inputs(ART['nn_features'], 'nn')
    if st.button('Получить рекомендацию', type='primary', key='btn_ratio'):
        try:
            ART['nn'] = load_nn()
            prediction = predict_ratio(values3)
            col1, col2 = st.columns([1, 2])
            with col1:
                st.metric('Рекомендация', f'{prediction:.2f}')
            with col2:
                r2 = METRICS.get('nn_ratio', {}).get('test', {}).get('R2')
                st.info(f'Коэффициент детерминации на тестовой выборке: R² = {r2:+.3f}. '
                        'Рекомендация носит справочный характер.')
        except Exception as exc:
            st.error(f'Не удалось выполнить прогноз: {exc}')

st.divider()
st.caption(
    'Диапазоны входных значений соответствуют очищенному датасету. '
    'Выход за пределы диапазона снижает надёжность прогноза.'
)
