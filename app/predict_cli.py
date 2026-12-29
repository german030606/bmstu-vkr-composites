# -*- coding: utf-8 -*-
"""Интерфейс командной строки для прогнозирования свойств композитов.

Примеры:
    python app/predict_cli.py --target modulus --ratio 2.9 --density 1976 \
        --fiber-modulus 740 --hardener 110 --epoxy 22 --flash-point 286 \
        --surface-density 483 --resin 218 --angle 45 --step 6.9 --stitch-density 57

    python app/predict_cli.py --target ratio --ratio 2.9 ... \
        --tensile-modulus 73.3 --tensile-strength 2467
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / 'models'


def build_parser():
    parser = argparse.ArgumentParser(description='Прогноз свойств композиционного материала')
    parser.add_argument('--target', choices=['modulus', 'strength', 'ratio'], default='modulus',
                        help='что прогнозировать: modulus, strength или ratio')
    parser.add_argument('--ratio', type=float, required=True, help='соотношение матрица-наполнитель')
    parser.add_argument('--density', type=float, required=True, help='плотность, кг/м3')
    parser.add_argument('--fiber-modulus', type=float, required=True, help='модуль упругости волокна, ГПа')
    parser.add_argument('--hardener', type=float, required=True, help='количество отвердителя, м.%%')
    parser.add_argument('--epoxy', type=float, required=True, help='содержание эпоксидных групп, %%')
    parser.add_argument('--flash-point', type=float, required=True, help='температура вспышки, C')
    parser.add_argument('--surface-density', type=float, required=True, help='поверхностная плотность, г/м2')
    parser.add_argument('--resin', type=float, required=True, help='потребление смолы, г/м2')
    parser.add_argument('--angle', type=float, required=True, help='угол нашивки, град')
    parser.add_argument('--step', type=float, required=True, help='шаг нашивки')
    parser.add_argument('--stitch-density', type=float, required=True, help='плотность нашивки')
    parser.add_argument('--tensile-modulus', type=float, default=73.3, help='модуль упругости при растяжении, ГПа')
    parser.add_argument('--tensile-strength', type=float, default=2467.0, help='прочность при растяжении, МПа')
    return parser


def main():
    args = build_parser().parse_args()
    values = {
        'ratio': args.ratio,
        'density': args.density,
        'fiber_modulus': args.fiber_modulus,
        'hardener': args.hardener,
        'epoxy': args.epoxy,
        'flash_point': args.flash_point,
        'surface_density': args.surface_density,
        'resin': args.resin,
        'angle': args.angle,
        'step': args.step,
        'stitch_density': args.stitch_density,
        'tensile_modulus': args.tensile_modulus,
        'tensile_strength': args.tensile_strength,
    }

    if args.target == 'modulus':
        features = json.loads((MODEL_DIR / 'reg_features.json').read_text(encoding='utf-8'))
        model = joblib.load(MODEL_DIR / 'best_modulus.joblib')
        prediction = model.predict(pd.DataFrame([[values[f] for f in features]], columns=features))[0]
        print(f'Модуль упругости при растяжении: {prediction:.2f} ГПа')

    elif args.target == 'strength':
        features = json.loads((MODEL_DIR / 'reg_features.json').read_text(encoding='utf-8'))
        model = joblib.load(MODEL_DIR / 'best_strength.joblib')
        prediction = model.predict(pd.DataFrame([[values[f] for f in features]], columns=features))[0]
        print(f'Прочность при растяжении: {prediction:.0f} МПа')

    else:
        import keras
        features = json.loads((MODEL_DIR / 'nn_features.json').read_text(encoding='utf-8'))
        x_scaler = joblib.load(MODEL_DIR / 'nn_x_scaler.joblib')
        y_scaler = joblib.load(MODEL_DIR / 'nn_y_scaler.joblib')
        model = keras.models.load_model(MODEL_DIR / 'nn_matrix_filler.keras')
        X = pd.DataFrame([[values[f] for f in features]], columns=features)
        prediction = model.predict(x_scaler.transform(X), verbose=0)
        prediction = y_scaler.inverse_transform(prediction).ravel()[0]
        print(f'Рекомендованное соотношение матрица-наполнитель: {prediction:.2f}')


if __name__ == '__main__':
    main()
