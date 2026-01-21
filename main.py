import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from joblib import dump
import numpy as np
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')


def load_data():
    """Загрузка всех необходимых файлов с проверкой"""
    try:
        train_labels = pd.read_csv('data/train_labels.csv', sep=';')
        train_requests = pd.read_csv('data/train.csv', sep=';')
        test_requests = pd.read_csv('data/test.csv', sep=';')
        test_users = pd.read_csv('data/test_users.csv', sep=';')
        ref_vec = pd.read_csv('data/referer_vectors.csv', sep=';')  # Add sep=';' here

        geo = pd.read_csv('data/geo_info.csv', sep=';').rename(columns={'timezone': 'timezone_id'})

        # Проверка обязательных столбцов
        required_columns = {
            'train_labels': ['user_id', 'target'],
            'train.csv': ['user_id', 'geo_id', 'request_ts'],
            'test.csv': ['user_id', 'geo_id', 'request_ts'],
            'referer_vectors.csv': ['referer'] + [f'component{i}' for i in range(10)],
            'geo_info.csv': ['geo_id', 'country_id', 'region_id', 'timezone_id']
        }

        # Проверка наличия всех необходимых столбцов
        for df_name, df in [('train_labels', train_labels),
                            ('train.csv', train_requests),
                            ('test.csv', test_requests),
                            ('referer_vectors.csv', ref_vec),
                            ('geo_info.csv', geo)]:
            missing_cols = [col for col in required_columns[df_name] if col not in df.columns]
            if missing_cols:
                raise ValueError(f"В файле {df_name} отсутствуют обязательные столбцы: {missing_cols}")

        return train_labels, train_requests, test_requests, test_users, ref_vec, geo

    except Exception as e:
        raise ValueError(f"Ошибка при загрузке данных: {str(e)}")


def preprocess(df, ref_vec, geo):
    """Предобработка данных с обработкой ошибок"""
    try:
        # Обработка временных меток
        df['request_ts'] = pd.to_datetime(df['request_ts'], errors='coerce')
        df['hour'] = df['request_ts'].dt.hour.fillna(12)
        df['dayofweek'] = df['request_ts'].dt.dayofweek.fillna(0)

        # Обработка referer
        if 'referer' in df.columns:
            # Безопасное извлечение domain и path
            referer_split = df['referer'].str.extract(r'([^/]+)(/.*)?')
            df['domain'] = referer_split[0].fillna('unknown')
            df['path'] = referer_split[1].fillna('')

            if 'referer' in ref_vec.columns:
                df = df.merge(ref_vec, on='referer', how='left')
        else:
            df['domain'] = 'unknown'
            df['path'] = ''

        for i in range(10):
            if f'component{i}' not in df.columns:
                df[f'component{i}'] = 0.0

        # Объединение с геоданными
        df = df.merge(geo, on='geo_id', how='left')

        geo_cols = ['country_id', 'region_id', 'timezone_id']
        for col in geo_cols:
            if col in df.columns:
                df[col] = df[col].fillna('missing')

        return df

    except Exception as e:
        raise ValueError(f"Ошибка при предобработке данных: {str(e)}")


def build_user_features(df):
    """Создание признаков на уровне пользователя"""
    try:
        cat_cols = ['country_id', 'region_id', 'timezone_id', 'domain', 'path']
        for c in cat_cols:
            if c in df.columns:
                df[c] = df[c].fillna('missing')
                df[c] = LabelEncoder().fit_transform(df[c].astype(str))

        # Создание словаря для агрегации
        agg_dict = {
            'geo_id': ['nunique'],
            'country_id': ['first', 'nunique'],
            'region_id': ['first', 'nunique'],
            'timezone_id': ['first', 'nunique'],
            'hour': ['mean', 'std', 'nunique'],
            'dayofweek': ['mean', 'std', 'nunique'],
            'domain': ['first', 'nunique'],
            'path': ['first', 'nunique']
        }

        comp_cols = [f'component{i}' for i in range(10) if f'component{i}' in df.columns]
        for c in comp_cols:
            agg_dict[c] = ['mean', 'std']

        # Агрегация признаков
        features = df.groupby('user_id').agg(agg_dict)

        features.columns = ['_'.join(col).strip() for col in features.columns]

        features['actions_count'] = df.groupby('user_id').size()

        features = features.fillna(0)

        return features

    except Exception as e:
        raise ValueError(f"Ошибка при создании признаков: {str(e)}")


def main():
    """Обучение модели"""
    print(f"{datetime.now()} - Начало работы")

    try:
        # Загрузка данных
        print(f"{datetime.now()} - Загрузка данных...")
        train_labels, tr_req, te_req, te_users, ref_vec, geo = load_data()

        # Предобработка
        print(f"{datetime.now()} - Предобработка train данных...")
        tr_req = preprocess(tr_req, ref_vec, geo)

        print(f"{datetime.now()} - Предобработка test данных...")
        te_req = preprocess(te_req, ref_vec, geo)

        # Создание признаков
        print(f"{datetime.now()} - Создание признаков для train...")
        X_train = build_user_features(tr_req)

        print(f"{datetime.now()} - Создание признаков для test...")
        X_test = build_user_features(te_req)

        # Объединение с метками
        train_data = X_train.merge(train_labels, on='user_id')

        # Проверка, что есть данные для обучения
        if len(train_data) == 0:
            raise ValueError("Нет данных для обучения после объединения признаков и меток")

        # Разделение на train/val
        print(f"{datetime.now()} - Разделение данных...")
        X = train_data.drop(columns=['user_id', 'target'])
        y = train_data['target']

        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)

        # Обучение модели
        print(f"{datetime.now()} - Обучение модели...")
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        clf.fit(X_tr, y_tr)

        # Оценка модели
        print(f"{datetime.now()} - Оценка модели...")
        val_pred = clf.predict(X_val)
        print(f"Accuracy: {accuracy_score(y_val, val_pred):.4f}")
        print(f"F1-score: {f1_score(y_val, val_pred):.4f}")

        # Предсказание для тестовых данных
        print(f"{datetime.now()} - Предсказание для test данных...")
        missing_cols = set(X_tr.columns) - set(X_test.columns)
        extra_cols = set(X_test.columns) - set(X_tr.columns)

        for col in missing_cols:
            X_test[col] = 0

        X_test = X_test[X_tr.columns]

        preds = clf.predict(X_test)

        # Сохранение результатов
        print(f"{datetime.now()} - Сохранение результатов...")
        submission = pd.DataFrame({
            'user_id': X_test.index,
            'target': preds.astype(int)
        })

        # Проверяем, что все test_users есть в результатах
        missing_users = set(te_users['user_id']) - set(submission['user_id'])
        if missing_users:
            print(f"Предупреждение: {len(missing_users)} пользователей из test_users.csv отсутствуют в результатах")
            missing_df = pd.DataFrame({'user_id': list(missing_users), 'target': 0})
            submission = pd.concat([submission, missing_df], ignore_index=True)

        submission.to_csv('predictions.csv', index=False)

        # Сохранение модели
        dump(clf, 'gender_classifier.joblib')
        print(f"{datetime.now()} - Готово! predictions.csv и gender_classifier.joblib сохранены.")

    except Exception as e:
        print(f"{datetime.now()} - Ошибка: {str(e)}")
        raise


if __name__ == "__main__":
    main()
