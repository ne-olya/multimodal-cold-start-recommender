# ColdStartRec: рекомендации новых товаров

ColdStartRec решает item cold start: новый товар ещё не имеет просмотров и покупок, но уже может участвовать в персональной выдаче благодаря изображению, названию, описанию и категории. Профиль пользователя строится по эмбеддингам ранее выбранных товаров, а кандидаты ранжируются по cosine similarity с опциональным diversity reranking.


предметные каталоги:

- `business_rules/` — post-retrieval фильтры, ограничения категорий и fallback-политика;
- `simulation/` — stress-сценарии массового запуска SKU и деградации товарного фида.

## Реализовано

- baselines: глобальная популярность, популярность в предпочитаемой категории, item co-occurrence как простой collaborative baseline;
- единое CLIP-пространство изображения, текста и категории;
- взвешенный multimodal item embedding с корректной перенормировкой отсутствующих модальностей;
- user tower как взвешенное среднее истории;
- исключение просмотренного и MMR-подобный diversity penalty;
- Recall@10, NDCG@10, HitRate@10, coverage и category diversity;
- FAISS item index (`index.faiss`) с NumPy fallback, самостоятельные артефакты каталога и Streamlit-сценарий выбора понравившихся товаров.
- обучаемая two-tower модель с MLP item projection, recency-aware user tower и symmetric in-batch contrastive loss;
- temporal leave-last-out split и отдельная агрегированная метрика для новых товаров без leakage.

## Формат данных

Примеры лежат в `data/*.example.csv`. `items.csv` содержит `item_id,title,description,category,image_path,is_new`; `interactions.csv` — `user_id,item_id,event,weight,timestamp`. Рекомендуемые веса событий: view=1, wishlist=2, cart=3, purchase=4. Отрицательный feedback следует хранить отдельно и вычитать из user profile либо использовать в обучаемой модели.

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[ml,demo,dev]'
cp data/items.example.csv data/items.csv
cp data/interactions.example.csv data/interactions.csv
coldstartrec-build --config configs/default.yaml
coldstartrec-train-towers --artifacts artifacts/default --interactions data/interactions.csv
coldstartrec-offline --artifacts artifacts/two_tower --cutoff 2025-01-01T00:00:00Z
python scripts/plot_results.py --input reports/results.csv
streamlit run app.py
pytest -q
```

Для реального запуска добавьте изображения по путям из каталога. Веса CLIP скачиваются при первом построении индекса.

## Дизайн offline-эксперимента

Нельзя делать обычный случайный split взаимодействий: он почти не проверяет cold start. Используйте temporal split. Товары, появившиеся после выбранной даты, помечаются `is_new=true`; их взаимодействия доступны только как test labels, но не для обучения item popularity/CF. История пользователя берётся строго до cutoff.

Сравните пять признаковых режимов: category; text; image; text+image; text+image+behavior. Для первых четырёх user profile всё равно формируется из доступных content embeddings истории; вариант `behavior` добавляет обучаемую user tower или collaborative feature. Отдельно публикуются метрики `all items`, `new items only` и `head/tail users`.

Рекомендуемая таблица `reports/results.csv`: `model, modalities, split_date, recall@10, ndcg@10, hitrate@10, coverage, diversity, new_recall@10, latency_ms`. Coverage считается на всём наборе пользователей, а не внутри одного списка; функция в модуле метрик пригодна для агрегации множества выдач.

## Следующий уровень: обучаемая two-tower модель

Текущая версия является сильным zero-shot baseline. Обучаемый вариант оставляет CLIP features, добавляет проекции `image/text/category -> item_dim`, attention/mean encoder истории для user tower и оптимизирует in-batch sampled softmax. Негативы должны включать товары той же категории и популярные hard negatives. Новые товары в validation/test запрещено использовать как positive при обучении.

## Анализ ошибок

Разбирайте рекомендации по причинам: визуально похожий, но функционально другой товар; шумное описание; слишком широкая категория; доминирование одного события; низкая разнообразность; популярностный bias. Для каждого нового товара полезно вывести ближайших соседей и вклад каждой модальности. Проверяйте catalog coverage, долю новых товаров в выдаче и качество по категориям с разным объёмом данных.

## Production-ограничения

Нужны инкрементальное кодирование новых SKU, версионирование encoder/index, фильтры наличия и цены, бизнес-правила после retrieval, ANN-индекс для большого каталога, A/B-тест и мониторинг CTR/conversion/coverage. Изображения и персональная история требуют контроля доступа и политики хранения. Репозиторий не включает коммерческие данные или веса моделей.
