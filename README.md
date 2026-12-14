# Модель рішень (клон Jev), encoder-only

Підхід 4 із завдання: енкодер **mmBERT-base** (архітектура ModernBERT, багатомовна, тож розуміє й українську) читає разом текст, запитання й варіанти відповідей:

```
[CLS] текст [SEP] запитання [SEP] <|choice|> варіант 1 <|choice|> варіант 2 ... [SEP]
```

Для кожного варіанта модель усереднює вектори його токенів, лінійна голова дає логіт, а softmax по варіантах дає ймовірності. Так/ні (`noul`) зводиться до вибору з двох варіантів, а `score` до вибору серед рівнів; підсумковий `score` дорівнює очікуваному значенню рівня. Модель нічого не генерує (`output_tokens = 0`), тому формат відповіді завжди правильний.

## Структура

| Файл | Що робить |
|---|---|
| `common.py` | формат прикладів, токенізація з розміткою варіантів, модель, `Predictor` |
| `prepare_data.py` | збирає дані з HuggingFace (BoolQ, MNLI, AG News, DBpedia-14, Yelp) у `data/*.jsonl` |
| `synth_data.py` | необов'язково: синтетичні українські дані через OpenAI-сумісний API |
| `split_synth.py` | ділить синтетику на `test_uk.jsonl` і доповнення до `train.jsonl` |
| `train.py` | тренування з ранньою зупинкою, temperature scaling, метрики на тесті |
| `evaluate.py` | accuracy, ECE, NLL, MAE, reliability diagram для будь-якого jsonl |
| `recalibrate.py` | перекалібрувати вже натреновану модель без нового тренування |
| `baseline.py` | zero-shot NLI-baseline на тих самих даних |
| `report.py` | зведена таблиця: наша модель і baseline, англійський та український тести |
| `predict.py` | передбачення для запиту з json-файлу |
| `server.py` | API `POST /v1/systemone` |
| `example_request.json` | приклад запиту із завдання |
| `data/test_uk_manual.jsonl` | 23 ручні українські приклади |
| `run.sh` | увесь пайплайн однією командою |

## Запуск

Потрібна GPU: на T4 одна епоха триває приблизно 22 хв.

```bash
pip install -r requirements.txt
bash run.sh
```

Параметри перевизначаються змінними середовища, наприклад `BATCH=16 GRAD_ACCUM=2 bash run.sh` (при CUDA out of memory) або `EPOCHS=2 bash run.sh`. Значення за замовчуванням ті самі, що були в ноутбуці.

З українською синтетикою: `USE_SYNTH=1 OPENAI_API_KEY=... bash run.sh` (для іншого провайдера додайте `OPENAI_BASE_URL`).

Окремі кроки:

```bash
python prepare_data.py --out data --per_source 4000 --eval_per_source 300
python train.py --train data/train.jsonl --val data/val.jsonl --test data/test.jsonl \
    --epochs 3 --patience 1 --lr 5e-5 --bs 32 --grad_accum 1 --max_len 192 --out out/model
python evaluate.py --model out/model --data data/test_uk_manual.jsonl
python report.py --model out/model
python predict.py --model out/model --request example_request.json
```

Сервер:

```bash
MODEL_DIR=out/model uvicorn server:app --port 8000
curl -X POST localhost:8000/v1/systemone -H 'Content-Type: application/json' -d @example_request.json
```

### У Colab

Завантажте папку проєкту (або zip і `!unzip`), виберіть T4 GPU, далі:

```
%cd decision-model
!pip install -q -r requirements.txt
!bash run.sh
```

## Результати останнього запуску (T4, 3 епохи)

Англійський тест, 1500 прикладів, після калібрування (T = 2,33):

| Тип | n | Наша | Baseline | ECE наша |
|---|---|---|---|---|
| усі | 1500 | **0,846** | 0,737 | 0,028 |
| noul | 408 | 0,779 | 0,799 | 0,069 |
| choice | 792 | 0,913 | 0,803 | 0,019 |
| score | 300 | 0,760 | 0,480 | 0,086 |

- ECE до калібрування 0,106, після 0,028.
- MAE для score: 0,310 рівня (у baseline 0,613).
- Ручний український тест (23 приклади): наша модель 0,783, baseline 0,391.

Baseline (`MoritzLaurer/ModernBERT-base-zeroshot-v2.0`) попередньо навчали, зокрема, на MNLI, AG News і Yelp, тобто на 3 з 5 наших джерел, тому на англійському тесті в нього фора.

## Обмеження та що покращити

- На так/ні модель трохи поступається baseline.
- Приклад із завдання (подвійне списання) модель відносить до `technical` (0,45), а не до `billing` (0,33): бракує доменних даних підтримки. Допомогли б синтетичні українські дані (`USE_SYNTH=1`).
- Також можна взяти більше даних, mmBERT-large або довший контекст.
- Найкраща епоха вибирається за val accuracy, не за NLL/ECE.
