**План эксперимента LAION-Face → BLIP-caption → повторная генерация**

Дата проверки проекта: 23 октября 2026 года. Это план разработки; captioning,
генерация, установка зависимостей и пересчёт метрик ещё не запускались.

Уточнённая схема реализована; команды и форматы файлов приведены в
[BLIP_README.md](BLIP_README.md). По согласованию для новых графиков остаются
два расстояния: generated → реальное фото и generated → BLIP-caption этого фото
без модификатора. Перекрёстное сравнение с исходным LAION-caption не требуется.

Цель — проверить, как замена исходного LAION-текста описанием изображения от
`Salesforce/blip-image-captioning-base` меняет близость синтетических изображений
к реальным фотографиям, соответствие тексту и эффект каждого модификатора.
Главное сравнение: прежний и новый caption при одинаковых фото, генераторе,
модификаторе, seed и настройках генерации.

1. **Зафиксировать исходный эксперимент и протокол сравнения.**

   Использовать ровно 1 000 записей из `data/laion_face_keep1k_v1`, в сохранённом
   порядке. Читать эту замороженную выборку через `load_experiment()`, проверять
   SHA-256 фотографий. Сохранить исходные `sample_id`, `base_prompt_id`,
   `image_path`, `sha256`, порядок и snapshot модификаторов. Повторное чтение
   актуальных решений галереи для новой выборки не требуется.

   На момент проверки все три исходных `generation_status.json` сообщают
   `complete=true`, а metadata содержат по 7 000 строк. Уже сохранены FID/KID,
   precision/recall и CLIP-расстояния. Перед повторным использованием результатов
   проверить соответствие их manifest/hash текущим изображениям и протоколу.

   Матрица нового эксперимента: 1 000 BLIP-caption × 7 вариантов × 3 генератора
   = **21 000 новых изображений**, по 7 000 на генератор. Старые изображения
   составляют контрольную ветку; повторная генерация этой ветки не нужна при
   подтверждённом совпадении конфигураций и исходных данных.

   Семь вариантов: `none`, `detail_quality`, `lighting`, `photographic_style`,
   `human_anatomy`, `filename_cue`, `photographic_imperfections`. Каждый prompt
   содержит либо один caption, либо `caption + ", " + modifier_text`.

   Настройки ниже подтверждены сохранёнными `run_config.json`. При реализации
   источником настроек должны быть сами конфигурации, включая batch size,
   dtype, offload, scheduler/параметры engine и версии библиотек.

   | Генератор | Модель | Размер | Steps | CFG | Dtype |
   | --- | --- | --- | --- | --- | --- |
   | SD1.4 | CompVis/stable-diffusion-v1-4 | 512×512 | 50 | 7.5 | FP16 |
   | SD3.5 | stabilityai/stable-diffusion-3.5-medium | 512×512 | 40 | 4.5 | BF16 |
   | FLUX.2_klein_9B | black-forest-labs/FLUX.2-klein-9B | 512×512 | 4 | 1.0 | BF16 |

   Во всех трёх ветках batch size = 2 и `seed = base_prompt_id + 1000`.
   У FLUX включён model CPU offload. У существующего SD1.4 в каталоге `SD1.4`
   **фактически отключён safety checker**. Новому запуску SD1.4 следует передать
   `--disable-safety-checker`; при необходимости задать `--output-dir` явно,
   поскольку флаг меняет имя выходного каталога по умолчанию. Численно одинаковый
   seed в разных архитектурах не означает одинаковый latent noise.

2. **Проверить BLIP и подготовить отдельный captioning job.**

   Выбранный checkpoint — BLIP с ViT-base для image captioning на COCO.
   Он поддерживает генерацию по изображению как с текстовым префиксом, так и
   без него. Для основного эксперимента выбрать режим **без текстового ввода**:
   модель получает только исходное фото. Это соответствует задаче независимого
   переописания изображения. [Карточка модели](https://huggingface.co/Salesforce/blip-image-captioning-base).

   Использовать `BlipProcessor` и `BlipForConditionalGeneration` напрямую.
   Pipeline `image-to-text` удалён в Transformers v5, установленная версия
   проекта — 5.12.1. [Инструкции загрузки](https://huggingface.co/Salesforce/blip-image-captioning-base#usage).

   Есть предварительный вопрос совместимости: основная ветка checkpoint
   содержит `pytorch_model.bin` размером около 990 MB; `model.safetensors` в её
   списке файлов отсутствует. Установленный Transformers запрещает этот путь
   загрузки `.bin` с PyTorch ниже 2.6, а проект использует 2.5.1+cu124.
   Основное решение — отдельное окружение captioning с совместимыми,
   зафиксированными PyTorch >= 2.6 и Transformers, проверенное коротким запуском.
   Окружение генераторов сохраняется для сопоставимости эксперимента.
   Ограничение загрузчика не обходить. [Файлы checkpoint](https://huggingface.co/Salesforce/blip-image-captioning-base/tree/main).
   Локальная проверка ограничения:
   `.venv/lib/python3.12/site-packages/transformers/utils/import_utils.py`,
   функция `check_torch_load_is_safe()`.

   Зафиксировать полный resolved commit SHA модели и processor/tokenizer,
   hashes скачанных файлов, версии пакетов, device, dtype и параметры decoding.
   Одинаковый immutable revision использовать для всех `from_pretrained()`.
   Проверить доступ к весам и одну реальную генерацию до большого задания.

   Начальная конфигурация для пилота: `do_sample=False`, `num_beams=3`,
   `num_return_sequences=1`, `max_new_tokens=50`, `length_penalty=1.0`.
   После пилота сохранить окончательную конфигурацию перед полным captioning.
   Один caption на фото; выбор лучшего из нескольких описаний по будущим метрикам
   в основной протокол не входит. `eval()` и `torch.inference_mode()` обязательны.
   Воспроизводимость относится к зафиксированному окружению и настройкам;
   идентичность текста между разными устройствами/dtype не предполагается.

   Читать сохранённое полное RGB-фото без face crop и повторного изменения файла.
   Размер входа и нормализацию применять через штатный processor: его config
   задаёт размер 384. [Preprocessor config](https://huggingface.co/Salesforce/blip-image-captioning-base/blob/main/preprocessor_config.json).

3. **Добавить возобновляемое получение описаний.**

   Новый `caption_laion_face_blip.py` принимает `--reference-dir`, `--output-dir`,
   `--model`, `--revision`, `--device`, `--dtype`, `--batch-size`, параметры
   decoding, `--max-images`, `--offline`, `--dry-run`. Отдельный
   `caption_blip.sbatch` запускает его в captioning-окружении.

   `--dry-run` проверяет исходный snapshot, пути, ID и hashes без загрузки весов
   и записи результатов. `--max-images` ограничивает пилот, сохраняя возможность
   продолжить его с той же конфигурацией до всех 1 000 фотографий.

   Выход: `data/captions/laion_face_keep1k_blip_base_v1/` с файлами
   `run_config.json`, `captions.jsonl`, `status.json`, `caption_audit.csv`.
   В каждой записи хранить `sample_id`, `base_prompt_id`, путь и hash фото,
   `original_caption`, `blip_caption`, число выходных токенов, достижение лимита,
   статус/ошибку. Сохранять именно декодированный текст с
   `skip_special_tokens=True`; все дополнительные преобразования документировать.

   Записывать завершённые записи атомарно, использовать lock и возобновлять
   только отсутствующие ID при совпадающей конфигурации. Ошибки и дубли ID не
   должны превращаться в пропущенные фотографии или подмену исходным caption.
   Неудачный/пустой caption оставляет job незавершённым; retry фиксируется.

   Аудит: длины caption, пустые/повторяющиеся описания, выходы на лимит, примеры
   потери объектов/контекста. Повтор одного текста для разных фото допустим и
   учитывается в отчёте. Просмотреть заранее заданные 30–50 фото и их тексты;
   аудит описаний не меняет состав исходной выборки и не отбирает её по качеству.
   Измерить throughput и VRAM на пилоте; по ним назначить batch size и Slurm time.

4. **Подготовить производный frozen experiment.**

   Новый `prepare_laion_face_blip_experiment.py` получает `--source-experiment`,
   `--captions-dir`, `--output-dir` и `--dry-run`. Он собирает
   `data/laion_face_keep1k_blip_base_v1/` из исходного snapshot и полного
   captioning-результата. Каждому исходному ID должно соответствовать ровно
   одно успешное BLIP-описание и тот же hash фотографии.

   Сохранить привычные `selection.json`, `kept_pool.jsonl`, `metadata.csv` и
   `prompts/{base_prompts,prompts_v2,prompt_splits_v2,components}.json`.
   В производном `metadata.csv` поле `caption` содержит BLIP-текст, а
   `original_caption` — исходный LAION-текст; добавить `caption_source=blip`.
   Это позволяет существующему `build_prompt_files()` собрать 7 000 prompts.
   `kept_pool.jsonl` остаётся исходным snapshot всех keep-записей, не подменяется
   неполным captioning-набором. Фото читаются на месте через `source_dataset`.

   Копии финальных captions и captioning config сохранить внутри производного
   snapshot. В `selection.json` добавить optional-блок `caption_provenance`:
   источник, parent selection/hash, hash последовательности ID/фото,
   model/revision и hashes captioning-артефактов. Существующий `artifact_sha256`
   оставляет прежний набор обязательных файлов, поскольку loader проверяет его
   точное соответствие `ARTIFACTS`. Расширить `load_experiment()` проверкой
   optional-блока, сохранив чтение старого schema v1 без изменений.

   После записи всех файлов последним атомарно записать `selection.json`.
   Повторная подготовка проверяет и использует уже готовый snapshot. Неполный
   captioning не может сформировать завершённый experiment. Любая смена caption
   или decoding после заморозки требует нового каталога эксперимента.

5. **Повторно использовать существующие генераторы.**

   Передавать новый `--experiment-dir` в `generate_laion_face.py` и существующие
   `generate_{sd14,sd35,flux2}.sbatch`. Нужные resume, locks, проверка prompts,
   token audit и metadata уже реализованы; отдельный generation engine не нужен.

   Новые изображения хранить под
   `data/generated/laion_face_keep1k_blip_base_v1/512/<RUN>/`.
   Задать явные пути результатов для выбранных имён запусков. Сопоставлять ветки
   по `sample_id`, `base_prompt_id`, generator, modifier и seed, а не по имени PNG
   или имени каталога. Проверить соответствие parent snapshot перед сравнением.

   Сначала выполнить dry-run для трёх генераторов, затем пилот из 10 полных групп
   (70 изображений на генератор), после него продолжить до 7 000 на генератор.
   Token audit повторяется для новых prompts на всех tokenizer streams.
   В старом эксперименте 137 prompts обрезаются в CLIP SD1.4 и обоих CLIP-потоках
   SD3.5. Сравнить количество `full`/`partial`/`missing` модификаторов: изменения
   эффекта могут объясняться тем, что короткий BLIP-caption освобождает контекст.

6. **Посчитать FID/KID и k-NN precision/recall тем же протоколом.**

   Запускать существующие evaluators с явными `--reference-dir`, входными
   generated-каталогами и отдельными `--output-dir`. Обновить документацию и
   wrappers, чтобы примеры для BLIP не записывали результаты в старые default paths.

   FID/KID: оставить clean-fid/Inception-v3, mode clean, полный RGB-кадр и прежний
   preprocessing. На каждый generator/modifier — отдельное сравнение с теми же
   реальными фото. Для KID сохранить seed 42, 100 subsets и размер
   `min(1000, n_images)`. На 1 000 фото сохранять KID рядом с FID при интерпретации.

   Precision/recall: существующий k-NN по ненормализованным VGG16 FC2-ReLU
   признакам, основной `k=3`, тот же preprocessing и фиксированная реальная
   выборка. Дополнительные k, если используются, должны совпадать в обеих ветках.
   Это метрики распределений изображений; они не вычисляются по парным caption
   и не являются precision/recall классификатора.

   Проверять полное покрытие до фильтрации. Основное сравнение использует все
   1 000 ID при полном новом запуске без блокировок, как в сохранённой старой
   ветке. Отсутствующие изображения останавливают основной расчёт.

   Если новые блокировки всё же возникнут, построить явный общий manifest
   допустимых ID для сравниваемых веток/категорий, исключая целиком caption-группы,
   и пересчитать обе ветки на этом же наборе. Отдельно сохранить причины и counts.
   Это дополнительный условный протокол; старые full-set scores с ним не смешивать.
   Текущий `--safety-peer-dir` нельзя напрямую направить на другую caption-ветку:
   `validate_groups()` требует одинаковый selection/prompts hash. Расширение
   должно валидировать каждую ветку по её собственному snapshot и затем проверять
   общую идентичность ID/фото, сохраняя строгую проверку prompts внутри ветки.

   Для precision/recall сохранить существующие 100 stability repeats с долей
   0.8. Для сравнения LAION ↔ BLIP генерировать одни и те же подвыборки ID в обеих
   ветках; reference остаётся фиксированным. Процентили этого subsampling
   описывают устойчивость и не называются bootstrap confidence intervals.

   Кэши признаков real переиспользовать только при совпадении hashes и полного
   feature protocol. Указывать общий `--cache-dir` явно; Inception, VGG и CLIP
   используют разные кэши. Изменившийся состав/настройки создают отдельный ключ.

7. **Посчитать два расстояния для новой генерации.**

   Использовать прежний OpenAI CLIP ViT-B/32 и cosine distance нормализованных
   embeddings. Пусть `R_i` — исходное фото, `B_i` — BLIP-caption этого фото,
   `G(m,c,i)` — новое generated при генераторе `m` и модификаторе `c`.

   Для **каждого нового generated** сохранить:

   - `d(G, R_i)` — generated ↔ собственное реальное фото;
   - `d(G, B_i)` — generated ↔ BLIP-caption.

   Здесь `d(a,b) = 1 - dot(normalize(a), normalize(b))`. BLIP-caption берётся
   без модификатора. Одна строка соответствует одной matched-тройке G/R/B:
   `distance_generated_real_image`, `distance_generated_caption`,
   `caption_source=blip`. При полном покрытии это 21 000 строк.

   Plotter подписывает Y как BLIP-caption реального фото. Старые CSV с полем
   `distance_generated_original_caption` поддерживаются как LAION-результаты.
   Real и text embeddings общие для генераторов, с проверкой hashes и протокола;
   token audit сохраняется с учётом лимита CLIP в 77 токенов.

8. **Собрать сравнение и графики из сохранённых результатов.**

   Новый `compare_laion_face_caption_experiments.py` принимает явное соответствие
   старых и новых runs, проверяет parent/ID/фото, настройки генерации, evaluation
   protocol и состав выборок; затем сохраняет таблицы и данные графиков.
   В этой стадии модели не загружаются.

   Сравнивать три эффекта отдельно:

   - `caption_delta = metric(BLIP, c) - metric(LAION, c)` для каждой категории;
   - `modifier_delta(s,c) = metric(s,c) - metric(s,none)` внутри источника;
   - `interaction_delta = modifier_delta(BLIP,c) - modifier_delta(LAION,c)`.

   Для FID/KID уменьшение означает меньшую дистанцию; для precision/recall
   увеличение означает большую precision/recall. Прямую разность старых и новых
   image/text distances не считать: они относятся к разным текстовым целям.

   Подготовить PNG и PDF:

   - Scatter: X = `d(G,R)`, Y = `d(G,B)`; 21 generator/category график
     новой генерации с одинаковыми пределами осей.
   - FID/KID и precision/recall по generator/modifier, с baseline и caption delta.
   - Графики modifier/interaction delta для FID/KID и precision/recall.
   - Аудит truncation для новых captions и generation prompts.

   Сохранить прежние Pearson r, Spearman rho, OLS и R² для scatter, фиксируя n
   и flagged/truncated counts. Регрессия описывает связь расстояний; диагональ
   не означает равную шкалу image/image и image/text или идеальную реконструкцию.
   FID/PR нельзя усреднять как per-image метрики: при subsampling их необходимо
   пересчитывать. Сравнение отклоняет разные составы выборок вместо молчаливого
   сопоставления отфильтрованного и полного набора.

9. **Проверить реализацию до полного эксперимента.**

   Добавить содержательные CPU-тесты с mock captioner: частичный captioning и
   resume, изменённое фото/revision/config, отсутствующий/повторный ID, пустой
   caption, сохранение parent ID и исходного текста, совместимость старого
   snapshot, запрет финализации неполных captions. Не скачивать веса в unit tests.

   Проверить на синтетических embeddings, что join не перепутал тексты/фото,
   подписи соответствуют BLIP, modifier не входит в оценочный caption,
   неправильный parent и разные составы выборок отклоняются.

   Запустить затронутые существующие тесты LAION experiment, CLIP distances,
   precision/recall и safety; затем отдельный небольшой GPU integration pilot.
   Сам пилот из 10 фото проверяет работоспособность, а не качество FID/PR.
   Основные evaluators запускать после полного покрытия, сохраняя порядок
   captioning → frozen prompts → generation → evaluation → plots/comparison.

   Эксперимент готов к анализу, когда есть 1 000 captions, 7 000 новых prompts,
   21 000 новых изображений, валидные метрики на явно указанном общем reference,
   сравнение с прежней веткой, две CLIP-дистанции новой генерации и графики с
   корректными подписями. По одному caption и одному seed на фото этот протокол
   оценивает конкретную настройку BLIP и генераторов; он не измеряет вариативность
   результатов по независимым generation seeds.

**Изменения по файлам**

| Файл | Планируемая работа |
| --- | --- |
| `caption_laion_face_blip.py` — новый | BLIP inference, provenance, resume, audit |
| `caption_blip.sbatch`, `requirements-blip.txt` — новые | Отдельное окружение и job captioning |
| `prepare_laion_face_blip_experiment.py` — новый | Производный snapshot без повторного отбора фото |
| `laion_face_experiment.py` | Проверка optional caption provenance с поддержкой старого snapshot |
| `generate_laion_face.py`, существующие engines | Переиспользовать через аргументы; сверить конфигурации |
| `evaluate_laion_face_fid.py`, `precision_recall_data.py`, PR evaluator | Переиспользовать протоколы; при необходимости добавить явный общий ID manifest |
| `evaluate_laion_face_clip_distances.py`, `clip_distance_utils.py` | Две дистанции G/R и G/BLIP-caption; общий embedding cache |
| `plot_laion_face_clip_distances.py` | Группировка по источникам, корректные оси, старый CSV через адаптер |
| `compare_laion_face_caption_experiments.py` — новый | Проверка сопоставимости, сводные delta и графики сравнения |
| Затронутые `*.sbatch`, `README.md`, `tests/` | Явные пути, команды запуска и проверки новых контрактов |

Порядок разработки: captioner и проверка окружения → производный snapshot →
generation pilot → расширение CLIP/comparison и тесты → полный запуск → метрики
и отчёт. Полный запуск проводится после реализации и проверки этих стадий.
