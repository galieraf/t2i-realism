# Base scene descriptions, version 2

`base_promptsv2.json` contains 1,000 unique English scene descriptions with
`prompt_id` values from 0 to 999. Its schema matches `base_prompts.json`:

```json
{
  "prompt_id": 200,
  "base_prompt": "A woman spreading a clean sheet over a mattress in a bedroom"
}
```

## Preparation and provenance

Prepared on 2026-11-10 with language-model assistance in Codex.

- IDs 0–199 preserve the first 200 records of `base_prompts.json` exactly.
  This preparation does not establish how those original descriptions were
  first authored.
- IDs 200–999 are 800 newly written descriptions, organized into 20 themes
  with 40 descriptions per theme. They replace the previous expansion only
  in this new file.
- Each new description was written as a complete scene. A serialization
  script assembled the explicitly written descriptions into JSON; it did not
  combine independent lists of people, actions, locations, or background details.
- The original file, generation inputs, images, metric outputs, and questionnaire
  materials were not changed by this preparation.

The preparation brief was to describe short, plausible everyday situations
involving people, with compatible actions, settings, and relevant objects.
Descriptions include individuals and groups, domestic and public settings,
indoor and outdoor activities, and different everyday roles. They do not add
quality boosters, camera filenames, or instructions to render a photographic style.
Weather and ordinary scene details may be included when they belong to the scene.

These are invented scene descriptions, not captions extracted from real photos.
The themes organize content; they do not establish a representative sample of
user requests or demographic balance. The 40-per-theme structure applies to
the new 800 descriptions, not to the full set of 1,000. Some everyday activities
recur in different contexts. Uniqueness of wording does not imply that every
scene describes a completely different activity.

## Structure of the new 800 descriptions

| Prompt IDs, inclusive | Theme | Count |
| --- | --- | ---: |
| 200–239 | Home and household tasks | 40 |
| 240–279 | Cooking and food preparation | 40 |
| 280–319 | Shops and everyday purchases | 40 |
| 320–359 | Cafes, restaurants, and food service | 40 |
| 360–399 | Local transport and commuting | 40 |
| 400–439 | Travel and temporary accommodation | 40 |
| 440–479 | Office work and meetings | 40 |
| 480–519 | School, university, and learning | 40 |
| 520–559 | Healthcare and personal care | 40 |
| 560–599 | Workshops, repairs, and practical work | 40 |
| 600–639 | Gardening and outdoor maintenance | 40 |
| 640–679 | Crafts, hobbies, and quiet recreation | 40 |
| 680–719 | Sport, exercise, and active recreation | 40 |
| 720–759 | Culture, libraries, and local outings | 40 |
| 760–799 | Community, volunteering, and shared spaces | 40 |
| 800–839 | Family routines and caregiving | 40 |
| 840–879 | Pets and animal care | 40 |
| 880–919 | Errands, services, and personal administration | 40 |
| 920–959 | Weather, seasons, and outdoor routines | 40 |
| 960–999 | Social visits, gatherings, and celebrations | 40 |

Descriptions remain in category order, without shuffling. Categories are
documented here rather than added to the JSON schema. They describe the
preparation structure, not mutually exclusive semantic labels.

## Validation at preparation

- JSON round-trip parsing succeeded.
- Exactly 1,000 records, with unique sequential IDs and the expected two fields.
- Exactly 1,000 unique descriptions, including a case-insensitive comparison.
- The first 200 records match the source file.
- All descriptions contain nonempty English text using ASCII characters.
- Length is 5–14 whitespace-separated words, with a mean of 9.93 words.
- A string-similarity screen found no pairs with a `difflib.SequenceMatcher`
  ratio of at least 0.87 among descriptions whose character lengths differ
  by at most 15. This is a wording check, not a semantic uniqueness measure.
- New descriptions were reviewed by the authoring assistant for action/location
  consistency and relevant background objects. No independent human review is
  recorded by this preparation.

SHA-256 of the unchanged source `base_prompts.json` at preparation:
`15242e09f3159a9e223d0cb4ebaa4f703435c89b908192630bd5b275e0a88e5b`.

## Suggested description for the thesis

> Для эксперимента подготовлен набор из 1000 коротких англоязычных описаний
> правдоподобных повседневных сцен с участием людей. При подготовке использовалась
> языковая модель. Первые 200 описаний сохранены из исходного набора; дополнительно
> составлены 800 описаний, распределённых по 20 тематическим группам по 40 сцен.
> Темы охватывают домашние дела, работу, учёбу, покупки, транспорт, отдых,
> взаимодействие людей и другие повседневные занятия. Дополнительные описания
> составлялись как целостные ситуации с согласованными действиями, местами и
> деталями окружения. Итоговый список сохранён в репозитории. Он предназначен
> для сравнения влияния модификаторов на генерацию изображений и не заявляется
> как репрезентативная выборка всех пользовательских запросов.
