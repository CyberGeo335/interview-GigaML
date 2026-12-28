# Изучение LLM на PyTorch

Путь от посимвольной биграммной модели до Transformer и архитектуры LLaMA. В [self_learn](self_learn/) собраны реализации моделей и эксперименты с обучением на одном текстовом корпусе.

## Чеклист изученных тем

**Изучено 14 из 28 тем** в частях I–III. ✅ означает, что тема изучена, ❌ — что её ещё предстоит разобрать. Статус отражает прогресс в изучении темы, даже если соответствующий код уже есть в модели.

### Часть I. От Bigram до Transformer

| № | Тема | Статус |
|---:|---|:---:|
| 1 | Bigram Language Model | ✅ |
| 2 | Token Embeddings | ✅ |
| 3 | Weight Tying | ❌ |
| 4 | Positional Embeddings | ✅ |
| 5 | Single-Head Causal Self-Attention | ✅ |
| 6 | Causal Mask | ✅ |
| 7 | Scaled Dot-Product Attention | ✅ |
| 8 | Multi-Head Attention | ✅ |
| 9 | Vectorized Multi-Head Attention | ✅ |
| 10 | Feed Forward Network | ✅ |
| 11 | Residual Connections | ✅ |
| 12 | LayerNorm | ✅ |
| 13 | Post-Norm Transformer | ❌ |
| 14 | Pre-Norm Transformer | ✅ |
| 15 | Transformer Block | ✅ |

### Часть II. От GPT к архитектуре LLaMA

| № | Тема | Статус |
|---:|---|:---:|
| 16 | GELU вместо ReLU | ✅ |
| 17 | GLU | ❌ |
| 18 | SwiGLU | ❌ |
| 19 | RMSNorm | ❌ |
| 20 | RoPE — Rotary Positional Embeddings | ❌ |
| 21 | Линейные слои без bias | ❌ |
| 22 | Сборка блока в стиле LLaMA | ❌ |

### Часть III. Generation

| № | Тема | Статус |
|---:|---|:---:|
| 23 | Greedy Decoding | ❌ |
| 24 | Temperature | ❌ |
| 25 | Top-k Sampling | ❌ |
| 26 | Top-p / Nucleus Sampling | ❌ |
| 27 | Repetition Penalties | ❌ |
| 28 | Beam Search | ❌ |

## Дальнейший план

| Часть | Направление |
|:---:|---|
| IV | KV-cache |
| V | MQA → GQA → MLA |
| VI | Attention Efficiency |
| VII | Long Context |
| VIII | Mixture of Experts |
| IX | Проверка GPT и отладка PyTorch |
| X | Токенизация и подготовка корпуса |
| XI | Другие архитектуры и механизмы внимания |
| XII | Предобучение и специализация |
| XIII | Мониторинг обучения |
| XIV | Память и скорость обучения |
| XV | Распределённое обучение |
| XVI | SFT и адаптеры |
| XVII | Предпочтения и рассуждение |
| XVIII | Applied ML и оценка LLM |
| XIX | Оптимизация инференса и сервис |
| XX | RAG, агенты и расширения |
| XXI | Итоговые проекты и собеседования |

## Реализации и запуск

| Модель | Как устроен Multi-Head Attention |
|---|---|
| [BigramModelV8](self_learn/v0_karpathy/build_gpt/realization/model/bigram_model_v8.py) | Каждая голова вычисляет свои Q, K и V. Результаты объединяются через `torch.cat`. |
| [BigramModelV9](self_learn/v1_vec_mhsa/bigram_model_v9.py) | Одна линейная проекция формирует Q, K и V для всех голов. Attention вычисляется сразу по всем головам. |

**Для сравнения скорости V8 и V9** проверь метод `Block.forward`. В текущем эксперименте V9 остаточные связи отключены. Для сравнения только реализаций attention включи обе остаточные связи, как в V8.

Команды ниже выполняются из корня репозитория в активированном окружении Python. Для обучения нужны `torch` и `loguru`, для V9 также нужен `tensorboard`.

**Обучение V9** с параметрами из [config.py](self_learn/config.py)

```bash
cd self_learn
python3 run.py
```

**Просмотр метрик V9** в отдельном терминале

```bash
tensorboard --logdir self_learn/runs
```

**Обучение V8** с параметрами из [model/config.py](self_learn/v0_karpathy/build_gpt/realization/model/config.py)

```bash
cd self_learn/v0_karpathy/build_gpt/realization
python3 run.py
```
