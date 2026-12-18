#!/bin/zsh
# Все измерения по порядку. Результаты пишутся в results/.
export HF_HUB_OFFLINE=1
P=.venv/bin/python
$P baseline.py                                                                  # без языковой модели
$P evaluate.py --data data/dev.jsonl --methods free,greedy,best --out results/crop_dev.jsonl
$P evaluate.py --data data/test.jsonl --out results/crop_test.jsonl             # семь способов
$P evaluate.py --data data/new_crops.jsonl --out results/crop_new.jsonl
$P evaluate.py --model ai-forever/rugpt3small_based_on_gpt2 --limit 200 --methods free,greedy,best --out results/crop_base.jsonl
$P eval_card.py --data data/test.jsonl --out results/card_test.jsonl            # карточка целиком
$P eval_card.py --data data/new_crops.jsonl --out results/card_new.jsonl
$P check_model.py                                                               # сверка с полным перебором
$P eval_scale.py                                                                # большой справочник
$P bench_trie.py                                                                # дерево без модели
$P improve.py                                                                   # улучшения, вторая проверочная выборка
$P evaluate.py --data data/test.jsonl --full-text --methods greedy,best --out results/crop_test_full.jsonl  # причина ошибок с пшеницей
$P evaluate.py --longer-than 1500 --methods greedy --out results/long_cut.jsonl                # время чтения длинных описаний
$P evaluate.py --longer-than 1500 --full-text --methods greedy --out results/long_full.jsonl
$P eval_card.py --data data/second.jsonl --out results/card_second.jsonl
$P eval_card.py --data data/second.jsonl --full-text --out results/card_second_full.jsonl
$P demo.py --code 8057534 --steps 2>/dev/null | sed -n '/^КАРТОЧКА/,$p' > results/demo.txt          # пример для приложения
$P report.py                                                                    # сводка results/summary.json
$P plots.py                                                                     # графики в figures/
