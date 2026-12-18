#!/bin/bash
# Вторая модель: обучение и измерения на видеокарте NVIDIA с 8 ГБ памяти, вместе около 8 часов.
# В Windows запускается из Git Bash. Описания везде читаются целиком, как и при обучении.
#   ./run_big.sh train      обучить (около 70 минут)
#   ./run_big.sh epochs     сравнить эпохи на настроечной выборке
#   ./run_big.sh            все остальные измерения
# Другой путь к Python и к весам: PYTHON=/путь/к/python OUT=/папка/для/весов ./run_big.sh
set -e
export PYTHONUTF8=1
P=${PYTHON:-.venv/Scripts/python.exe}
BIG=RefalMachine/RuadaptQwen3-4B-Instruct
OUT=${OUT:-big}                 # сюда пишутся добавки LoRA, по 130 МБ на эпоху
EPOCH=${EPOCH:-3}               # эпоха, выбранная на настроечной выборке
M=$OUT/epoch$EPOCH
R=results/big
mkdir -p $R
if [ "$1" = train ]; then
    $P -u train.py --model $BIG --out $OUT --lora 16 --full-text --batch 8 --tokens 1600 --lr 2e-4 --epochs 3
    exit
fi
if [ "$1" = epochs ]; then
    for e in 1 2 3; do
        $P evaluate.py --model $OUT/epoch$e --data data/dev.jsonl --full-text --methods free,greedy,best --out $R/crop_dev$e.jsonl
    done
    exit
fi
cp $R/crop_dev$EPOCH.jsonl $R/crop_dev.jsonl
$P evaluate.py --model $M --data data/test.jsonl --full-text --out $R/crop_test.jsonl                       # семь способов
$P improve.py --model $M --results $R                                                                       # вторая проверочная выборка
$P eval_card.py --model $M --data data/test.jsonl --full-text --out $R/card_test.jsonl                      # карточка целиком
$P eval_card.py --model $M --data data/second.jsonl --full-text --out $R/card_second.jsonl
$P check_model.py --model $M --full-text --batch 8 --out $R/check.jsonl                                     # сверка с полным перебором
$P evaluate.py --model $M --data data/new_crops.jsonl --full-text --out $R/crop_new.jsonl
$P evaluate.py --model $BIG --full-text --limit 200 --methods free,greedy,best --out $R/crop_base.jsonl     # до обучения
$P report.py --results $R                                                                                   # сводка results/big/summary.json
