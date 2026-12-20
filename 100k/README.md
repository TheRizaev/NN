# 100K — SepNet 37-74-148, 97 410 параметров

Тест: **72,56 %** top-1, 92,96 % top-5 (сид 42).

Сеть на разделимых свёртках, 3 блока на стадию. Дистилляция от SepNet 500K (`500k/results/final/best.pt`),
доля учителя 0,9, температура 2, mixup, сильная аугментация, SGD Nesterov, lr 0,05, 400 эпох.

```bash
python core/train_large.py --name p100k_sep_e400_s42_mix_kd500k_a90_t2 --budget 100000 --arch sep --epochs 400 --local --mixup --alpha 0.9 --temperature 2
```

`results/final` — лог, история и результаты итоговой модели.
