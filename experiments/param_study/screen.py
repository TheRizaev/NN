import argparse

import torch

import common
import models


SMALL = dict(opt="adamw", lr=0.005, wd=0.001, batch=256, aug="weak")
MEDIUM = dict(opt="sgd", lr=0.05, wd=5e-4, batch=128, aug="strong", amp=True, warmup=1)
BIG = dict(opt="sgd", lr=0.1, wd=5e-4, batch=128, aug="strong", amp=True, warmup=2)

CANDIDATES = {
    "p5k": [("sep_b1_w8", lambda: models.SepNet(8, 1), SMALL),
            ("sep_b2_w6", lambda: models.SepNet(6, 2), SMALL)],
    "p5k_deep": [("sep_b3_w5", lambda: models.SepNet(5, 3), SMALL),
                 ("sep_b4_w4", lambda: models.SepNet(4, 4), SMALL)],
    "p10k": [("sep_b1_w15", lambda: models.SepNet(15, 1), SMALL),
             ("sep_b2_w10", lambda: models.SepNet(10, 2), SMALL),
             ("sep_b3_w8", lambda: models.SepNet(8, 3), SMALL),
             ("sep_b2_w10_strong", lambda: models.SepNet(10, 2), dict(SMALL, aug="strong"))],
    "p50k": [("sep_b2_w31", lambda: models.SepNet(31, 2), MEDIUM),
             ("sep_b3_w25", lambda: models.SepNet(25, 3), MEDIUM)],
    "p100k": [("sep_b3_w37", lambda: models.SepNet(37, 3), MEDIUM),
              ("wrn_b2_w11", lambda: models.WRN(11, 2), MEDIUM)],
    "p500k": [("wrn_b2_w26", lambda: models.WRN(26, 2), BIG),
              ("sep_b3_w91", lambda: models.SepNet(91, 3), MEDIUM),
              ("sep_b5_w68", lambda: models.SepNet(68, 5), MEDIUM)],
    "p1m": [("wrn_b2_w38", lambda: models.WRN(38, 2), BIG),
            ("sep_b3_w131", lambda: models.SepNet(131, 3), MEDIUM)],
}
BUDGETS = dict(p5k=5000, p5k_deep=5000, p10k=10000, p50k=50000, p100k=100000, p500k=500000,
               p1m=1000000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("budgets", nargs="+", choices=list(CANDIDATES))
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    data = common.load_data(device)
    for budget in args.budgets:
        for name, build, recipe in CANDIDATES[budget]:
            torch.manual_seed(42)
            model = build().to(device, memory_format=torch.channels_last)
            cfg = dict(recipe, budget=BUDGETS[budget], epochs=args.epochs, final=False)
            common.run(f"screening/{budget}_{name}", model, cfg, 42, data)


if __name__ == "__main__":
    main()
