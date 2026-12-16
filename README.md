# Bilge-CoT

**Bilge-9B-base** (TÜBİTAK BİLGEM) için Türkçe, doğrulanmış **long-CoT cold start** veri seti, değerlendirme düzeneği ve SFT/ablation hattı.

> Built with Bilge — https://bilge.gov.tr/license  
> Bu proje bağımsız bir topluluk çalışmasıdır; TÜBİTAK BİLGEM tarafından onaylanmamış veya doğrulanmamıştır.

## Özellikler
- Türkçe sayı, kesir, yazıyla sayı, birim, saat ve cebirsel ifade ayrıştırma ([src/bilgecot/answers.py](src/bilgecot/answers.py))
- LaTeX/kod maskelemeli cümle bazlı Türkçe düşünme oranı metriği ([src/bilgecot/lang.py](src/bilgecot/lang.py))
- Tekrarlanabilir değerlendirme harness'i (`mlx` yerel duman testi + `vllm` toplu/parçalı bulut üretimi, `repetition_penalty=1.0`, `transformers>=5`)
- 50 soruluk özgün, Python ile doğrulanmış yerli Türkçe çok adımlı akıl yürütme seti (`yerli_tr_mini`)
- Kaggle 2×T4 vLLM değerlendirme defteri ([notebooks/kaggle_eval.ipynb](notebooks/kaggle_eval.ipynb))

## Kurulum
```bash
uv sync --python 3.12
uv run hf auth login
uv run pytest
```

## Değerlendirme Setleri ve Koşular
```bash
# Değerlendirme setlerini hazırla (data/eval/, git dışı)
uv run python scripts/prepare_eval_sets.py

# Model meta veri ön kontrolü
uv run python scripts/inspect_model.py

# Baseline raporu oluştur
uv run python scripts/build_baseline_report.py
```

## Raporlar
- Model ön kontrol raporu: [reports/model_facts.md](reports/model_facts.md)
- Faz 1 baseline ve `repetition_penalty` regresyon raporu: [reports/baseline.md](reports/baseline.md)
