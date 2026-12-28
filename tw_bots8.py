name: Backtest8

on:
  workflow_dispatch:   # 手動按按鈕執行

permissions:
  contents: write

jobs:
  run:
    runs-on: ubuntu-latest
    timeout-minutes: 120
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:

          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: python tw_bots8.py
      - name: Commit result
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          F=results8.html
          [ -f "$F" ] || { echo "$F 沒有產生"; exit 1; }
          mkdir -p /tmp/keep && cp "$F" /tmp/keep/
          for i in 1 2 3; do
            git fetch origin main
            git checkout -f -B main origin/main
            cp "/tmp/keep/$F" .
            git add "$F"
            git diff --cached --quiet && exit 0

            git commit -m "5日均量>1000張 回測結果"
            git push origin main && exit 0
            sleep 5
          done
          exit 1
