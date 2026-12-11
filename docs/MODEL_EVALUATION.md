# 模型評估系統（Model Evaluation）

本文件說明如何使用已訓練的 PPO 模型進行單場或多場評估。評估結束後，終端機顯示中文成績摘要，完整資料則另外儲存為 JSON。評估分數不等同於訓練的 reward，不影響模型訓練。

## 1. 使用方式

請在專案根目錄執行下列指令，以下以地圖 B 為例。

### 視覺化評估

macOS：

```bash
FLYMAZE_MAP_FILE=maps/custom_raceb.json \
uv run mjpython .venv/bin/flymaze visualize-ppo \
  --model-path models/ppo_flymaze_mvp.zip \
  --map-id custom_raceb \
  --seed 0
```

Linux / WSLg（在 Ubuntu shell 中執行）：

```bash
FLYMAZE_MAP_FILE=maps/custom_raceb.json \
uv run flymaze visualize-ppo \
  --model-path models/ppo_flymaze_mvp.zip \
  --map-id custom_raceb \
  --seed 0
```

### 無視窗評估

```bash
FLYMAZE_MAP_FILE=maps/custom_raceb.json \
uv run flymaze evaluate-ppo \
  --model-path models/ppo_flymaze_mvp.zip \
  --map-id custom_raceb \
  --seeds 0
```

### 如何修改指令

| 參數 | 說明 |
| --- | --- |
| `FLYMAZE_MAP_FILE` | 自訂地圖 JSON 路徑，例如 `maps/custom_racec.json`。使用內建地圖時可省略。 |
| `--map-id` | 對應地圖 ID，必須與 JSON 內的 `map_id` 一致，例如 `custom_racec`。 |
| `--model-path` | 欲評估的 PPO 模型 ZIP 路徑。 |
| `--seed` | 視覺化評估使用的單一隨機種子。 |
| `--seeds` | 無視窗評估使用的種子，可填多個，例如 `--seeds 0 1 2`。 |
| `--progress-every 50` | 無視窗評估每 50 個決策步顯示即時進度（選填）。 |
| `--use-map-timeout` | 無視窗評估採用地圖原有的時間上限（選填）。 |
| `--output` | 自訂 JSON 報告儲存路徑（選填）。 |

評估預設不限時，成功尋食或翻覆會結束當場。視覺化評估可關閉視窗；無視窗評估可按 Ctrl+C 人工中止，已完成的決策仍會記錄。訓練沿用地圖原有的時間限制。

## 2. 評估結果

終端機中文摘要範例（地圖 B 人工中止）：

```text
地圖 B｜人工中止｜不計分｜模擬 1.1 秒
是否翻覆：否
路程：走了 11.6 mm，位置進度 5.8%，路程效率 100.0%
重走：可避免 0 次，必要折返 0 次
碰牆：0 次，共 0 個決策步碰到牆
自轉：0 次
停滯：0 次
完整 JSON：.../artifacts/reports/custom_raceb-時間戳記-識別碼.json
```

| 欄位 | 說明 |
| --- | --- |
| 評估結果 | 成功、翻覆、人工中止或逾時。 |
| 是否翻覆 | 依當場翻覆旗標顯示是／否，即使成功尋食時同時判定翻覆也會顯示是。 |
| 總分／等級 | 成功為 60–100 分（A、B、C、D）；翻覆為 0–40 分（F）；人工中止及逾時不計分。 |
| 模擬時間 | 當場模擬經過的時間（秒），非實際電腦執行時間。 |
| 實際路程 | 果蠅胸部在水平面經過的總距離（mm）。 |
| 位置進度 | 相對於起點與食物之間可通行路徑的尋食進度（%）；不等同於成功接觸食物。 |
| 路程效率 | 成功時以參考路長相對於實際路長衡量；未成功則以已達淨進度相對於實際路長衡量（%）。 |
| 必要折返 | 首次抵達死路末端後，沿原支路退回岔口的次數。 |
| 可避免重走 | 不屬於必要折返的重複路段事件次數。 |
| 碰牆 | 連續碰牆的事件次數，以及發生接觸的決策步數。 |
| 自轉 | 原地旋轉的次數、總時長及最長單次時長（秒）。 |
| 停滯 | 小範圍內停滯的次數、總時長及最長單次時長（秒）。 |

成功場次滿分為 100 分：食物 60、路程效率 17.5、避免重走 17.5、碰牆 2.5、動作穩定度（自轉與停滯）2.5。詳細公式及待校準門檻見 [評分規格](SPEC.md#單場評分-v1)。

## 3. 完整 JSON 報告

評估結果預設儲存在專案根目錄的：

```text
artifacts/reports/
└── custom_raceb-YYYYMMDD-HHMMSS-識別碼.json
```

每次評估會建立獨立檔案，終端機最後一行會顯示完整檔案路徑。若要自訂檔案名稱，可在評估指令最後加入：

```bash
--output artifacts/reports/my_evaluation.json
```

JSON 中保留終端機未完整顯示的資料：

| JSON 欄位 | 內容 |
| --- | --- |
| `map_id`、`map_source` | 地圖 ID；載入自訂 JSON 地圖時另有原始路徑與 SHA256。 |
| `model_path`、`seed` | 使用的 PPO 模型路徑與單場隨機種子。 |
| `success`、`success_role`、`fallen`、`truncated` | 成功、接觸食物部位、翻覆及逾時狀態。 |
| `steps`、`total_reward` | 決策步數與原本的累積訓練 reward。 |
| `scorecard.outcome`、`scorecard.total`、`scorecard.grade` | 評估結果、總分與等級。 |
| `scorecard.points` | 各評分項目的分數。 |
| `scorecard.metrics` | 原始路程、進度、重走、碰牆、自轉、停滯等指標。 |
| `scorecard.rules` | 本次評估所採用的門檻與參數。 |

視覺化評估的 `scorecard` 位於 JSON 最外層；無視窗評估的單場結果位於 `results[].scorecard`，最外層另有 `episode_count`、`success_count`、`fallen_count`、`manual_stop_count`、`scored_episode_count`、`mean_score` 等彙整欄位，以及模型 SHA256。平均分只包含有分數的場次。

`artifacts/` 是本機實驗輸出資料夾，預設不提交至 Git。
