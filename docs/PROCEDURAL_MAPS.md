# 程序地圖（Procedural Maps）

需要先安裝地圖編輯器（`docs/MAP_EDITOR.md`）。沒有使用以下功能時，原本的地圖、指令與行為完全不變。

## 產生器：`flymaze.procedural_maps`

同一個 seed 一定產生同一張地圖。每張地圖都通過地圖編輯器的檢查（一格寬走廊、無 2×2 空地、起點東側可通行、全部連通）。

```bash
# 預覽 seed 0～4 的地圖
uv run python -m flymaze.procedural_maps --seed 0 --count 5 --preview

# 存成 JSON（可用地圖編輯器打開，或用 FLYMAZE_MAP_FILE 訓練、評估）
uv run python -m flymaze.procedural_maps --seed 0 --count 5 --output maps/preview

# 永遠不產生與某資料夾內地圖同形狀的地圖（含旋轉、鏡射）
uv run python -m flymaze.procedural_maps --seed 0 --count 5 --exclude-dir maps/validation
```

示意圖：`S` 起點、`F` 食物、`*` 最短路線、`o` 其他走廊（死路或環）、`.` 牆。

### 難度參數（`GeneratorConfig`）

| 參數 | 預設 | 指令選項 |
|---|---|---|
| 最短路線長度 | 60–140 mm | `--min-route-mm`、`--max-route-mm` |
| 最少轉彎數 | 2 | `--min-turns` |
| 死路條數上限 | 3 | `--max-dead-ends` |
| 每條死路長度上限 | 40 mm | `--max-dead-end-mm` |
| 產生環狀路線的機率 | 0.3 | `--loop-probability` |
| 地圖大小上限 | 12 × 12 格 | （地圖編輯器限制） |
| 時限 | ceil(路線 mm ÷ 7 + 2) 秒 | `mm_per_second`、`extra_seconds` |

## 環境：`flymaze.procedural_env.ProceduralMazeEnv`

與 `FlyMazeEnv` 相同的 7 維感官、2 維動作；差別是 `reset()` 時可以換地圖。

```python
from flymaze.procedural_env import ProceduralMazeEnv

env = ProceduralMazeEnv()                     # 每回合全新地圖
env = ProceduralMazeEnv(map_seeds=[42])       # 永遠是地圖 42（針對單張優化）
env = ProceduralMazeEnv(map_seeds=[3, 17, 42])  # 每回合從這幾張抽一張
env = ProceduralMazeEnv(exclude_dirs=["maps/validation"], log_path="artifacts/maps.jsonl")

observation, info = env.reset(seed=0)         # 同 seed 可重現同一張地圖與起始條件
print(info["map_seed"], info["map_id"])
env.reset(options={"map_seed": 99})           # 指定這一回合用地圖 99
env.set_config(GeneratorConfig(min_route_cells=10))  # 之後的新地圖改用新難度
```

- 換新地圖約需 0.4 秒（重算氣味場、重建模擬）；同一張地圖再 reset 約 0.03 秒
- `log_path` 會逐回合記錄用過的地圖 seed，方便事後重現
- 想看某回合的地圖：`uv run python -m flymaze.procedural_maps --seed <map_seed> --preview`

## 注意

- 驗證或比較用的地圖請放在固定資料夾，並以 `exclude_dirs` / `--exclude-dir` 排除，避免訓練時看到相同形狀
- 產生器只會產生一格寬的走廊（樹狀加上平行繞道的環），不會產生更寬的空間
