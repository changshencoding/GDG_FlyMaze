# FlyMaze 地圖分享包

適用對象：已安裝原版 GDG_FlyMaze、可使用 uv 執行專案的人。
以下假設專案在 `~/GDG_FlyMaze`，分享包下載到 Ubuntu 的 `~/Downloads`。
若使用 Windows 瀏覽器下載，請先把 ZIP 複製進 Ubuntu 的下載資料夾，或自行替換指令中的檔案路徑。

## 包含檔案

| 檔案 | 用途 |
| --- | --- |
| FlyMaze_Map_Editor.zip | 首次安裝自訂 JSON 地圖載入功能與編輯器 |
| maps/custom_race_a.json | 地圖 A，map_id 為 custom_race_a |
| maps/custom_raceb.json | 地圖 B，map_id 為 custom_raceb |
| maps/custom_racec.json | 地圖 C，map_id 為 custom_racec |
| README_zh-TW.md | 本說明 |

## 第一次使用：解壓縮並安裝擴充

```bash
cd ~/Downloads
unzip FlyMaze_Map_Sharing.zip
cd FlyMaze_Map_Sharing
unzip FlyMaze_Map_Editor.zip
python3 FlyMaze_Map_Editor/install_map_editor.py ~/GDG_FlyMaze
cp maps/custom_racec.json ~/GDG_FlyMaze/maps/
```

安裝程式會把自訂地圖支援加入原專案，並自動安裝包內的 A、B 地圖到專案 `maps/`。
最後一行會把這次新增的地圖 C 複製到原專案 `maps/`。既有擴充已能讀取 C，無須為 C 更換載入程式。
已安裝同一版擴充的人可以跳過首次安裝，按下方「之後收到新地圖」加入 JSON。
安裝程式會檢查原專案檔案；若回報檔案內容不同而停止，請保留錯誤訊息，不要強制覆蓋。

## 檢查地圖是否能載入

```bash
cd ~/GDG_FlyMaze
uv run python -m flymaze.map_editor --check maps/custom_race_a.json
uv run python -m flymaze.map_editor --check maps/custom_raceb.json
uv run python -m flymaze.map_editor --check maps/custom_racec.json
```

檢查通過代表 JSON 格式與地圖結構有效，不代表既有模型一定能完成地圖。

## 在地圖 C 從頭訓練

```bash
cd ~/GDG_FlyMaze
FLYMAZE_MAP_FILE="$PWD/maps/custom_racec.json" \
FLYMAZE_TRAIN_MAP=custom_racec \
uv run flymaze train-ppo \
  --config configs/ppo.toml \
  --output-directory artifacts/ppo-custom-race-c
```

要改成地圖 A，將檔案改為 `custom_race_a.json`、訓練 ID 改為 `custom_race_a`，並使用另一個輸出目錄。
要改成地圖 B，將檔案改為 `custom_raceb.json`、訓練 ID 改為 `custom_raceb`，並使用另一個輸出目錄。
`FLYMAZE_TRAIN_MAP` 必須與 JSON 裡的 `map_id` 相同。
原版未安裝擴充時不會讀取這兩個環境變數，不能直接用它們切換到自訂地圖。

## 之後收到新地圖：只需 JSON

例如朋友提供 `custom_friend.json`，其內部 `map_id` 為 `custom_friend`：

```bash
cd ~/GDG_FlyMaze
cp ~/Downloads/custom_friend.json maps/
uv run python -m flymaze.map_editor --check maps/custom_friend.json

FLYMAZE_MAP_FILE="$PWD/maps/custom_friend.json" \
FLYMAZE_TRAIN_MAP=custom_friend \
uv run flymaze train-ppo \
  --config configs/ppo.toml \
  --output-directory artifacts/ppo-custom-friend
```

複製前請確認 `maps/` 中沒有自己要保留的同名地圖。

已安裝擴充、這次只想加入地圖 C 的人，在分享包解壓後執行：

```bash
cd ~/GDG_FlyMaze
cp ~/Downloads/FlyMaze_Map_Sharing/maps/custom_racec.json maps/
uv run python -m flymaze.map_editor --check maps/custom_racec.json
```

## 編輯地圖

```bash
cd ~/GDG_FlyMaze
uv run python -m flymaze.map_editor --no-browser
```

開啟終端機顯示的完整網址，匯入 JSON、修改後另存，再把新 JSON 傳給其他人。

## 本包設定與已知結果

- A、B 都保留原始 `timeout_seconds: 14.0`，單位是模擬秒。
- C 保留使用者提供的 `timeout_seconds: 60`；尺寸 12 × 10 格、59 格通道，沿格子中心的最短路線 330 mm，共 10 次轉彎。格式與連通檢查通過，尚未取得本圖的模型通關結果。
- 若要調整回合限時，可編輯 JSON 的 `timeout_seconds`，目前支援 1 到 300 秒。
- 2026-11-24 使用專案附的 `models/ppo_flymaze_mvp.zip` 評估地圖 B，將測試副本延長到 60 秒，seed 0、1、2 均超時未成功；分享包不包含新的通關模型。
- 更改限時只會改變每回合允許時間，不會自動提升模型能力。
