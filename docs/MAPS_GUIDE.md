# 地圖產生器指南

這份指南照「你想做什麼」來排。找到你要做的事，複製指令框裡的指令，貼到終端機按 Enter，再對照「應該看到」的畫面，就知道有沒有做對。

> 一個指令框只放一個指令。貼一個、按 Enter、等它跑完，再貼下一個。
> 指令裡 `maps/my_maps` 這種名字可以換成你喜歡的，其他部分照抄就好。

---

## 0. 開始之前（只要做一次）

先照組長 README 的步驟把環境裝好（Python、uv）。然後：

```
git clone https://github.com/moolimuli/GDG_FlyMaze.git
```

```
cd GDG_FlyMaze
```

```
uv sync --frozen
```

試一下能不能用：

```
uv run python -m flymaze.procedural_maps --seed 3000 --count 1 --preview
```

**應該看到**（第一行一模一樣，就代表成功）：

```
custom_proc_3000  路線 110 mm｜轉彎 4｜死路 2｜環狀 0｜大小 9×6｜時限 18 秒
   5  ██ ██ ██ ██ ██ ██ ██ ○  ○
   4  ██ ██ ██ →  →  →  →  ↓  ██
   3  ██ ██ ██ ↑  ██ ██ ██ →  F
   2  S  →  →  ↑  ██ ██ ██ ██ ██
   1  ██ ██ ○  ██ ██ ██ ██ ██ ██
   0  ██ ██ ○  ██ ██ ██ ██ ██ ██
  y↑  0  1  2  3  4  5  6  7  8  x→
```

---

## 1. 怎麼看懂一張地圖？

| 符號 | 意思 |
|---|---|
| `S` | 起點。果蠅一開始一定面向右邊（`x→` 的方向） |
| `F` | 食物，也就是終點 |
| `→ ↑ ← ↓` | 從起點到食物**最短的路**，箭頭指向下一步往哪走 |
| `○` | 也是走廊，但不在最短路上：可能是死路，也可能是繞遠路的環 |
| `██` | 牆 |

每一格是 10 mm × 10 mm。左邊的數字是第幾列（y），下面的數字是第幾行（x）。

上面那張圖要這樣讀：從 `S` 往右走三格，往上兩格，往右四格，往下一格，再往右一格就到 `F`。路上有兩條死路，一條在左下 (2,0)–(2,1)，一條在右上 (7,5)–(8,5)。

每張圖最上面那一行是它的「身分證」：

| 欄位 | 意思 |
|---|---|
| `custom_proc_3000` | 地圖的名字（3000 是它的號碼） |
| `路線 110 mm` | 最短路有多長 |
| `轉彎 4` | 最短路上要轉幾次彎 |
| `死路 2` | 有幾條死路 |
| `環狀 0` | 有幾個「兩條路都能走」的環 |
| `大小 9×6` | 地圖寬 9 格、高 6 格 |
| `時限 18 秒` | 超過這個時間還沒碰到食物，就算失敗 |

---

## 2. 程式在哪裡？

| 檔案 | 它在做什麼 | 誰寫的 |
|---|---|---|
| `src/flymaze/procedural_maps.py` | **地圖產生器**：決定地圖長什麼樣子 | 我們 |
| `src/flymaze/custom_maps.py` | **地圖規則**：怎樣的地圖才合法（見第 6 節） | 組長的地圖編輯器 |
| `src/flymaze/map_editor.py` | **地圖編輯器**：可以畫地圖、檢查地圖 | 組長的地圖編輯器 |

在 VS Code 打開專案資料夾，左邊的檔案樹照上面的路徑就找得到。

---

## 3. 我想產生地圖

### 3-1 先看看長什麼樣子（不存檔）

```
uv run python -m flymaze.procedural_maps --seed 3000 --count 3 --preview
```

| 這段 | 意思 |
|---|---|
| `--seed 3000` | 從第 3000 號開始。**同一個號碼永遠產生同一張地圖**，別人用同一個號碼，會看到跟你一模一樣的圖 |
| `--count 3` | 產生 3 張（3000、3001、3002） |
| `--preview` | 把地圖畫在終端機上 |

### 3-2 產生一批地圖，存到資料夾

```
uv run python -m flymaze.procedural_maps --seed 3000 --count 20 --output maps/my_maps
```

| 你可以改 | 例子 |
|---|---|
| 從第幾號開始：`--seed 3000` | 改成 `--seed 4000`，就會得到另一批完全不同的地圖 |
| 要幾張：`--count 20` | 改成 `--count 50` |
| 存到哪裡：`--output maps/my_maps` | 改成 `--output maps/train`；資料夾不存在會自動建立 |

**應該看到**（最後一段，數字會跟你的參數有關）：

```
這次產生的地圖：共 20 張地圖
  路線長度 mm：60～140（平均 94.0）
  轉彎數　　：2～7（平均 3.0）
  死路數　　：0～3（平均 0.7）
  有環狀路線：1 張
  路線長度分布（每 20 mm 一格，# 越多代表越多張）：
     60–79  mm ###### 6
     80–99  mm #### 4
    100–119 mm ###### 6
    120–139 mm ### 3
    140–159 mm # 1
  轉向或鏡像後相同的地圖：沒有

已存到 maps/my_maps/。資料夾裡全部地圖的圖：maps/my_maps/PREVIEW.txt
```

資料夾裡會有：

- 20 個 `custom_proc_xxxx.json`：地圖本身，給程式讀的，不用打開。
- 1 個 `PREVIEW.txt`：**給人看的**，資料夾裡每一張地圖都畫在裡面（見第 5 節）。

### 3-3 之後想再多加幾張到同一個資料夾

換一段還沒用過的號碼就好，例如接著從 3020 開始：

```
uv run python -m flymaze.procedural_maps --seed 3020 --count 30 --output maps/my_maps
```

資料夾裡會變成 50 張，`PREVIEW.txt` 也會重新畫成全部 50 張。

> 如果用了重複的號碼，會產生同樣的地圖、蓋掉同名檔案，不會多出新地圖。

---

## 4. 我想改地圖的規則

### 4-1 最簡單：在指令後面加參數（推薦）

不用改程式。把下面的參數加在 3-2 的指令後面：

| 規則 | 參數 | 不加的話 | 例子 |
|---|---|---|---|
| 最短路線至少多長 | `--min-route-mm` | 60 | `--min-route-mm 150` |
| 最短路線最多多長 | `--max-route-mm` | 140 | `--max-route-mm 250` |
| 最少轉幾次彎 | `--min-turns` | 2 | `--min-turns 4` |
| 最多幾條死路 | `--max-dead-ends` | 3 | `--max-dead-ends 6` |
| 每條死路最長多長 | `--max-dead-end-mm` | 40 | `--max-dead-end-mm 70` |
| 出現環狀路線的機率（0 到 1） | `--loop-probability` | 0.3 | `--loop-probability 1.0`（每張都有） |

長度的單位是 mm，請用 10 的倍數（一格 10 mm）。

**例子：產生 30 張比較難的地圖**

```
uv run python -m flymaze.procedural_maps --seed 8000 --count 30 --min-route-mm 150 --max-route-mm 250 --min-turns 4 --max-dead-ends 6 --max-dead-end-mm 70 --loop-probability 1.0 --output maps/hard
```

改完參數後，看最後的統計確認有生效：例如路線長度應該落在 150～250 之間。

如果出現 `RuntimeError: no valid map for seed=...`，代表條件太嚴格，12×12 的地圖放不下。把 `--max-route-mm` 或 `--min-turns` 調小再試一次。

> 死路數是「最多」。地圖空間不夠時放不下，所以實際的死路通常比上限少很多。

### 4-2 進階：改程式裡的預設值

打開 `src/flymaze/procedural_maps.py`，搜尋 `class GeneratorConfig`，會看到：

```python
    min_route_cells: int = 6  # 最短路線最少 6 格（60 mm）
    max_route_cells: int = 14  # 最多 14 格（140 mm）
    min_turns: int = 2
    max_dead_ends: int = 3
    min_dead_end_cells: int = 1
    max_dead_end_cells: int = 4
    loop_probability: float = 0.3
    max_size: int = 12  # 地圖最大 12×12（地圖編輯器的限制）
    mm_per_second: float = 7.0  # 時限 = 路線 ÷ 7 + 2 秒
    extra_seconds: float = 2.0
```

- 這裡的單位是**格**（1 格 = 10 mm），不是 mm。
- 想改「時限怎麼算」，就改最後兩行。例如 `mm_per_second` 改成 5，時限就會變長。

**改之前先想清楚：** 改了預設值，同一個號碼產生的地圖就會不一樣，別人就無法照號碼重現你的地圖。大部分情況用 4-1 的參數就夠了。

### 4-3 不能改的規則

這些是組長地圖編輯器的規定（第 6 節），改了的話環境就讀不進去：

- 地圖寬和高都是 3～12 格
- 走廊只有一格寬，不能有 2×2 的空地
- 起點右邊那一格一定要是走廊（果蠅一開始面向右邊）
- 所有走廊都要連在一起

---

## 5. 我要怎麼看產生的地圖？

### 方法一：打開 PREVIEW.txt（推薦）

每次產生完，資料夾裡的 `PREVIEW.txt` 都會重新畫好**資料夾裡的每一張地圖**，最後附上整個資料夾的統計。

```
open maps/my_maps/PREVIEW.txt
```

（Mac 用 `open`；也可以直接在 VS Code 左邊點開它。）

如果圖案歪掉、沒對齊，把字型換成等寬字型（例如 Menlo）。

### 方法二：用地圖編輯器看漂亮的 2D 圖

```
uv run python -m flymaze.map_editor --no-browser
```

1. 打開終端機印出的網址。
2. 按「匯入」，選一個 `.json` 地圖檔。
3. 看完回到終端機，按 Ctrl+C 關掉。

編輯器的「已儲存的地圖」清單只會列出 `maps/` 第一層的檔案。放在 `maps/my_maps/` 這種子資料夾裡的地圖，要用「匯入」打開。

### 方法三：看果蠅實際在地圖上走（Mac）

這裡用組長的模型 `models/ppo_flymaze_mvp.zip` 當例子，換成你自己訓練的模型也可以：

```
FLYMAZE_MAP_FILE="$PWD/maps/my_maps/custom_proc_3000.json" uv run mjpython -c "from flymaze.cli import main; main()" visualize-ppo --model-path models/ppo_flymaze_mvp.zip --map-id custom_proc_3000 --seed 0
```

換地圖的時候，**兩個地方**的 `custom_proc_3000` 要一起換。

---

## 6. 我要怎麼確認地圖是合理的？

### 6-1 用組長的檢查工具，一次檢查整個資料夾

```
for f in maps/my_maps/*.json; do uv run python -m flymaze.map_editor --check "$f" > /dev/null 2>&1 && echo "✅ $f" || echo "❌ $f"; done
```

**應該看到**每張地圖一行：

```
✅ maps/my_maps/custom_proc_3000.json
✅ maps/my_maps/custom_proc_3001.json
✅ maps/my_maps/custom_proc_3002.json
...
```

每張大約要 1 秒，20 張要等 20 秒左右，中間沒有其他輸出是正常的。如果出現 `no matches found`，代表資料夾名字打錯或裡面沒有地圖，用 `ls maps` 看一下正確的名字。

如果看到 `❌`，單獨檢查那一張，就會印出原因：

```
uv run python -m flymaze.map_editor --check maps/my_maps/custom_proc_3005.json
```

例如最後一行出現 `ValueError: start and food must be different walkable cells`，意思是起點或食物沒有放在走廊上，或兩個放在同一格。

### 6-2 組長的檢查到底檢查了什麼？寫在哪裡？

`map_editor --check` 會讀入地圖，交給 `src/flymaze/custom_maps.py` 裡的 `GridMapSpec.from_dict` 檢查。規則都寫在那個函式裡：

| 檢查 | 不合格時的錯誤訊息 |
|---|---|
| 地圖寬、高在 3～12 格 | `width and height must be integers from 3 to 12` |
| 每格是 10 mm | `cell_size_mm must be 10` |
| 時限在 1～300 秒 | `timeout_seconds must be finite and between 1 and 300` |
| 起點和食物都在走廊上，而且不同格 | `start and food must be different walkable cells` |
| 起點右邊那格是走廊 | `the cell east of start must be free ...` |
| 走廊只有一格寬 | `2x2 open rooms are not supported ...` |
| 所有走廊連在一起（所以一定走得到食物） | `all walkable cells must connect to start ...` |

**產生器也用同一套檢查：** 在 `src/flymaze/procedural_maps.py` 裡搜尋 `合法性檢查`，就會看到產生器在存檔之前，把每張地圖交給同一個 `GridMapSpec.from_dict`。不合格的地圖會直接丟掉、重新產生，所以產生器存下來的地圖一定會通過 6-1 的檢查。6-1 的用途是讓你用組長的工具親自確認。

### 6-3 有沒有打散？

打開 `PREVIEW.txt`，看最後的統計：

- **路線長度分布**：`#` 應該分散在好幾格，而且範圍跟你設定的差不多。全部擠在同一格，就代表地圖太相似。
- **轉向或鏡像後相同的地圖**：如果統計列出這一項，代表有兩張地圖轉個方向或照鏡子後長得一樣。這偶爾會發生。果蠅一開始一定面向右邊，所以這兩張走起來方向或左右是相反的，不影響使用；介意的話刪掉其中一張就好。

### 6-4 這些檢查**沒有**保證的事

上面的檢查只保證「地圖合法、從起點有路通到食物」，**不保證果蠅真的能在時限內走完**。果蠅可能會撞牆、卡在轉角，或是模型本身就不會走。這要讓果蠅實際走一次才知道（第 5 節方法三，或用組長的 `evaluate-ppo`）。

---

## 7. 訓練用的地圖和測試用的地圖要分開

如果你要拿產生的地圖來訓練模型，請準備**兩個資料夾**：

| 資料夾 | 用途 |
|---|---|
| 訓練用，例如 `maps/train` | 模型從這裡學 |
| 測試用，例如 `maps/test` | 訓練完，用來看模型在**沒看過的地圖**上表現如何 |

**為什麼要分開？** 就像考試前先看過考題，分數會很好看，但不代表真的會。比賽用的是沒看過的地圖，所以測試時一定要用訓練時沒出現過的地圖。

**怎麼確保兩邊沒有重複？** 先產生測試用的地圖，產生訓練用的地圖時再加上 `--exclude-dir`：

```
uv run python -m flymaze.procedural_maps --seed 8000 --count 30 --output maps/test
```

```
uv run python -m flymaze.procedural_maps --seed 3000 --count 50 --exclude-dir maps/test --output maps/train
```

`--exclude-dir maps/test` 會讓產生器跳過所有跟 `maps/test` 裡長得一樣的地圖，轉個方向或照鏡子後一樣的也會跳過。
