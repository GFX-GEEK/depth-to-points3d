# depth_to_points3d.py 詳細仕様

ARKit LiDAR（や任意の単眼）深度マップ（`.npy`）と COLMAP 再構成から、**3DGS 学習用の密な初期点群**を生成する自己完結ツール。出力は 2 系統:

- **PostShot 等（COLMAP リーダー）向け**: `sparse/0/points3D.bin`（COLMAP / Z-up）
- **LichtFeld-Studio / Nerfstudio 向け**: `transforms.json` + `sparse_pc.ply`（OpenGL / Y-up）

`nerfstudio` も `torch` も不要。**`numpy` と `opencv-python` だけ**で動くので、別環境にコピーして実行できる。

---

## 1. 概要

各画像の深度マップを、その画像のカメラ姿勢・内部パラメータを使って 3D に逆投影し、画像から色を付け、必要な座標系へ変換して点群として書き出す。

```
深度 .npy ──逆投影(カメラ姿勢)──▶ 3D点群(COLMAP/Z-up) ──┬─▶ points3D.bin (Z-up)        … PostShot
   + 画像で色付け                                          └─▶ (x,z,-y)変換 ▶ sparse_pc.ply (Y-up) … LichtFeld
                                                              + transforms.json
```

---

## 2. 依存関係

```
pip install numpy opencv-python
```

- COLMAP 読み込み（cameras/images/points3D の bin・txt）と `qvec2rotmat` は、BSD ライセンスの COLMAP `read_write_model.py` 相当をスクリプト内に**埋め込み済み**。
- Python 3.8+ 想定。

---

## 3. 入力データ構成

```
<data>/
├─ sparse/0/                 (--sparse, 既定 "sparse/0")
│   ├─ cameras.{bin|txt}      カメラ内部パラメータ
│   ├─ images.{bin|txt}       各画像のカメラ姿勢 (world->cam)
│   └─ points3D.{bin|txt}     SfM点（向き自動判定・--align の参照に使用）
├─ images/                   (--images, 既定 "images")  RGB 画像
├─ depth/                    (--depth,  既定 "depth")   深度 .npy（1枚=1画像）
└─ masks/                    (--masks,  既定 "masks", 任意)  1ch マスク(0=除外,255=採用)
```

### ファイル対応のルール
画像・深度・マスクは**ファイル名の末尾の数字**で対応付ける（`_num()`）。

| 画像 | 深度 | マスク |
|---|---|---|
| `planar_000001.jpg` | `000001.npy` | `..._000001.jpg` |

→ いずれも「1」として対応。命名規則が違っても末尾の数字が一致すればOK。

### 深度 `.npy` の前提
- 形状 `(H, W)` の 2D 配列（`(H, W, 1)` の場合は先頭チャンネルを使用）。
- 値は深度。**z 距離（光軸方向）**が既定（`--euclidean` でレイ距離に切替）。
- 画像と解像度が違ってよい（カメラ内部パラメータを深度解像度に自動スケール: `sx = depthW / camW` 等）。
- 単位は `--depth-scale` で世界座標に合わせる（後述）。

---

## 4. 出力

| 出力先 | ファイル | 座標系 | 用途 | 生成条件 |
|---|---|---|---|---|
| `<data>/sparse/0/points3D.bin` | COLMAP バイナリ点群 | **Z-up (COLMAP)** | PostShot 等 | `--colmap-out` |
| `<data>/transforms.json` | Nerfstudio形式 | **Y-up (OpenGL)** | LichtFeld/Nerfstudio | 既定（`--no-lichtfeld` で抑止） |
| `<data>/sparse_pc.ply` | バイナリ PLY (xyz+normal+rgb) | **Y-up (OpenGL)** | LichtFeld の `ply_file_path` | 既定（同上） |

- 既存の出力ファイルは初回のみ `*.orig` にバックアップしてから上書き（例: `points3D.bin.orig`, `transforms.json.orig`, `sparse_pc.ply.orig`）。
- `points3D.bin` は `id, xyz(f64), rgb(u8), error=0, track長=0` の標準フォーマット（キャプチャアプリ純正と同形式）。
- `sparse_pc.ply` は `x,y,z,nx,ny,nz(=0),red,green,blue` の binary_little_endian。
- `transforms.json` は nerfstudio `colmap_to_json` と**数値的に同一**の規約で生成（カメラモデルは `OPENCV`、`applied_transform` と `ply_file_path` 付き）。

---

## 5. 座標系（最重要）

ツール・規約ごとに世界座標の「上方向」とカメラ規約が異なる。ここを間違えると点群が回転・破綻する。

| 対象 | 世界座標 | カメラ規約 | 姿勢の向き |
|---|---|---|---|
| **COLMAP / PostShot** | **Z-up** | OpenCV (x右, y下, z前) | world→cam |
| **Nerfstudio / LichtFeld** | **Y-up** | OpenGL (x右, y上, z後) | cam→world (c2w) |

### COLMAP(Z-up) → Nerfstudio(Y-up) 変換
- 世界座標: `(x, y, z) → (x, z, -y)`（`APPLIED_TRANSFORM = [[1,0,0,0],[0,0,1,0],[0,-1,0,0]]`）。
- カメラ: 上記に加え、カメラ軸を OpenCV→OpenGL に反転（`c2w[:, 1:3] *= -1`）。

このため:
- **points3D.bin（PostShot）は逆投影したままの Z-up** で書く（カメラ images.bin と整合）。
- **sparse_pc.ply（LichtFeld）は (x,z,-y) で Y-up に変換**して書く（transforms.json のカメラと整合）。

> 同じ LiDAR 点群でも、PostShot 用と LichtFeld 用で座標系が違う。`--colmap-out` は Z-up、既定の sparse_pc.ply は Y-up を出す。

### 深度と画像の向き（ARKit の落とし穴）
ARKit はデバイスの向き（縦/横持ち）により **RGB と LiDAR 深度の上下/左右反転が変わる**ことがある。深度が画像に対して反転していると、逆投影点が上下逆になり PostShot・LichtFeld の両方で破綻する。
→ `--depth-orient`（既定 `auto`）で **SfM 点との相関**から正しい向きを判定・補正する（§8）。

---

## 6. 処理の流れ

1. **COLMAP 読み込み**: `cameras`・`images`（`sparse/0`）。
2. **インデックス作成**: `depth/`・`images/`・`masks/` を末尾数字で対応付け。
3. **SfM 点読み込み**: `read_sfm_points()` が `points3D.bin.orig`→`.bin`→`.txt` の順で読む（自分が上書きした点群を参照しないよう `.orig` を優先）。
4. **深度の向き判定**（`--depth-orient auto`）: サンプル画像で 4 向き（asis/flipud/fliplr/rot180）それぞれの「深度 vs 投影SfM点のz」相関を計算し、**最も正で大きい向き**を採用。
5. **各画像で逆投影**（COLMAP/Z-up）:
   - 内部パラメータを深度解像度へスケール（`fxd = fx * depthW/camW` 等）。
   - 深度を選択した向きに補正。
   - スケール: `d = depth_scale * npy + b`（`--align` 時は SfM で `s,b` を解く / `--inverse` は `1/(...)`）。
   - レイ: `X=(u-cx)/fx·d, Y=(v-cy)/fy·d, Z=d`（`--euclidean` 時はレイ距離→z補正）。
   - 世界座標: `Pw = (Pc - t) @ R`（= `R^T (Pc - t)`、COLMAP 規約）。
   - 色: 画像を深度解像度にリサイズして BGR→RGB。
   - 有効判定: `d>0` かつ有限、マスクが255。
6. **後処理**: `--clip-dist`（カメラ重心からの距離で外れ値除去）、`--max-points`（ランダム間引き）。
7. **出力**:
   - `--colmap-out` なら Z-up のまま `points3D.bin`。
   - `--no-lichtfeld` でなければ `(x,z,-y)` で Y-up に変換し、`transforms.json` + `sparse_pc.ply`。

---

## 7. コマンドライン引数

| 引数 | 既定 | 説明 |
|---|---|---|
| `--data` | （必須） | データセットのルート |
| `--sparse` | `sparse/0` | COLMAP モデルの相対パス |
| `--depth` | `depth` | 深度 `.npy` フォルダ |
| `--images` | `images` | RGB 画像フォルダ |
| `--masks` | `masks` | マスクフォルダ（無くてよい） |
| `--depth-scale` | `1.0` | `npy × scale = 世界座標の長さ`。**ARKit LiDAR(mm→m) は `0.001`** |
| `--depth-orient` | `auto` | 深度の反転補正: `auto / asis / flipud / fliplr / rot180` |
| `--align` | off | 単眼深度などスケール不明時、画像ごとに SfM 点で `scale/shift` を最小二乗推定 |
| `--inverse` | off | 深度がディスパリティ（逆深度）の場合（`--align` と併用） |
| `--euclidean` | off | 深度が光軸 z でなくレイ距離の場合 |
| `--clip-dist` | `0.0` | カメラ重心からこの距離超の点を除去（0=無効）。LiDAR エッジの飛び点対策 |
| `--max-points` | `0` | 点数上限（ランダム間引き、0=全部） |
| `--ply-name` | `sparse_pc.ply` | LichtFeld 用 PLY 名（`ply_file_path` にも反映） |
| `--write-depth-path` | off | transforms.json の各フレームに `depth_file_path` を付与（既定は付けない＝標準形式に一致） |
| `--colmap-out` | off | `sparse/0/points3D.bin`（Z-up）も書き出す（PostShot 用） |
| `--no-lichtfeld` | off | `transforms.json`・`sparse_pc.ply` を書かない（points3D.bin だけ欲しい時） |

---

## 8. 深度の向き自動判定（`--depth-orient auto`）

- 候補は 4 種: `asis`（そのまま）, `flipud`（上下反転）, `fliplr`（左右反転）, `rot180`（180°）。
- 各候補について、SfM 点を画像へ投影した画素で深度をサンプリングし、**深度値 と SfM 点のカメラ z** の相関を計算。
- メトリック深度は z と**正の相関**になるはずなので、**最も正で大きい相関**の向きを採用。
- 例（横持ちキャプチャ）: `asis=-0.22, flipud=+0.65, fliplr=-0.28, rot180=+0.38 → flipud`。`asis` が負＝上下逆の証拠。
- 相関が低い（<0.25）と警告。`--depth-orient flipud` 等で手動指定も可。
- データセットごとに毎回判定するので、縦持ち（多くは `asis`）・横持ち（`flipud` 等）が混在しても都度対応。

> 注: 形状を変える回転（transpose/rot90）は対象外。画像と深度のアスペクト比は一致している前提（縦横同時に変わる持ち替えは別キャプチャとして扱う）。

---

## 9. スケールの扱い

### (a) スケール既知（ARKit LiDAR など）— 推奨
`--depth-scale 0.001`（mm→m）。世界座標が ARKit のメートルと一致しているため整合不要。

### (b) スケール未知（単眼深度など）
`--align` を付けると、画像ごとに全 SfM 点を投影してその画素の深度と SfM の z を集め、`z ≈ s·npy + b`（`--inverse` 時は `1/z ≈ s·npy + b`）を最小二乗で解いて補正する。
- 注意: 参照の SfM 点が疎/ノイズが多いと精度が落ちる。LiDAR のように真値スケールが分かるなら (a) が確実。

---

## 10. 使用例

```bash
# ARKit LiDAR → 両対応（PostShot + LichtFeld）。向きは自動補正。
python depth_to_points3d.py --data C:/path/to/3dgs --depth-scale 0.001 --colmap-out

# PostShot だけ（points3D.bin だけ書く）
python depth_to_points3d.py --data C:/path/to/3dgs --depth-scale 0.001 --colmap-out --no-lichtfeld

# LichtFeld だけ（transforms.json + sparse_pc.ply）
python depth_to_points3d.py --data C:/path/to/3dgs --depth-scale 0.001

# 単眼深度（スケール不明）を SfM 整合
python depth_to_points3d.py --data C:/path/to/scene --align

# 向きを手動指定 / 外れ値除去 / 間引き
python depth_to_points3d.py --data C:/path/to/3dgs --depth-scale 0.001 --colmap-out \
    --depth-orient flipud --clip-dist 5 --max-points 2000000
```

---

## 11. バックアップと元に戻す

- 出力先に既存ファイルがあれば初回だけ `*.orig` を作成（再実行では `.orig` を上書きしない＝真の元データを保持）。
- 元に戻す:
  ```bash
  copy points3D.bin.orig    points3D.bin       # PostShot
  copy sparse_pc.ply.orig   sparse_pc.ply      # LichtFeld
  copy transforms.json.orig transforms.json
  ```

---

## 12. トラブルシューティング

| 症状 | 原因/対処 |
|---|---|
| 点群が上下逆・破綻 | 深度の向き。`--depth-orient auto` の相関ログを確認。低相関なら `flipud` 等を手動指定 |
| 点群が極端に小さい/大きい | `--depth-scale` が不適切（ARKit mm は `0.001`） |
| PostShot で位置がずれる | points3D は **Z-up**（`--colmap-out`）であること。LichtFeld 用の Y-up を渡していないか確認 |
| LichtFeld で破綻 | `sparse_pc.ply` + `transforms.json`（**Y-up**）を使う。COLMAP の points3D.bin を直接渡さない |
| 点が少なすぎる | 深度の穴(0/NaN)は除外される。マスクが厳しすぎないか、`--clip-dist` が小さすぎないか |
| `unsupported camera model` | transforms.json 生成が SIMPLE_PINHOLE/PINHOLE/SIMPLE_RADIAL/RADIAL/OPENCV 以外。魚眼等は要拡張 |
| 投影が合わない | `--euclidean`（深度がレイ距離）/ 深度と画像の対応（末尾数字）/ カメラ内部パラメータを確認 |

---

## 13. 主な関数

| 関数 | 役割 |
|---|---|
| `read_cameras_*/read_images_*/read_points3D_*` | COLMAP の bin/txt 読み込み（埋め込み） |
| `qvec2rotmat(q)` | クォータニオン→回転行列（COLMAP規約） |
| `read_sfm_points(sparse)` | SfM 点を `(N,3)` で取得（`.orig` 優先） |
| `intrinsics(cam)` / `parse_camera_params(cam)` | 内部パラメータ取得 / transforms.json 用メタ生成 |
| `_orient_corr(...)` | ある向きの深度と SfM z の相関（向き判定用） |
| `write_points3D_bin(path, xyz, rgb)` | COLMAP `points3D.bin` 書き出し（Z-up, PostShot） |
| `write_ply(path, xyz, rgb)` | バイナリ PLY 書き出し（Y-up, LichtFeld） |
| `main()` | 引数解析→逆投影→後処理→出力 |

---

## 14. ライセンス注記
COLMAP モデル読み込み部は COLMAP `scripts/python/read_write_model.py`（BSD-3-Clause, ETH Zurich / UNC Chapel Hill）を基にした移植。`transforms.json` の座標規約は Nerfstudio `colmap_to_json` に準拠。
